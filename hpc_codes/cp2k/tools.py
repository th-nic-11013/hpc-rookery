"""CP2K tools: parse benchmark stages, parse-check an input, check a build,
look up a build's &KIND facts, write benchmark inputs, dry-run a
benchmark folder, turn benchmark results into records.

All of them only read on the cluster (the dry run writes a scratch folder
of its own under ~/agent/work/ and removes it; bench_input writes its
inputs on this machine; bench_records writes only local records, and
reaches the cluster only to parse). Each runs one shell command
(the dry run one per case) on the login node through
middleware.run_command, after checking that the
facility opted into the cp2k pack and then the same configuration check
the scheduler tools use. The facility's CP2K values (front-end
Python, cores per node) come from facilities/<dir>/codes/cp2k/values.json,
read at call time; the build comes from software_registry.
"""
import datetime
import json
import math
import re
import shlex
from pathlib import Path

from hpc_agent_core import config
from hpc_agent_core.middleware import norm_path, run_command
from hpc_codes import packs, probe, records
from hpc_codes.cp2k import bench_input as _bench
from hpc_codes.cp2k import bench_label as _bench_label

PARSE_BENCH = Path(__file__).parent / "parse_bench.py"
#: the benchmark skill's scripts (codes/cp2k/benchmark/scripts/ links here), rendered
#: with the facility's pack values by bench_input(scripts=True)
BENCH_SCRIPTS = Path(__file__).parent / "bench_scripts"
BENCH_SCRIPT_NAMES = ("bench_job.sh", "run_layouts.sh", "stage1_smoke.sh", "stage2_scan.sh",
                      "stage3_validate.sh", "dryrun.sh")
KINDS = Path(__file__).parent / "kinds.py"
_EOF = "HPC_CODES_EOF"


def _home_path(path: str) -> str:
    """A shell word for a remote path that stays right after a `cd`."""
    p = norm_path(path)
    return shlex.quote(p) if p.startswith("/") else '"$HOME"/' + shlex.quote(p)


def pack_values(facility: str, code: str = "cp2k") -> dict:
    return packs.pack_values(facility, code)


def resolve_build(facility: str, build_id: str | None = None) -> dict:
    return packs.resolve_build(facility, "cp2k", build_id)


def _python_script(vals: dict, script: Path, args: str) -> str:
    """A command that runs a local script with the facility's front-end Python."""
    src = script.read_text()
    if _EOF in src:
        raise RuntimeError(f"{script.name} contains the here-document marker {_EOF}")
    return f"{shlex.quote(vals['CP2K_PYTHON'])} -I - {args} <<'{_EOF}'\n{src}\n{_EOF}"


def bench_parse(facility: str, stage_dirs: list[str]) -> dict:
    vals = pack_values(facility)
    config.require_facility_configuration(facility)
    if not stage_dirs:
        raise ValueError("give at least one stage folder, e.g. ~/agent/work/cp2k-runs/<system>/bench/runs/<jobid>/stage2")
    dirs = " ".join(_home_path(d) for d in stage_dirs)
    cmd = _python_script(vals, PARSE_BENCH, f"--cores={int(vals['CP2K_CORES_PER_NODE'])} --json {dirs}")
    out = run_command(facility, cmd)
    result = json.loads(out.strip().splitlines()[-1])
    # report the folders as the caller named them, not as the shell spelled them
    result["stages"] = dict(zip(stage_dirs, result["stages"].values()))
    return result


def _run_with_exit(facility: str, body: str, timeout: float | None = None) -> tuple[int, list[str]]:
    """Run body in a subshell; return its exit code and output lines.
    timeout: seconds the SSH transport waits (run_command), for slow bodies.

    stdin is /dev/null: run_command's ssh leaves it open, and cp2k.psmp
    (MPI start-up) waits on an open stdin until the transport times out.
    """
    out = run_command(facility, f"( {body} ) </dev/null 2>&1; echo HPC_CODES_EXIT=$?",
                      timeout=timeout)
    lines = out.rstrip("\n").splitlines()
    code = int(lines[-1].split("=", 1)[1]) if lines and lines[-1].startswith("HPC_CODES_EXIT=") else -1
    return code, lines[:-1]


# After a passing --check, the same login-node command runs `cp2k.psmp --echo`:
# CP2K's own preprocessor and parser print the input as CP2K will run it (@SET
# expanded, only the taken @IF branch, @INCLUDEs read, &EXT_RESTART applied).
# Each echoed line comes back prefixed; on the two lines that name a
# wavefunction the shell also tests, from the input's folder, whether it
# exists: WFN_RESTART_FILE_NAME, and PROJECT_NAME for CP2K's default name
# <PROJECT>-RESTART.wfn when that keyword is unset.
_ECHO = "HPC_ECHO"
_ECHO_LOOP = (
    'while IFS= read -r l; do case "$l" in '
    '*" WFN_RESTART_FILE_NAME "*|*" PROJECT_NAME "*) '
    'p=$(printf "%s" "$l" | sed -e "s/^ *[A-Z_]* //" -e "s/ *$//" -e "s/^\\"//" -e "s/\\"$//"); '
    'case "$l" in *" PROJECT_NAME "*) p="$p-RESTART.wfn";; esac; '
    f'if [ -n "$p" ] && [ -e "$p" ]; then echo "{_ECHO} 1 $l"; else echo "{_ECHO} 0 $l"; fi;; '
    f'*) echo "{_ECHO} - $l";; esac; done')
# SCF_GUESS values that read the wavefunction file
_READS_WFN = ("RESTART", "HISTORY_RESTART")
# the ASCII-art figure at the left of CP2K's [ABORT] / [WARNING] box
_BOX_ART = re.compile(r"^\s*(?:\[ABORT\]|\[WARNING\]|___|/\s+\\|\\___/|O/\||/\| \||/ \\|\|)")


def _box_text(lines: list[str]) -> list[str]:
    """The text of CP2K's * boxes, one entry per line, border and figure removed."""
    out = []
    for l in lines:
        m = re.fullmatch(r"\s*\*(.*)\*\s*", l)
        text = _BOX_ART.sub("", m.group(1)).strip() if m else ""
        if text.strip("*"):
            out.append(text)
    return out


def _boxes(lines: list[str]) -> list[list[str]]:
    """CP2K's boxes: the lines between two rules of stars."""
    boxes, cur = [], None
    for l in lines:
        if re.fullmatch(r"\s*\*{20,}\s*", l):
            if cur:
                boxes.append(cur)
            cur = []
        elif cur is not None and re.fullmatch(r"\s*\*.*\*\s*", l):
            cur.append(l)
        else:
            cur = None
    return boxes


def _abort_missing_file(lines: list[str]) -> str | None:
    """The file CP2K's [ABORT] says does not exist, when the &EXT_RESTART
    handler hit it; a long name is hard-wrapped over box lines."""
    if not any("handle_ext_restart" in l for l in lines):
        return None
    text = " ".join(_box_text(lines))
    m = re.search(r"specified file\s*<([^>]*)>\s*cannot be opened.*does not\s*exist", text)
    return re.sub(r"\s+", "", m.group(1)) if m else None


def _ext_restart_read(lines: list[str]) -> str | None:
    """The file named in CP2K's RESTART INFORMATION box (it was read)."""
    box = _box_text(lines)
    for i, t in enumerate(box):
        if t.startswith("RESTART FILE NAME:"):
            name = t.split(":", 1)[1].strip()
            for more in box[i + 1:]:          # continuation lines of a wrapped name
                if ":" in more or " " in more:
                    break
                name += more
            return name
    return None


def _wfn_files(echo: list[tuple[str, str]]) -> tuple[list[dict], list[str]]:
    """Wavefunction files each &DFT reads, from the prefixed --echo lines."""
    files, warnings, stack, project, dft = [], [], [], None, None
    for flag, line in echo:
        words = line.split()
        if not words:
            continue
        head = words[0].upper()
        if head == "&END":
            if stack and stack[-1] == "DFT" and dft is not None:
                guess = dft["guess"]
                if dft["wfn"] is not None and guess in _READS_WFN:
                    files.append({"keyword": "WFN_RESTART_FILE_NAME", "path": dft["wfn"][0],
                                  "exists": dft["wfn"][1]})
                elif guess in _READS_WFN and project is not None:
                    files.append({"keyword": "WFN_RESTART_FILE_NAME (unset: CP2K's default name)",
                                  "path": project[0], "exists": project[1]})
                elif dft["wfn"] is not None:
                    warnings.append(f"WFN_RESTART_FILE_NAME {dft['wfn'][0]} is set but SCF_GUESS is "
                                    f"{guess}: CP2K will not read it")
                dft = None
            stack = stack[:-1]
        elif head.startswith("&"):
            stack.append(head[1:])
            if stack[-1] == "DFT":
                dft = {"wfn": None, "guess": "ATOMIC"}
        elif head == "PROJECT_NAME" and stack == ["GLOBAL"]:
            name = line.split(None, 1)[1].strip().strip('"') if len(words) > 1 else ""
            project = (f"{name}-RESTART.wfn", flag == "1")
        elif dft is not None and stack and stack[-1] == "DFT" and head == "WFN_RESTART_FILE_NAME":
            path = line.split(None, 1)[1].strip().strip('"') if len(words) > 1 else ""
            if path:
                dft["wfn"] = (path, flag == "1")
        elif dft is not None and stack[-2:] == ["DFT", "SCF"] and head == "SCF_GUESS" and len(words) > 1:
            dft["guess"] = words[1].upper()
    return files, warnings


def check_input(facility: str, input_path: str, build_id: str | None = None) -> dict:
    pack_values(facility)
    config.require_facility_configuration(facility)
    build = resolve_build(facility, build_id)
    folder, name = (input_path.rsplit("/", 1) if "/" in input_path else (".", input_path))
    run = "OMP_NUM_THREADS=1 timeout 60 cp2k.psmp"
    body = (f"cd {_home_path(folder or '/')} && source {_home_path(build['env_script'])} >/dev/null 2>&1 "
            f"&& {run} --check -i {shlex.quote(name)}; rc=$?; "
            f"if [ $rc -eq 0 ]; then {{ {run} --echo -i {shlex.quote(name)} 2>&1; "
            f"echo {_ECHO}_EXIT=$?; }} | {_ECHO_LOOP}; fi; exit $rc")
    # --check and --echo may each use their 60 s, plus the env script (G4)
    code, out = _run_with_exit(facility, body, timeout=150)
    lines = [l for l in out if not l.startswith(_ECHO + " ")]
    # (exists flag "1"/"0"/"-", echoed line)
    echo = [((l.split(" ", 2) + [""])[1], (l.split(" ", 2) + [""])[2]) for l in out
            if l.startswith(_ECHO + " ")]
    # CP2K reports a bad input inside a box of *** lines ([ABORT] and the
    # message); a missing env or binary shows up as a shell error line
    errors = [l.strip(" *") for l in lines
              if (l.lstrip().startswith("***") or "ERROR" in l or "command not found" in l
                  or "No such file" in l) and l.strip(" *")]
    # a real [ABORT] box is " *"-bordered lines between star rules: its
    # message, unwrapped, goes first
    errors = [f"[ABORT] {' '.join(_box_text(box))}" for box in _boxes(lines)
              if any("[ABORT]" in l for l in box)] + errors

    # the files the input reads at run time, relative to its own folder
    files, warnings = [], []
    missing_restart = _abort_missing_file(lines) if code != 0 else None
    if missing_restart:
        files.append({"keyword": "EXT_RESTART/RESTART_FILE_NAME", "path": missing_restart,
                      "exists": False})
        warnings.append(f"EXT_RESTART RESTART_FILE_NAME {missing_restart} does not exist: CP2K "
                        "stops before the run (set RESTART 0 for a fresh start, or point it at the "
                        "run's -1.restart); the wavefunction file was not checked")
    elif code == 0:
        echo_exit = next((e[1].split("=", 1)[1] for e in echo
                          if e[1].startswith(f"{_ECHO}_EXIT=")), None)
        echoed = [e for e in echo if not e[1].startswith(f"{_ECHO}_EXIT=")]
        if echo_exit != "0":
            warnings.append(f"cp2k.psmp --echo failed (exit {echo_exit}): the restart and "
                            "wavefunction files were not checked")
        else:
            restart = _ext_restart_read([e[1] for e in echoed])
            if restart:
                files.append({"keyword": "EXT_RESTART/RESTART_FILE_NAME", "path": restart,
                              "exists": True})
            wfn, notes = _wfn_files(echoed)
            files += wfn
            warnings += notes
            warnings += [f"WFN_RESTART_FILE_NAME {f['path']} does not exist (from {folder}): CP2K "
                         "would start from the atomic guess, and a hybrid run then costs far more"
                         for f in wfn if not f["exists"]]
    return {"ok": code == 0, "build_id": build["build_id"], "exit_code": code,
            "timed_out": code == 124, "errors": errors[:20], "files": files,
            "warnings": warnings, "tail": lines[-40:]}


def check_build(facility: str, build_id: str | None = None) -> dict:
    vals = pack_values(facility)
    config.require_facility_configuration(facility)
    build = resolve_build(facility, build_id)
    env = _home_path(build["env_script"])
    data = _home_path(build["data_dir"]) if build.get("data_dir") else "''"
    # the front-end Python and the login node's stack limit, before the build's env
    body = (probe.python_lines(str(vals.get("CP2K_PYTHON") or "python3"))
            + 'echo "STACK=$(ulimit -s)"; '
            f"[ -f {env} ] && echo ENV=ok || echo ENV=missing; "
            f"[ -n {data} ] && {{ [ -d {data} ] && echo DATA=ok || echo DATA=missing; }}; "
            f"source {env} >/dev/null 2>&1; b=$(command -v cp2k.psmp); echo BIN=$b; "
            f'[ -n "$b" ] && {{ ldd "$b" | grep "not found" | sed "s/^/MISSING=/"; '
            f'cp2k.psmp --version 2>/dev/null | grep -E "CP2K version|cp2kflags"; }}; true')
    # sourcing the env and ldd on a cold filesystem can pass 30 s (G4)
    _, lines = _run_with_exit(facility, body, timeout=120)
    get = lambda key: next((l.split("=", 1)[1] for l in lines if l.startswith(key + "=")), "")
    version = next((l.split("CP2K version", 1)[1].strip() for l in lines if "CP2K version" in l), None)
    flags = next((l.split(":", 1)[1].split() for l in lines if "cp2kflags" in l), [])
    missing = [l.split("=", 1)[1].split()[0] for l in lines if l.startswith("MISSING=")]
    binary = get("BIN") or None
    py = probe.python_fields(lines)
    guard = probe.guard_fields(facility)
    return {"build_id": build["build_id"], "env_script_ok": get("ENV") == "ok",
            # informational (not part of ok): the helper scripts' Python, the login
            # node's `ulimit -s` (KiB or "unlimited"; meta-GGA runs need a big stack),
            # and whether the submit guard has a budget here (local config)
            "python_path": py["path"], "python_version": py["version"], "python_ok": py["ok"],
            "stack_limit": get("STACK") or None,
            "guard_budget_present": guard["budget_present"],
            "guard_budget_core_hours": guard["budget_core_hours"],
            "binary": binary, "version": version, "cp2kflags": flags, "missing_libs": missing,
            "data_dir_ok": get("DATA") == "ok" if build.get("data_dir") else None,
            "ok": bool(binary) and not missing and get("ENV") == "ok"
                  and get("DATA") != "missing" and version == build.get("version")}


KIND_FAMILIES = ("molopt", "uzh-pbe", "uzh-scan", "uzh-pbe0")
KIND_DEFAULT_BASIS = {"molopt": "DZVP-MOLOPT-SR-GTH", "uzh-pbe": "DZVP-MOLOPT-PBE-GTH",
                      "uzh-scan": "DZVP-MOLOPT-SCAN-GTH", "uzh-pbe0": "DZVP-MOLOPT-PBE0-GTH"}


def kinds(facility: str, elements: list[str], basis: str | None = None,
          build_id: str | None = None, family: str = "molopt",
          aux_basis: str | None = None) -> dict:
    vals = pack_values(facility)
    config.require_facility_configuration(facility)
    build = resolve_build(facility, build_id)
    if not build.get("data_dir"):
        raise ValueError(f"{build['build_id']} has no data_dir in software_registry; "
                         f"record it (see {facility}-cp2k-build).")
    elements = [e.strip() for e in elements if e and e.strip()]
    if not elements:
        raise ValueError('give the elements, e.g. ["Zr", "O", "C", "H"]')
    bad = [e for e in elements if not re.fullmatch(r"[A-Z][a-z]?", e)]
    if bad:
        raise ValueError(f"not element symbols: {bad}")
    if family not in KIND_FAMILIES:
        raise ValueError(f"family is one of {list(KIND_FAMILIES)}")
    basis = basis or KIND_DEFAULT_BASIS[family]
    for word in (basis, aux_basis):
        if word is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", word):
            raise ValueError(f"not a basis set name: {word!r}")
    if aux_basis and family == "molopt":
        raise ValueError('aux_basis comes from BASIS_ADMM_UZH: use a "uzh-*" family')
    flags = ["--family", family] + (["--aux", aux_basis] if aux_basis else [])
    args = " ".join([*flags, _home_path(build["data_dir"]), shlex.quote(basis), *elements])
    out = run_command(facility, _python_script(vals, KINDS, args))
    result = json.loads(out.strip().splitlines()[-1])
    return {"build_id": build["build_id"], "data_dir": build["data_dir"], **result}


def bench_scripts(vals: dict, machine: dict | None = None, dialect: str | None = None) -> dict[str, str]:
    """The benchmark scripts rendered with a facility's pack values: every
    {{NAME}} filled, parse_bench.py as it is. Refuses a value that would
    break the scripts' quoting or a token left unfilled.

    The scheduler arm is data (T8c): `dialect` comes from the facility facts
    or machine_probe (schedulers.dialect_of), never a `command -v srun` /
    `$SLURM_JOB_ID` guess in the script. [[SCHED_*]] tokens are filled from
    that row; the pack values may override any of them (a facility whose
    Bridge job id variable is named otherwise). Every {{NAME}} is filled from
    the pack values as before.
    """
    from hpc_codes import schedulers
    launch = str(vals.get("CP2K_BENCH_LAUNCH") or "")
    if not launch.strip() or "'" in launch:
        raise ValueError("the pack value CP2K_BENCH_LAUNCH must be a launcher line without a single "
                         f"quote, e.g. srun --ntasks={{R}} --cpus-per-task={{T}} ...: {launch!r}")
    if dialect is None:
        dialect = vals.get("SCHED") or schedulers.dialect_of(machine=machine)
    out = {}
    for name in BENCH_SCRIPT_NAMES:
        text = schedulers.render((BENCH_SCRIPTS / name).read_text(), str(dialect), vals)
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(vals[m[1]]) if m[1] in vals and not isinstance(
            vals[m[1]], (dict, list)) else m[0], text)
        left = sorted(set(re.findall(r"\{\{\w+\}\}|\[\[SCHED_\w+\]\]", text)))
        if left:
            raise ValueError(f"{name}: the pack values have nothing for {left}")
        out[name] = text
    out["parse_bench.py"] = PARSE_BENCH.read_text()
    return out


def bench_input(facility: str, xyz_path: str, name: str, out_dir: str,
                build_id: str | None = None, steps: int = 10, smoke_steps: int = 3,
                xc: str = "revPBE", d3: str = "zero", cutoff: int = 450, rel_cutoff: int = 60,
                basis: str = "DZVP-MOLOPT-SR-GTH", charge: int = 0,
                overwrite: bool = False, scripts: bool = False, frame: str | None = None,
                layouts: list[str] | None = None, run_timeout_s: int | None = None) -> dict:
    vals = pack_values(facility)
    config.require_facility_configuration(facility)
    # T8c: the scheduler arm is the facility's own facts (data), never a guess
    from hpc_codes import schedulers
    rendered = (bench_scripts(vals, dialect=schedulers.dialect_of(facts=config.load_facts(facility)))
                if scripts else {})
    src = Path(xyz_path).expanduser()
    if _bench_label.is_batch(src):
        return _label_bench_input(facility, vals, src, name, out_dir, build_id, overwrite,
                                  rendered, frame, layouts, run_timeout_s)
    if frame is not None or layouts is not None or run_timeout_s is not None:
        raise ValueError("frame, layouts and run_timeout_s are for a label batch folder "
                         "(cp2k_make_label_batch) as xyz_path, not an xyz")
    if not src.is_file():
        raise ValueError(f"{src} is not a file on this machine. For a file on a "
                         "cluster, download it first (fs_download).")
    text = src.read_text()
    _bench.check_args(name, xc, d3)
    elements = list(dict.fromkeys(_bench.read_extxyz(text)[1]))
    out = Path(out_dir).expanduser()
    # with the scripts, out_dir is the benchmark folder and the inputs go in inputs/
    where = out / "inputs" if scripts else out
    targets = [where / f"{name}.inp", where / f"{name}-smoke.inp"]
    existing = [str(t) for t in [*targets, *(out / f for f in rendered)] if t.exists()]
    if existing and not overwrite:
        raise ValueError(f"{existing} exist; pass overwrite=true to replace them")
    k = kinds(facility, elements, basis, build_id)
    if k["errors"]:
        raise ValueError(f"no {basis} kind in {k['data_dir']} for: {k['errors']}")
    texts, info = _bench.bench_inputs(text, src.name, name, k["kinds"], steps, smoke_steps,
                                      xc, d3, cutoff, rel_cutoff, charge)
    where.mkdir(parents=True, exist_ok=True)
    for fname, body in texts.items():
        (where / fname).write_text(body)
    result = {"inputs": [str(t) for t in targets], "build_id": k["build_id"], **info}
    if scripts:
        for fname, body in rendered.items():
            (out / fname).write_text(body)
            (out / fname).chmod(0o755)
        result["scripts"] = [str(out / f) for f in rendered]
        result["submit_fields"] = {
            "executable": "bash bench_job.sh",
            "environment": {"SMOKE_INPUT": f"{name}-smoke.inp", "SCAN_INPUT": f"{name}.inp",
                            "VALIDATE_INPUT": "none",
                            "CP2K_ENV": resolve_build(facility, k["build_id"])["env_script"]}}
    return result


def _label_bench_input(facility, vals, src, name, out_dir, build_id, overwrite, rendered,
                       frame, layouts, run_timeout_s) -> dict:
    """kairo SP-1b: a single-point layout scan of a label batch's own input.

    The one input is both SMOKE_INPUT (the first layout, which checks the run
    at all) and SCAN_INPUT (the other layouts), so no layout runs twice;
    cp2k_bench_records then takes both stage folders and records every
    layout as run_type single_point with the label method."""
    from hpc_codes import launch as _launch
    _bench.check_args(name, "revPBE", "none")
    if layouts is None:
        layouts = str(vals.get("CP2K_SCAN_LAYOUTS") or "").split()
    layouts = list(dict.fromkeys(str(l) for l in layouts))
    bad = [l for l in layouts if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", l)]
    if bad or not layouts:
        raise ValueError(f"layouts are <ranks>x<threads> such as 16x1 or 4x4: {bad or layouts}")
    text, info = _bench_label.label_input(str(src), name, frame)
    warnings = list(info.pop("warnings"))
    cores = int(vals["CP2K_CORES_PER_NODE"])
    off = [l for l in layouts if int(l.split("x")[0]) * int(l.split("x")[1]) != cores]
    if off and not vals.get("CP2K_PARTIAL_NODE"):
        warnings.append(f"layouts {off} do not use all {cores} cores of a node: launch_plan matches "
                        "only full-node records on this facility, so those are timed but never planned")
    tmo = int(run_timeout_s or info["input_walltime_s"] or 0)
    if tmo < 60:
        raise ValueError("give run_timeout_s (seconds one single point may take, e.g. 1.5x a "
                         "measured or estimated time); the input has no WALLTIME to start from")
    if not run_timeout_s:
        warnings.append(f"run_timeout_s defaults to the input's WALLTIME ({tmo} s), the per-frame "
                        "production limit: pass a shorter run_timeout_s to keep the job short")
    if info["input_walltime_s"] and tmo > info["input_walltime_s"]:
        warnings.append(f"run_timeout_s {tmo} s is above the input's WALLTIME "
                        f"({info['input_walltime_s']} s): CP2K stops itself first")
    need = (len(layouts) * (tmo + _launch.BENCH_RUN_MARGIN_S) + _launch.BENCH_OVERHEAD_S)
    limit = max(_launch.DURATION_FLOOR_S, math.ceil(need / 60) * 60)
    if limit > _launch.BENCH_MAX_S:
        warnings.append(f"the scan needs a {_launch._hms(limit)} job, above the "
                        f"{_launch._hms(_launch.BENCH_MAX_S)} launch_plan plans for a benchmark: use "
                        "submit_fields' duration and BENCH_LIMIT_S, and check the queue allows it")

    out = Path(out_dir).expanduser()
    where = out / "inputs" if rendered else out
    target = where / f"{name}.inp"
    existing = [str(t) for t in [target, *(out / f for f in rendered)] if t.exists()]
    if existing and not overwrite:
        raise ValueError(f"{existing} exist; pass overwrite=true to replace them")
    where.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    result = {"inputs": [str(target)], "build_id": resolve_build(facility, build_id)["build_id"],
              "source": str(src), **info, "layouts": layouts, "run_timeout_s": tmo,
              "warnings": warnings,
              "record_with": {"run_type": "single_point", "input_name": f"{name}.inp",
                              "stages": ["stage1", "stage2"]}}
    if rendered:
        for fname, body in rendered.items():
            (out / fname).write_text(body)
            (out / fname).chmod(0o755)
        result["scripts"] = [str(out / f) for f in rendered]
        result["submit_fields"] = {
            "executable": "bash bench_job.sh",
            "duration": _launch._hms(limit),
            "environment": {"SMOKE_INPUT": f"{name}.inp", "SCAN_INPUT": f"{name}.inp",
                            "VALIDATE_INPUT": "none", "SMOKE_LAYOUTS": layouts[0],
                            "SCAN_LAYOUTS": " ".join(layouts[1:]) or layouts[0],
                            "SMOKE_TIMEOUT": str(tmo), "SCAN_TIMEOUT": str(tmo),
                            "BENCH_LIMIT_S": str(limit),
                            "CP2K_ENV": resolve_build(facility, build_id)["env_script"]}}
    return result


DRYRUN_CASES = ("pass", "fail_layout", "time_limit")
# set by the tool or by dryrun.sh itself; a setting must not override them
_DRYRUN_RESERVED = {"PATH", "HOME", "BASH_ENV", "ENV", "IFS", "BENCH", "BENCH_START", "REF_OUT",
                    "FAIL_LAYOUT", "JOB", "DRY_NODES"}
_DRYRUN_GUARD = "stub srun is not first on PATH"
DRYRUN_SCRATCH = "agent/work/cp2k-dryrun"


def _dryrun_env(settings: dict) -> list[str]:
    words = []
    for k, v in (settings or {}).items():
        if (not re.fullmatch(r"[A-Z][A-Z0-9_]*", k) or k in _DRYRUN_RESERVED
                or k.startswith(("SLURM_", "LD_", "DYLD_"))):
            raise ValueError(f"not a benchmark setting the dry run may take: {k!r}")
        words.append(f"{k}={shlex.quote(str(v))}")
    return words


def _dryrun_expected(case: str, code: int, lines: list[str], job: bool, layout: str | None):
    if case == "pass":
        ok = code == 0 and (job or any("all stages passed" in l for l in lines))
        return ok, "" if ok else "the dry run did not pass"
    if case == "fail_layout":
        hit = any("FAILED:" in l and layout in l for l in lines)
        ok = code != 0 and hit and not any("all stages passed" in l for l in lines)
        return ok, "" if ok else f"the job did not stop on the failing layout {layout}"
    ok = code != 0 and any("NOT STARTED" in l for l in lines)
    return ok, "" if ok else "the time guard did not refuse a run"


def bench_dryrun(facility: str, bench_dir: str, ref_out: str, settings: dict | None = None,
                 cases: list[str] | None = None, fail_layout: str | None = None,
                 time_limit_s: int = 60, job_script: str | None = None, nodes: int = 4,
                 keep_scratch: bool = False) -> dict:
    vals = pack_values(facility)
    config.require_facility_configuration(facility)
    cases = list(cases or DRYRUN_CASES)
    bad = [c for c in cases if c not in DRYRUN_CASES]
    if bad or not cases:
        raise ValueError(f"unknown dry-run cases {bad}; choose from {list(DRYRUN_CASES)}")
    if job_script is not None and not re.fullmatch(r"[A-Za-z0-9._-]+\.sh", job_script):
        raise ValueError(f"job_script is a script name in bench_dir, e.g. multinode_layouts_job.sh: {job_script!r}")
    if int(nodes) < 1:
        raise ValueError("nodes must be at least 1")
    settings = {k: str(v) for k, v in (settings or {}).items()}
    env = _dryrun_env(settings)
    job = job_script is not None
    if "fail_layout" in cases and not fail_layout:
        if job:
            layouts = settings.get("LAYOUTS", "").split()
        else:
            smoke = set(settings.get("SMOKE_LAYOUTS", vals.get("CP2K_SMOKE_LAYOUTS", "")).split())
            scan = settings.get("SCAN_LAYOUTS", vals.get("CP2K_SCAN_LAYOUTS", "")).split()
            layouts = [l for l in scan if l not in smoke] or scan
        if not layouts:
            raise ValueError("give fail_layout, or LAYOUTS / SCAN_LAYOUTS in settings")
        # the second per-node layout of a multi-node job: the first is the baseline
        fail_layout = layouts[min(1, len(layouts) - 1)] if job else layouts[-1]
    if fail_layout and not re.fullmatch(r"\d+x\d+", fail_layout):
        raise ValueError(f"fail_layout is <ranks>x<threads>, e.g. 8x14: {fail_layout!r}")

    bench = _home_path(bench_dir)
    script = f"{bench}/dryrun.sh"
    results = []
    for case in cases:
        case_env = list(env)
        if case == "fail_layout":
            r, t = (int(x) for x in fail_layout.split("x"))
            # the stub srun sees the job's total ranks; a multi-node layout is per node
            case_env.append(f"FAIL_LAYOUT={r * int(nodes) if job else r}x{t}")
        if case == "time_limit":
            case_env.append(f"BENCH_LIMIT_S={int(time_limit_s)}")
        if job:
            case_env += [f"JOB={job_script}", f"DRY_NODES={int(nodes)}"]
        case_env.append(f"REF_OUT={_home_path(ref_out)}")
        # a scratch folder of the tool's own, removed afterwards: the benchmark
        # folder is only read
        body = (f"grep -q {shlex.quote(_DRYRUN_GUARD)} {script} || {{ echo HPC_DRYRUN_NO_GUARD; exit 97; }}; "
                f'mkdir -p "$HOME"/{DRYRUN_SCRATCH} && '
                f'S=$(mktemp -d "$HOME"/{DRYRUN_SCRATCH}/{case}.XXXXXX) || exit 98; '
                f"env {' '.join(case_env)} timeout 300 bash {script} {bench} \"$S\" dry-{case}; rc=$?; "
                f'echo "HPC_DRYRUN_SCRATCH=$S"; '
                + ("" if keep_scratch else
                   f'case "$S" in "$HOME"/{DRYRUN_SCRATCH}/{case}.*) rm -rf -- "$S";; esac; ')
                + "exit $rc")
        # the dry run allows itself `timeout 300` (G4)
        code, lines = _run_with_exit(facility, body, timeout=330)
        if "HPC_DRYRUN_NO_GUARD" in lines:
            raise RuntimeError(f"{bench_dir}/dryrun.sh is missing or has no stub-srun check; "
                               "upload the benchmark skill's scripts/dryrun.sh first")
        scratch = next((l.split("=", 1)[1] for l in lines if l.startswith("HPC_DRYRUN_SCRATCH=")), None)
        lines = [l for l in lines if not l.startswith("HPC_DRYRUN_SCRATCH=")]
        expected, why = _dryrun_expected(case, code, lines, job, fail_layout)
        results.append({
            "case": case, "exit_code": code, "expected": expected, "why": why,
            "stages_run": [m.group(1) for l in lines
                           if (m := re.fullmatch(r"##### (stage\w+) #####", l.strip()))],
            "failed": [l.split("FAILED:", 1)[1].strip() for l in lines if "FAILED:" in l],
            "not_started": [l.strip("= ").split(" NOT STARTED")[0] for l in lines if "NOT STARTED" in l],
            **({"fail_layout": fail_layout} if case == "fail_layout" else {}),
            **({"scratch": scratch} if keep_scratch else {}),
            "log_tail": lines[-40:]})
    return {"ok": all(r["expected"] for r in results), "bench_dir": bench_dir,
            "job_script": job_script, "cases": results}


# metric per run type: an MD step is timed per step, the rest as whole runs
_METRIC = {"aimd_step": "s_per_step", "single_point": "wall_s", "geo_opt": "wall_s",
           "cell_opt": "wall_s"}


def _run_reason(run: dict) -> str | None:
    """Why a parsed run is not a usable timing, or None if it is."""
    if not run["done"]:
        return "did not finish (no PROGRAM ENDED: failed, killed or timed out)"
    if run["scf_nc"]:
        return f"SCF not converged in {run['scf_nc']} force evaluation(s) after the first"
    if run["dE_max"] is None:
        return "no energies to compare with the other layouts"
    if not run["ok"]:
        return (f"energy or forces differ from the other layouts (dE_max {run['dE_max']:.1e} Ha"
                + (f", dF_max {run['dF_max']:.1e} Ha/bohr)" if run["dF_max"] is not None else ")"))
    if not run["s_per_step"]:
        return "no timed steps"
    return None


def bench_records(facility: str, system: dict, method: dict, run_type: str,
                  parsed: dict | None = None, stage_dirs: list[str] | None = None,
                  input_name: str | None = None, nodes: int = 1, build_id: str | None = None,
                  job_ids: list[str] | None = None, date: str | None = None,
                  node_type: str | None = None, tag: str | None = None) -> dict:
    vals = pack_values(facility)
    if run_type not in _METRIC:
        raise ValueError(f"run_type is one of {list(_METRIC)}: {run_type!r}")
    if (parsed is None) == (stage_dirs is None):
        raise ValueError("give either parsed (a cp2k_bench_parse result) or stage_dirs")
    nodes = int(nodes)
    if nodes < 1:
        raise ValueError("nodes must be at least 1")
    if tag is not None and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", tag):
        raise ValueError(f"tag is a short lower-case id part, e.g. lda or ot-fullall: {tag!r}")
    if parsed is None:
        config.require_facility_configuration(facility)
    build = resolve_build(facility, build_id)
    if parsed is None:
        parsed = bench_parse(facility, stage_dirs)
    date = date or datetime.date.today().isoformat()

    runs = parsed.get("runs") or []
    if input_name:
        name = input_name.rsplit("/", 1)[-1].removesuffix(".inp")
        runs = [r for r in runs if r["input"] == name]
    inputs = sorted({r["input"] for r in runs})
    if len(inputs) != 1:
        raise ValueError(f"the runs are of {len(inputs)} inputs {inputs}: give input_name, the one "
                         "the system and method describe" if inputs else
                         "no runs to record" + (f" of {input_name}" if input_name else ""))
    jobs = {r["job"].split("/")[0] for r in runs}
    if any(j.startswith("dry") for j in jobs):
        raise ValueError("these are dry-run results (a stub copies one cp2k.out): nothing to record")
    if any(r["R"] % nodes for r in runs):
        raise ValueError(f"a run's ranks do not divide over {nodes} nodes: is nodes right?")
    want_sp = run_type != "aimd_step"
    if any(r["done"] and r["sp"] != want_sp for r in runs):
        raise ValueError(f"run_type {run_type} but the runs are "
                         f"{'single points' if not want_sp else 'MD'}: is run_type right?")

    partition = vals["CP2K_PARTITION"]
    cores = int(vals["CP2K_CORES_PER_NODE"])
    if node_type is None:
        # the label the facility's records already use, so queries line up
        known = records.query(facility, "benchmarks", {"partition": partition}, ["node_type"])
        node_type = known[0]["node_type"] if known else f"{partition}, {cores} cores"

    layouts = {}
    for r in runs:
        layouts.setdefault((r["R"], r["T"]), []).append(r)
    usable = {k: [r for r in reps if _run_reason(r) is None] for k, reps in layouts.items()}
    mean = {k: sum(r["s_per_step"] for r in reps) / len(reps) for k, reps in usable.items() if reps}
    pure_mpi = next((v for (R, T), v in mean.items() if T == 1 and R * T == nodes * cores), None)
    label = re.sub(r"[^a-z0-9]", "", system.get("label", "").lower()) if isinstance(system, dict) else ""
    short = run_type.replace("_", "")

    bench, prov = [], []
    for (R, T), reps in sorted(layouts.items()):
        rpn = R // nodes
        rid = f"{facility}-cp2k-{date}-{label}-{short}-{nodes}n-{rpn}x{T}" + (f"-{tag}" if tag else "")
        ok = (R, T) in mean
        value = mean[(R, T)] if ok else next((r["s_per_step"] for r in reps if r["s_per_step"]), 0.0)
        extra = {}
        first = [r["first_s"] for r in usable[(R, T)] if r["first_s"] is not None]
        if ok and not want_sp and first:
            extra["first_step_s"] = round(sum(first) / len(first), 3)
        if ok and pure_mpi and R * T == nodes * cores:
            extra["speedup_vs_pure_mpi"] = round(pure_mpi / value, 3)
        rec = {"id": rid, "facility": facility, "partition": partition, "node_type": node_type,
               "code": "cp2k", "version": str(build["version"]), "build_id": build["build_id"],
               "system": system, "method": method, "run_type": run_type, "nodes": nodes,
               "ranks_per_node": rpn, "threads_per_rank": T,
               "metric": {"name": _METRIC[run_type], "value": round(float(value), 4)},
               **({"extra": extra} if extra else {}),
               "job_id": None, "date": date, "valid": ok}
        if not ok:
            rec["reason"] = _run_reason(reps[0])
        if len(reps) > 1:
            rec["notes"] = (f"{len(reps)} repeats ({len(usable[(R, T)])} usable): "
                            + ", ".join(f"{r['s_per_step']:.3f}" if r["s_per_step"] else "none"
                                        for r in sorted(reps, key=lambda r: r["rep"])))
        bench.append(rec)
        ids = sorted(job_ids) if job_ids else sorted({r["job"].split("/")[0] for r in reps})
        prov.append({"id": rid, "benchmark_id": rid, "job_ids": [str(j) for j in ids]})

    # every record valid before any is written: no half-recorded benchmark
    errs = [e for rec in bench for e in records.errors(facility, "benchmarks", rec)]
    errs += [e for p in prov for e in records.errors(facility, "benchmarks_provenance", p)]
    ids = [r["id"] for r in bench]
    errs += [f"two layouts would share the id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    if errs:
        raise records.RecordsError("nothing appended:\n  " + "\n  ".join(errs)
                                   + ("\n(an id that exists: pass a tag, or supersede the old record)"
                                      if any("already exists" in e for e in errs) else ""))
    for rec in bench:
        records.append(facility, "benchmarks", rec)
    for p in prov:
        records.append(facility, "benchmarks_provenance", p)
    return {"appended": ids, "valid": [r["id"] for r in bench if r["valid"]],
            "invalid": {r["id"]: r["reason"] for r in bench if not r["valid"]},
            "provenance": [p["id"] for p in prov], "records": bench,
            "check_errors": records.check(facility)["errors"]}


# ---------------------------------------------------------------------------
# record_from_run (G24): one production run -> one benchmarks record
# ---------------------------------------------------------------------------

_RUN_TYPES = {"ENERGY": "single_point", "ENERGY_FORCE": "single_point",
              "GEO_OPT": "geo_opt", "CELL_OPT": "cell_opt", "MD": "aimd_step"}


def _id_part(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


# The forms a benchmarks system block takes, said in full in every refusal about it (N2: workers
# passed elements as a list and periodic as true, then fixed the arguments by trial).
_SYSTEM_FORM = ('system={"label": "H2O-128", "elements": {"H": 256, "O": 128}, "periodic": "xyz", '
                '"kpoints": "gamma"} (elements: symbol -> count; periodic: xyz, xy, z or none; '
                'atoms and electrons come from the output)')
_METHOD_FORM = ('method={"functional": "revPBE", "dispersion": "D3", "basis": "DZVP-MOLOPT-SR-GTH", '
                '"cutoff_ry": 450, "rel_cutoff_ry": 60, "hybrid": false, "scf": "OT DIIS"}')


def _plain_system(system: dict | None, base: dict, natoms: int) -> dict | None:
    """The caller's system block in the schema's form: periodic true/false is
    xyz/none, and elements given as a list (one symbol per atom, [symbol,
    count] pairs, or the symbols of like's composition) become the mapping.
    Anything else is left for the refusal that names the form."""
    if not system:
        return system
    out = dict(system)
    if isinstance(out.get("periodic"), bool):
        out["periodic"] = "xyz" if out["periodic"] else "none"
    els = out.get("elements")
    if isinstance(els, (list, tuple)):
        if els and all(isinstance(e, (list, tuple)) and len(e) == 2 for e in els):
            out["elements"] = {str(a): int(n) for a, n in els}
        elif all(isinstance(e, str) for e in els) and len(els) == natoms:
            out["elements"] = {a: els.count(a) for a in dict.fromkeys(els)}
        elif (all(isinstance(e, str) for e in els)
              and set(els) == set((base.get("system") or {}).get("elements") or {})):
            del out["elements"]      # like's composition, named by its symbols only
    return out


def _like_key(rec: dict, need_system: bool, need_method: bool) -> str:
    """What a like= would copy that the caller did not give: the system
    block (less what the output gives) and the method block (less scf, the
    solver's wording, which records of one method word differently)."""
    sys_ = {k: v for k, v in (rec.get("system") or {}).items()
            if k not in ("atoms", "electrons", "cell_volume_A3")}
    meth = {k: v for k, v in (rec.get("method") or {}).items() if k != "scf"}
    return json.dumps([sys_ if need_system else None, meth if need_method else None], sort_keys=True)


def _default_like(facility: str, parsed: dict, need_system: bool = True,
                  need_method: bool = True) -> tuple[dict | None, list[str]]:
    """N2: the CP2K benchmarks records of the output's system (same atoms,
    same electrons when both say, D3 or not as the output's dispersion
    energy). One system and method among them (only the block the caller
    did not give counts) is like=; several are named in the refusal. The
    base is that one's newest record of this run type, else its newest."""
    gone = records.superseded(facility, "benchmarks")
    found = [r for r in records.query(facility, "benchmarks", {"code": "cp2k"})
             if r.get("id") not in gone and r.get("valid") is not False
             and (r.get("system") or {}).get("atoms") == parsed["natoms"]
             and (r.get("method") or {}).get("functional")]
    if parsed.get("electrons"):
        found = [r for r in found if (r["system"].get("electrons") or parsed["electrons"])
                 == parsed["electrons"]]
    if "dispersion_ha" in parsed:
        has_d3 = parsed["dispersion_ha"] is not None
        found = [r for r in found if bool(r["method"].get("dispersion")) == has_d3]
    groups: dict[str, list[dict]] = {}
    for r in found:
        groups.setdefault(_like_key(r, need_system, need_method), []).append(r)
    run_type = _RUN_TYPES.get(str(parsed.get("run_type")).upper())
    newest = [max(g, key=lambda r: (r.get("run_type") == run_type, str(r.get("date")), r["id"]))
              for g in groups.values()]
    if len(newest) == 1:
        return newest[0], []
    return None, sorted(r["id"] for r in newest)


def _free_id(facility: str, rid: str, job_id: str | None, tag_given: bool) -> tuple[str, str | None]:
    """N2: an id that exists gets the job id (or -2, -3, ...) appended, so two
    runs of one layout on one date both record. A tag the caller chose is
    kept as given (the refusal says so), and a job that is already recorded
    is refused: recording it twice would double its weight."""
    if job_id:
        prov = records.query(facility, "benchmarks_provenance", {})
        done = [p["benchmark_id"] for p in prov if str(job_id) in (p.get("job_ids") or [])]
        if done:
            raise records.RecordsError(f"job {job_id} is already recorded as {done[0]} "
                                       "(benchmarks_provenance): nothing appended")
    taken = {r["id"] for r in records.query(facility, "benchmarks", {})}
    if rid not in taken or tag_given:
        return rid, None
    head, layout = rid.rsplit("-", 2)[0], "-".join(rid.rsplit("-", 2)[1:])
    if job_id and f"{head}-j{_id_part(job_id)}-{layout}" not in taken:
        new = f"{head}-j{_id_part(job_id)}-{layout}"
    else:
        n = 2
        while f"{head}-{n}-{layout}" in taken:
            n += 1
        new = f"{head}-{n}-{layout}"
    return new, f"{rid} exists (another run of this layout on this date): recorded as {new}"


def record_from_run(facility: str, parsed: dict, nodes: int, like: str | None = None,
                    system: dict | None = None, method: dict | None = None,
                    job_id: str | None = None, build_id: str | None = None,
                    date: str | None = None, tag: str | None = None,
                    notes: str | None = None, dry_run: bool = False) -> dict:
    """Build a benchmarks record (plus its provenance) from a parsed CP2K
    output, validate it, and append it unless dry_run. Local only: the
    parse result is hyogo's cp2k_parse_output, passed in as data."""
    if not isinstance(parsed, dict) or "cost" not in parsed or "run_type" not in parsed:
        raise ValueError("parsed must be a cp2k_parse_output result (hyogo): "
                         "fs_download the .out, then cp2k_parse_output")
    for key in ("ranks", "threads", "started"):
        if key not in parsed:
            raise ValueError(f"parsed has no {key!r}: it is from an older cp2k_parse_output; "
                             "restart the session and parse again")
    run_type = _RUN_TYPES.get(str(parsed["run_type"]).upper())
    if run_type is None:
        raise ValueError(f"run type {parsed['run_type']!r} has no benchmarks run_type "
                         f"(recorded: {sorted(_RUN_TYPES)})")
    nodes = int(nodes)
    R, T = parsed["ranks"], parsed["threads"]
    if nodes < 1 or not R or not T or R % nodes:
        raise ValueError(f"{R} ranks do not divide over {nodes} node(s): is nodes right?")
    if tag is not None and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", tag):
        raise ValueError(f"tag is a short lower-case id part, e.g. hse06 or pbe0-hse06cell: {tag!r}")

    base, warnings, like_source = {}, [], "argument" if like else None
    if like:
        found = records.query(facility, "benchmarks", {"id": like})
        if not found:
            raise ValueError(f"no benchmarks record {like!r} on {facility} (records_query to list them)")
        base = found[0]
    elif not (system or {}).get("label") or not (method or {}).get("functional"):
        # N2: no like and no whole blocks: the one recorded system and method of this output's atoms
        base, several = _default_like(facility, parsed, not (system or {}).get("label"),
                                      not (method or {}).get("functional"))
        if base:
            like, like_source = base["id"], "default"
            warnings.append(f"like={like} chosen by itself: the only system and method recorded for "
                            f"{parsed['natoms']} atoms (its scf: {base['method'].get('scf')!r}). Check "
                            "they are this run's (method={...} overrides a key), or pass like= / "
                            "system= and method= yourself")
        else:
            base = {}
            which = (f"one of {', '.join(several[:6])}" + (" ..." if len(several) > 6 else "")
                     if several else f"<a benchmarks id> (none has {parsed['natoms']} atoms)")
            raise ValueError("no system/method to record: pass like=" + which + " of the same system "
                             f"and method, or both blocks: {_SYSTEM_FORM}, {_METHOD_FORM}")
    system = _plain_system(system, base, parsed["natoms"])
    sys_ = {**(base.get("system") or {}), **(system or {})}
    meth = {**(base.get("method") or {}), **(method or {})}
    if not sys_.get("label") or not meth.get("functional"):
        raise ValueError("no system/method to record: pass like=<a benchmarks id> of the same "
                         f"system and method, or both blocks: {_SYSTEM_FORM}, {_METHOD_FORM}")
    form = []
    if not isinstance(sys_.get("elements"), dict):
        form.append(f"system.elements is a mapping symbol -> count, not {sys_.get('elements')!r}")
    if sys_.get("periodic") not in ("xyz", "xy", "z", "none"):
        form.append(f"system.periodic is xyz, xy, z or none, not {sys_.get('periodic')!r}")
    if form:
        raise ValueError("nothing appended: " + "; ".join(form) + f". The block: {_SYSTEM_FORM}")
    if sys_.get("atoms") not in (None, parsed["natoms"]):
        raise ValueError(f"system {sys_['label']} has {sys_['atoms']} atoms but the output has "
                         f"{parsed['natoms']}: wrong like= or a different structure")
    sys_["atoms"] = parsed["natoms"]
    if parsed.get("electrons"):
        sys_["electrons"] = parsed["electrons"]
    if (parsed.get("cell") or {}).get("volume") and "cell_volume_A3" not in (system or {}):
        sys_["cell_volume_A3"] = round(parsed["cell"]["volume"], 1)
    elif "cell_volume_A3" in sys_ and "cell_volume_A3" not in (system or {}):
        # G32: the output prints no cell, so the volume would come from `like`,
        # which may be another geometry (PBE0 on the HSE06 cell got the PBE one)
        del sys_["cell_volume_A3"]
        warnings.append(f"cell_volume_A3 not copied from {like} (it may be another geometry and "
                        "the output prints no cell): pass system={\"cell_volume_A3\": ...} "
                        "to record it")

    vals = pack_values(facility)
    cores = int(vals["CP2K_CORES_PER_NODE"])
    if build_id or not base:
        build = resolve_build(facility, build_id)
        build_fields = {"build_id": build["build_id"]}
        version = str(build["version"])
    else:
        build_fields = {k: base[k] for k in ("build_id", "build_external", "build_desc") if k in base}
        version = str(base["version"])
    printed = (parsed.get("version") or "").rsplit(" ", 1)[-1]
    if printed and printed != version:
        warnings.append(f"the output is CP2K {printed} but the build recorded is {version}")
    partition = base.get("partition") or vals["CP2K_PARTITION"]
    node_type = base.get("node_type")
    if not node_type:
        known = records.query(facility, "benchmarks", {"partition": partition}, ["node_type"])
        node_type = known[0]["node_type"] if known else f"{partition}, {cores} cores"

    cost, opt, scf = parsed["cost"] or {}, parsed.get("opt") or {}, parsed.get("scf") or {}
    wall = cost.get("cp2k_s")
    reason, extra, said = None, {}, []
    if not parsed["finished"] and not (opt.get("steps") or (parsed.get("md") or {}).get("steps")):
        reason = "did not finish (no PROGRAM ENDED) and no completed steps"
    elif scf.get("not_converged"):
        reason = f"SCF not converged in {scf['not_converged']} force evaluation(s)"
    if run_type == "single_point":
        name, value = "wall_s", wall
        timers = dict(cost.get("top_timers") or [])
        if "qs_forces" in timers:
            extra["forces_s"] = round(timers["qs_forces"], 1)
        if scf.get("steps"):
            extra["scf_steps"] = sum(scf["steps"])
    elif run_type == "aimd_step":
        name, value = "s_per_step", (parsed.get("md") or {}).get("s_per_step")
        said.append(f"{(parsed.get('md') or {}).get('steps')} MD steps")
    else:
        steps = opt.get("steps") or 0
        times = opt.get("step_times_s") or []
        # finished: whole CP2K time / steps, as the earlier records (setup and
        # step 0 included, so launch_plan's value x steps is the job's time);
        # killed by the walltime there is no total, so the steps' own times
        if wall and steps:
            name, value = "s_per_step", wall / steps
        else:
            name, value = "s_per_step", (sum(times) / steps if times and steps else None)
            if value:
                said.append("no CP2K total time (killed?): per step from OPT| Used time")
        if times:
            extra["first_step_s"] = round(times[0], 1)
        extra["opt_steps"] = steps
        said.append(f"{'converged' if opt.get('converged') else 'NOT converged'} in {steps} steps"
                    + (f", {wall:.0f} s total (per step includes the first)" if wall else ""))
        if run_type == "cell_opt" and opt.get("internal_pressure_bar") is not None:
            extra["final_pressure_bar"] = round(opt["internal_pressure_bar"], 2)
        if parsed.get("cell"):
            said.append(f"final a {parsed['cell']['a']:.4f} A, V {parsed['cell']['volume']:.1f} A^3")
        if not opt.get("converged"):
            warnings.append("the optimisation did not converge: the per-step time is still "
                            "a valid timing, but continue the run (@SET RESTART 1)")
    if value is None and reason is None:
        reason = "no timing in the output (no CP2K total time / steps)"
    if parsed.get("gap_ev") is not None:
        said.append(f"gap {parsed['gap_ev']:.3f} eV")
    if cost.get("peak_mib"):
        extra["peak_mib_per_rank"] = int(cost["peak_mib"])
    hfx = cost.get("hfx") or {}
    if hfx.get("eri_ram_mib") is not None:
        extra["hfx_eri_mib"] = int(hfx["eri_ram_mib"])
    spent = wall or (sum(opt.get("step_times_s") or []) or None)
    if spent:
        extra["core_hours"] = round(spent * nodes * cores / 3600, 1)

    # The date goes into the id, so a dry run and the real call must agree on it. CP2K's own start stamp is the
    # compute node's clock, which can be hours off the scheduler's: with a job id, say so before anything is
    # appended, so the caller passes the scheduler's date to both calls (a dry run without date got the
    # node's day, the real call with the scheduler's date the next day: two different ids for one run).
    if date:
        date_source = "argument"
    elif parsed.get("started"):
        date, date_source = parsed["started"], "cp2k_stamp"
        if job_id:
            warnings.append(f"date {date} is CP2K's own start stamp, the compute node's clock, which can be "
                            "hours off the scheduler's: pass date = the scheduler's start date "
                            "(get_job_status: status.meta_data.start_time, YYYY-MM-DD) to the dry run and the "
                            "real call alike, or the record id may change between them")
    else:
        date, date_source = datetime.date.today().isoformat(), "today"
    rpn = R // nodes
    tag_given = tag is not None
    tag = tag or _id_part(meth["functional"]) or None
    rid = (f"{facility}-cp2k-{date}-{_id_part(sys_['label'])}-{_id_part(run_type)}"
           + (f"-{tag}" if tag else "") + f"-{nodes}n-{rpn}x{T}")
    rid, moved = _free_id(facility, rid, job_id, tag_given)
    if moved:
        warnings.append(moved + ": give the dry run and the real call the same arguments")
    rec = {"id": rid, "facility": facility, "partition": partition, "node_type": node_type,
           "code": "cp2k", "version": version, **build_fields,
           "system": sys_, "method": meth, "run_type": run_type, "nodes": nodes,
           "ranks_per_node": rpn, "threads_per_rank": T,
           "metric": {"name": name, "value": round(float(value or 0.0), 3)},
           **({"extra": extra} if extra else {}),
           "job_id": None, "date": date, "valid": reason is None}
    if reason:
        rec["reason"] = reason
    text = "; ".join(x for x in [*said, notes or ""] if x)
    text += (f". From {parsed.get('project') or 'the output'}" + (f", job {job_id}" if job_id else "")
             + " (cp2k_record_from_run)")
    rec["notes"] = text.lstrip(". ")
    prov = {"id": rid, "benchmark_id": rid, "job_ids": [str(job_id)]} if job_id else None

    errs = records.errors(facility, "benchmarks", rec)
    if prov:
        errs += records.errors(facility, "benchmarks_provenance", prov)
    if errs:
        raise records.RecordsError("nothing appended:\n  " + "\n  ".join(errs)
                                   + ("\n(an id that exists: pass a tag, or supersede the old record)"
                                      if any("already exists" in e for e in errs) else ""))
    out = {"id": rid, "valid": rec["valid"], "record": rec, "provenance": prov,
           "warnings": warnings, "date_source": date_source, "like": like,
           "like_source": like_source, "appended": False,
           # the record's job_id stays null (shared records keep it null); the job is in provenance
           "job_id_in": f"benchmarks_provenance {rid}" if prov else None}
    if dry_run:
        return out
    records.append(facility, "benchmarks", rec)
    if prov:
        records.append(facility, "benchmarks_provenance", prov)
    out["appended"] = True
    return out
