"""Read-only checks that a recorded build still runs on the cluster (lammps, raspa).

cp2k_check_build (hpc_codes/cp2k/tools.py) is the model: resolve the
software_registry record, source its env script on the login node, find the
binary, list shared libraries that don't resolve (ldd), and read what the
binary says about itself. Each code's own facts (LAMMPS: installed packages
against the record's variant.libs; RASPA: its version line) are parsed here, so
kairo's E0 can ask one tool per code whether the run's code is usable.
"""
import re
import shlex

from hpc_agent_core import config
from hpc_agent_core.middleware import norm_path, run_command
from hpc_codes import packs


def _home_path(path: str) -> str:
    p = norm_path(path)
    return shlex.quote(p) if p.startswith("/") else '"$HOME"/' + shlex.quote(p)


def _run(facility: str, body: str, timeout: float = 120) -> list[str]:
    # stdin closed: an MPI binary started on the login node waits on an open stdin
    out = run_command(facility, f"( {body} ) </dev/null 2>&1; true", timeout=timeout)
    return out.rstrip("\n").splitlines()


def _probe_body(env: str, binary: str, info_cmd: str) -> str:
    return (f"[ -f {env} ] && echo ENV=ok || echo ENV=missing; "
            f"source {env} >/dev/null 2>&1; b={binary}; "
            f'[ -x "$b" ] && echo BIN=$b || echo BIN=; '
            f'[ -x "$b" ] && {{ ldd "$b" | grep "not found" | sed "s/^/MISSING=/"; '
            f"{info_cmd}; }}; true")


def _get(lines: list[str], key: str) -> str:
    return next((l.split("=", 1)[1] for l in lines if l.startswith(key + "=")), "")


def parse_lammps_help(lines: list[str]) -> dict:
    """Version and installed packages from `lmp -h` output."""
    version = next((m.group(1) for l in lines
                    if (m := re.search(r"Simulator - (\d{1,2} \w{3} \d{4})", l))), None)
    pkgs, on = [], False
    for l in lines:
        if l.startswith("Installed packages:"):
            on = True
            continue
        if on:
            # "List of individual style options ..." (to Jul 2026), "Lists of
            # individual styles included ..." (Sep 2026 on)
            if l.startswith(("List of individual style", "Lists of individual style")):
                break
            pkgs += l.split()
    pair = None
    m = next((i for i, l in enumerate(lines) if l.startswith("* Pair styles:")), None)
    if m is not None:
        words = []
        for l in lines[m + 1:]:
            if l.startswith("* "):
                break
            words += l.split()
        pair = words
    return {"version": version, "packages": pkgs, "pair_styles": pair}


def _binary_path(build: dict, conventional: str) -> str:
    """The binary of a recorded build: whatever the record says (exe_path),
    else the code's conventional name under install_path/bin. Never a fixed
    path: a build may install elsewhere (the verlet lesson: `bin/lmp_mpi` was
    hard-wired and broke whenever the install layout differed)."""
    exe = build.get("exe_path") or f"{build['install_path'].rstrip('/')}/bin/{conventional}"
    return _home_path(exe)


#: how MACE runs in LAMMPS (the lammps pack's LAMMPS_PAIR_STYLE) -> the pair style and the
#: packages a build needs for it. mliap: `pair_style mliap unified` runs the model in LAMMPS's
#: embedded Python, on the GPU only under KOKKOS.
PAIR_STYLES = {"metatomic": ("metatomic", ()), "mliap": ("mliap", ("KOKKOS", "ML-IAP", "PYTHON"))}


def lammps_pair_style(facility: str) -> str:
    """The facility's LAMMPS_PAIR_STYLE; "metatomic" when the pack does not say (the first packs)."""
    try:
        style = packs.pack_values(facility, "lammps").get("LAMMPS_PAIR_STYLE")
    except (ValueError, AttributeError):
        style = None
    return style if isinstance(style, str) and style in PAIR_STYLES else "metatomic"


def pair_style_check(h: dict, pair_style: str) -> tuple[bool, list[str]]:
    """Whether parsed `lmp -h` output (parse_lammps_help) has what `pair_style` needs.
    metatomic: a help text without a pair-style list passes (the first check's rule);
    mliap: the list must name mliap and the packages must include KOKKOS, ML-IAP, PYTHON."""
    style, pkgs = PAIR_STYLES[pair_style]
    styles = h["pair_styles"]
    have = (styles is None and not pkgs) or (styles is not None and style in styles)
    lacking = [p for p in pkgs if p not in h["packages"]]
    warnings = []
    if not have:
        warnings.append(f"pair_style {style} is not in this binary: no MACE MLMD with it "
                        f"(this facility runs MACE with pair_style {style})")
    if lacking:
        warnings.append(f"pair_style {style} needs the packages {', '.join(pkgs)}; this binary lacks "
                        f"{', '.join(lacking)}")
    return have and not lacking, warnings


def lammps_check_build(facility: str, build_id: str | None = None) -> dict:
    config.require_facility_configuration(facility)
    build = packs.resolve_build(facility, "lammps", build_id)
    env = _home_path(build["env_script"])
    binary = _binary_path(build, "lmp_mpi")
    lines = _run(facility, _probe_body(env, binary, '"$b" -h 2>/dev/null | head -400'))
    return lammps_verdict(build, lines, lammps_pair_style(facility))


def lammps_verdict(build: dict, lines: list[str], pair_style: str = "metatomic") -> dict:
    h = parse_lammps_help(lines)
    want = list((build.get("variant") or {}).get("libs") or [])
    missing_pkgs = [p for p in want if p not in h["packages"]]
    missing = [l.split("=", 1)[1].split()[0] for l in lines if l.startswith("MISSING=")]
    binary = _get(lines, "BIN") or None
    metatomic = h["pair_styles"] is None or "metatomic" in h["pair_styles"]
    style_ok, warnings = pair_style_check(h, pair_style)
    if build.get("version") and h["version"] and h["version"] != build["version"]:
        warnings.insert(0, f"lmp -h says {h['version']}, the record says {build['version']}")
    ok = (bool(binary) and _get(lines, "ENV") == "ok" and not missing and not missing_pkgs
          and h["version"] == build.get("version") and style_ok)
    return {"ok": ok, "build_id": build["build_id"], "env_script_ok": _get(lines, "ENV") == "ok",
            "binary": binary, "version": h["version"], "packages": h["packages"],
            "recorded_packages": want, "missing_packages": missing_pkgs, "missing_libs": missing,
            "pair_style": pair_style, "pair_style_ok": style_ok,
            "pair_metatomic": metatomic, "warnings": warnings}


def raspa_check_build(facility: str, build_id: str | None = None) -> dict:
    config.require_facility_configuration(facility)
    build = packs.resolve_build(facility, "raspa", build_id)
    env = _home_path(build["env_script"])
    binary = _binary_path(build, "raspa3")
    # RASPA3 has no --version; the RPM's share folder names its force fields, and RASPA_DIR
    # must point at it (the env script sets it)
    info = ('echo "RASPA_DIR=${RASPA_DIR:-}"; [ -d "${RASPA_DIR:-/nonexistent}" ] && echo SHARE=ok '
            '|| echo SHARE=missing; rpm -qp --qf "RPMVER=%{VERSION}\\n" '
            f'{_home_path(build["install_path"].rsplit("/root/", 1)[0] + "/src")}/*.rpm 2>/dev/null | head -1')
    lines = _run(facility, _probe_body(env, binary, info))
    return raspa_verdict(build, lines)


def raspa_verdict(build: dict, lines: list[str]) -> dict:
    missing = [l.split("=", 1)[1].split()[0] for l in lines if l.startswith("MISSING=")]
    binary = _get(lines, "BIN") or None
    version = _get(lines, "RPMVER") or None
    warnings = []
    if version is None:
        warnings.append("no RPM beside the install (src/*.rpm) to read a version from: record "
                        "how this build's version can be read, then extend this check")
    elif version != build.get("version"):
        warnings.append(f"the RPM says {version}, the record says {build.get('version')}")
    ok = (bool(binary) and _get(lines, "ENV") == "ok" and not missing
          and _get(lines, "SHARE") == "ok" and version == build.get("version"))
    return {"ok": ok, "build_id": build["build_id"], "env_script_ok": _get(lines, "ENV") == "ok",
            "binary": binary, "version": version, "raspa_dir": _get(lines, "RASPA_DIR") or None,
            "raspa_dir_ok": _get(lines, "SHARE") == "ok", "missing_libs": missing,
            "warnings": warnings}


# ---- smoke tests (T4: the prose tests as tools) -------------------------------
_LJ_INPUT = ("units lj", "atom_style atomic", "lattice fcc 0.8442", "region box block 0 4 0 4 0 4",
             "create_box 1 box", "create_atoms 1 box", "mass 1 1.0", "pair_style lj/cut 2.5",
             "pair_coeff 1 1 1.0 1.0 2.5", "velocity all create 1.44 87287", "fix 1 all nve", "run 100")

#: per code: the binary when the record has no exe_path (None: the env's python),
#: the test level a pass earns, the case, what it shows, and the shell that runs
#: it with $b the binary; it prints SMOKE=pass only if the program really did it.
SMOKES = {
    "cp2k": ("cp2k.psmp", "version", "version", "the binary starts and reports its version",
             '"$b" --version 2>&1 | grep -q "CP2K version" && echo SMOKE=pass'),
    # `lmp -h` first (its pair styles and packages, up to HELP_END), then the LJ melt, unless the
    # binary's KOKKOS has no host backend (CUDA only): then LJ=skipped, and the level is "version"
    "lammps": ("lmp_mpi", "smoke", "lj-melt", "256-atom Lennard-Jones melt, 100 steps, one process",
               'h=$("$b" -h 2>/dev/null | head -400); printf "%s\\n" "$h"; echo HELP_END; '
               'k=$(printf "%s\\n" "$h" | grep "^KOKKOS package API:"); '
               'if [ -n "$k" ] && ! printf "%s\\n" "$k" | grep -qE "Serial|OpenMP|Threads"; then echo LJ=skipped; '
               'else d=$(mktemp -d) && cd "$d" && { printf "%s\\n" ' + " ".join(shlex.quote(x) for x in _LJ_INPUT)
               + ' > in.smoke; timeout 60 "$b" -in in.smoke -log log.lammps -screen none && '
                 'grep -q "^Loop time" log.lammps && echo SMOKE=pass; cd /; rm -rf "$d"; }; fi'),
    "mace": (None, "import", "import", "torch and mace import in the build's environment",
             '"$b" -c "import torch, mace" && echo SMOKE=pass'),
    "raspa": ("raspa3", "none", "binary", "the binary is there and executable (nothing is run)",
              "echo SMOKE=pass"),
}


def smoke(facility: str, code: str, build_id: str | None = None) -> dict:
    """Run one tiny smoke (SMOKES[code]) against a recorded build, in one
    command on the login node. `level` is what a pass actually showed. This
    function never installs, never builds, never submits and never runs a
    regtest or benchmark; LAMMPS writes only in a scratch folder it removes."""
    if code not in SMOKES:
        raise ValueError(f"no smoke for code {code!r}: pick one of {sorted(SMOKES)}")
    config.require_facility_configuration(facility)
    build = packs.resolve_build(facility, code, build_id)
    conventional, level, label, what, run = SMOKES[code]
    binary = ('"$(command -v python)"' if conventional is None and not build.get("exe_path")
              else _binary_path(build, conventional))
    body = (f'source {_home_path(build["env_script"])} >/dev/null 2>&1; b={binary}; '
            f'if [ -x "$b" ]; then echo "BIN=$b"; {run}; else echo BIN=; fi')
    lines = _run(facility, body, timeout=120)
    passed = "SMOKE=pass" in lines
    found = _get(lines, "BIN") or None
    warnings = [] if passed else ([f"no executable binary for {build['build_id']}"] if not found else
                                  [f"{label} failed: " + " | ".join(lines[-3:])])
    extra = {}
    if code == "lammps" and found:
        # the verdict also needs the facility's pair style (LAMMPS_PAIR_STYLE) in `lmp -h`
        style = lammps_pair_style(facility)
        help_lines = lines[:lines.index("HELP_END")] if "HELP_END" in lines else []
        style_ok, style_warn = pair_style_check(parse_lammps_help(help_lines), style)
        extra = {"pair_style": style, "pair_style_ok": style_ok}
        if "LJ=skipped" in lines:
            # a KOKKOS build with only the CUDA backend: no host run is possible without a GPU
            passed, level, label = style_ok, "version", "help"
            what = (f"`lmp -h` lists pair_style {PAIR_STYLES[style][0]} and its packages; the LJ melt "
                    "was not run (KOKKOS has no host backend here, and the login node has no GPU)")
            warnings = ["the LJ melt was skipped: this binary's KOKKOS has only the CUDA backend; run a "
                        "short GPU job to test it further"] + style_warn
        else:
            passed = passed and style_ok
            warnings = warnings + style_warn
    return {"level": level, "passed": passed, "ok": passed, "detail": what, "case": label,
            "build_id": build["build_id"], "code": code, "binary": found, **extra, "warnings": warnings}
