"""RASPA3 Monte Carlo runs -> benchmarks records (run_type mc_step).

A RASPA3 run's cost per MC step is nearly flat for one box and move set, while
its cost per cycle is not (a cycle is max(20, N) steps: a filled box costs ~50x
an empty one per cycle). So a record keeps seconds per MC step: the production
time over the production MC steps, both printed at the end of a finished run's
output_*.txt, with the mean molecules in production and the cycles done.

bench_records reads only those few lines: one grep over all the outputs on the
login node (or the local files), no parsing of the rest (hyogo's
raspa_parse_output reads the science). Every record is validated before any is
written, and they go in as one batch, as lammps_bench_records does.
"""
import datetime
import re
from pathlib import Path

from hpc_agent_core import config
from hpc_agent_core.middleware import run_command
from hpc_codes import packs, records
from hpc_codes.lammps import _home_path, _id_part

#: the lines a record needs (RASPA3 3.0.30 spellings, "Initalization" included)
PATTERN = (r"^RASPA |Simulation finished|^(Initialization: |Equilibration: )?Current cycle: 0 out of |"
           r"^Final state after |count MC-steps|simulation time:|Abs\. loading average.*molecules/cell")
#: the last per-report molecule count: an NPT or NVT box with no framework prints no loading
MOLECULES = r"^ +molecules: "
#: a TMMC run prints no final averages: its last report's running average of the absolute adsorption
ADSORPTION = r"^ +absolute adsorption: .* molecules \("
#: a TMMC run's tmmc/tmmc_statistics.txt step count, written at bias updates and at the normal end
TMMC_STEPS = r"^# performed: "
MARK = "==> HPC_CODES_FILE "
#: a method interface that names a record's mode another way -> the name the records use. Explicit pairs
#: only, never a looser match: hyogo raspa_make_input takes mode "nvt_mc" and "nvt" as one mode (fixed N),
#: the records say "RASPA3 nvt" (kairo F14-2, live-f14-place-1 planned "RASPA3 nvt_mc" and matched none)
INTERFACE_ALIASES = {"RASPA3 nvt_mc": "RASPA3 nvt"}


def interface_name(interface):
    """The records' name for a RASPA3 method interface (INTERFACE_ALIASES), else the interface unchanged."""
    return INTERFACE_ALIASES.get(interface, interface) if isinstance(interface, str) else interface
NUM = r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"


def timings(lines: str) -> dict:
    """The record's numbers from a run's grepped lines (or its whole output)."""
    out = {"version": None, "finished": False, "cycles": {}, "time_s": {}, "mc_steps": None,
           "molecules": None}
    m = re.search(r"^RASPA (\S+)", lines, re.M)
    out["version"] = m.group(1) if m else None
    out["finished"] = "Simulation finished" in lines
    for stage, key in (("Initialization", "init"), ("Equilibration", "equil")):
        m = re.search(rf"^{stage}: Current cycle: 0 out of (\d+)", lines, re.M)
        out["cycles"][key] = int(m.group(1)) if m else 0
    m = re.search(r"^Final state after (\d+) cycles", lines, re.M)
    out["cycles"]["prod"] = int(m.group(1)) if m else None
    m = re.search(r"Production count MC-steps:\s+(\d+)", lines)
    out["mc_steps"] = int(m.group(1)) if m else None
    for stage, key in (("Initalization", "init"), ("Initialization", "init"),
                       ("Equilibration", "equil"), ("Production", "prod"), ("Total", "total")):
        m = re.search(rf"^{stage} simulation time:\s+{NUM}", lines, re.M)
        if m:
            out["time_s"][key] = float(m.group(1))
    loads = re.findall(rf"Abs\. loading average\s+{NUM}\s+\+/-\s+\S+\s+\[molecules/cell\]", lines)
    if loads:   # the final averages: one line per component
        out["molecules"] = round(sum(float(x) for x in loads), 3)
    else:
        boxes = re.findall(rf"^ +molecules:\s+{NUM}", lines, re.M)
        ads = re.findall(rf"^ +absolute adsorption:\s+{NUM} molecules \({NUM}", lines, re.M)
        out["molecules"] = (round(float(boxes[-1]), 3) if boxes
                            else round(float(ads[-1][1]), 3) if ads else None)
    # TMMC (kairo F13, live-tmmc-1): RASPA3 3.0.30 prints no 'Simulation finished!' and no 'Final state
    # after N cycles' for MonteCarloTransitionMatrix. Finished when both end-of-run writes agree: the total
    # time and tmmc_statistics.txt's steps equal to the production MC steps (a killed run has neither)
    m = re.search(r"^# performed:\s*(\d+) steps", lines, re.M)
    out["tmmc_steps"] = int(m.group(1)) if m else None
    if not out["finished"] and out["tmmc_steps"] and out["tmmc_steps"] == out["mc_steps"] \
            and "total" in out["time_s"]:
        out["finished"] = True
        m = re.search(r"^Current cycle: 0 out of (\d+)", lines, re.M)
        out["cycles"]["prod"] = out["cycles"]["prod"] or (int(m.group(1)) if m else None)
    return out


def read_outputs(facility: str, outputs: list[str], local: bool) -> dict[str, str]:
    """{output path: its grepped lines}; one command on the login node for all of them."""
    if local:
        got = {}
        for o in outputs:
            p = Path(o).expanduser()
            if p.is_dir():   # a run folder: its output/output_*.txt (one system per run)
                hits = sorted((p / "output").glob("output_*.txt"), key=lambda q: q.stat().st_mtime)
                p = hits[-1] if hits else p
            if not p.is_file():
                raise ValueError(f"{p} is not a RASPA3 output file (or a run folder with "
                                 "output/output_*.txt) on this machine")
            text = p.read_text(errors="replace")
            keep = [ln for ln in text.splitlines() if re.search(PATTERN, ln)]
            mol = [ln for ln in text.splitlines() if re.search(MOLECULES, ln)]
            ads = [ln for ln in text.splitlines() if re.search(ADSORPTION, ln)]
            stats = p.parent.parent / "tmmc" / "tmmc_statistics.txt"
            tm = [ln for ln in stats.read_text().splitlines() if re.search(TMMC_STEPS, ln)] \
                if p.parent.name == "output" and stats.is_file() else []
            got[o] = "\n".join(keep + mol[-1:] + ads[-1:] + tm[:1])
        return got
    config.require_facility_configuration(facility)
    cmd = "; ".join(
        f"echo '{MARK}{i}'; f={_home_path(o)}; "
        f"[ -d \"$f\" ] && f=$(ls -t \"$f\"/output/output_*.txt 2>/dev/null | head -n 1); "
        f"[ -f \"$f\" ] || echo HPC_CODES_MISSING; "
        f"grep -E '{PATTERN}' \"$f\"; grep -E '{MOLECULES}' \"$f\" | tail -n 1; "
        f"grep -E '{ADSORPTION}' \"$f\" | tail -n 1; "
        f"grep -sE '{TMMC_STEPS}' \"$(dirname \"$(dirname \"$f\")\")/tmmc/tmmc_statistics.txt\" | head -n 1"
        for i, o in enumerate(outputs))
    text = run_command(facility, cmd)
    parts = re.split(rf"^{re.escape(MARK)}(\d+)$", text, flags=re.M)
    got = {outputs[int(parts[k])]: parts[k + 1] for k in range(1, len(parts) - 1, 2)}
    missing = [o for o in outputs if o not in got or "HPC_CODES_MISSING" in got[o]]
    if missing:
        raise ValueError(f"not found on {facility}: {missing}")
    return got


def bench_records(facility: str, runs: list[dict], system: dict, method: dict,
                  threads: int, concurrent_runs: int = 1, local: bool = False,
                  build_id: str | None = None, job_ids: list[str] | None = None,
                  date: str | None = None, node_type: str | None = None,
                  tag: str | None = None, dry_run: bool = False) -> dict:
    vals = packs.pack_values(facility, "raspa")
    if not isinstance(runs, list) or not runs or not all(isinstance(r, dict) and r.get("output")
                                                         for r in runs):
        raise ValueError('runs is a list of {"output": "<run folder>" or "<run>/output/output_<T>_<P>.s0.txt", '
                         '"name": "<short id part, e.g. p0.80>"} (name optional)')
    if not isinstance(system, dict) or not system.get("label") or not isinstance(system.get("atoms"), int):
        raise ValueError('system is the benchmarks system block of the box these runs share: {"label": '
                         '"UiO-66-conv-2x2x2-water", "atoms": <framework atoms>, "elements": {...}, '
                         '"periodic": "xyz", "kpoints": "none"}')
    els = system.get("elements")
    if els is not None and (not isinstance(els, dict) or sum(int(v) for v in els.values()) != system["atoms"]):
        # kairo F14-5 (live-f14-place-2): a dry run took the conventional cell's composition (440 atoms) for the
        # 114-atom primitive box; the elements must add up to the framework atoms of the same box
        raise ValueError(f"system elements {els} add up to {sum(int(v) for v in els.values()) if isinstance(els, dict) else '?'} "
                         f"atoms, not the box's {system['atoms']}: give the composition of the box these runs share")
    if not isinstance(method, dict) or not method.get("model") or not str(method.get("interface", "")
                                                                         ).startswith("RASPA3 "):
        raise ValueError('method is {"model": "<force field>", "interface": "RASPA3 gcmc" | "RASPA3 tmmc" '
                         '| "RASPA3 nvt" (also "RASPA3 nvt_mc") | "RASPA3 npt"}')
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("threads is OMP_NUM_THREADS of each raspa3 run (the job's cores per run)")
    asked = method["interface"]
    if interface_name(asked) != asked:
        method = {**method, "interface": interface_name(asked)}
    if not isinstance(concurrent_runs, int) or concurrent_runs < 1:
        raise ValueError("concurrent_runs is how many raspa3 runs shared the job, side by side")
    if tag is not None and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", tag):
        raise ValueError(f"tag is a short lower-case id part, e.g. ads: {tag!r}")
    names = [str(r.get("name") or (Path(r["output"]).parent.parent.name if r["output"].endswith(".txt")
                                   else Path(r["output"].rstrip("/")).name)) for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"two runs share the name {[n for n in names if names.count(n) > 1]}: give each a name")
    build = packs.resolve_build(facility, "raspa", build_id)
    partition = vals["RASPA_PARTITION"]
    if node_type is None:
        known = [r for r in records.query(facility, "benchmarks", {"partition": partition})
                 if r.get("node_type")]
        if not known:
            raise ValueError(f"no record names the node type of {partition}: pass node_type")
        node_type = max(known, key=lambda r: str(r.get("date")))["node_type"]
    date = date or datetime.date.today().isoformat()
    lines = read_outputs(facility, [r["output"] for r in runs], local)

    bench, prov, warnings = [], [], []
    if method["interface"] != asked:
        warnings.append(f"method interface {asked!r} is recorded as {method['interface']!r} (the records' name)")
    mode = _id_part(method["interface"].split()[-1])
    for run, name in zip(runs, names):
        t = timings(lines[run["output"]])
        if not (t["finished"] and t["mc_steps"] and t["time_s"].get("prod")):
            warnings.append(f"{run['output']}: not finished (no production MC steps or time): left out; "
                            "a run cut by the time limit has no timing lines")
            continue
        if t["version"] and str(t["version"]) != str(build["version"]):
            warnings.append(f"{name}: ran RASPA {t['version']}, the build is {build['version']}")
        sps = t["time_s"]["prod"] / t["mc_steps"]
        cycles = sum(v or 0 for v in t["cycles"].values())
        rid = (f"{facility}-raspa-{date}-{_id_part(system['label'])}-mcstep-{mode}"
               + (f"-{tag}" if tag else "") + f"-1x{threads}-{_id_part(name)}")
        extra = {"mc_steps": t["mc_steps"], "cycles": cycles}
        if t["molecules"] is not None:
            extra["molecules"] = t["molecules"]
        if concurrent_runs > 1:
            extra["concurrent_runs"] = concurrent_runs
        rec = {"id": rid, "facility": facility, "partition": partition, "node_type": node_type,
               "code": "raspa", "version": str(t["version"] or build["version"]),
               "build_id": build["build_id"], "system": system, "method": dict(method),
               "run_type": "mc_step", "nodes": 1, "ranks_per_node": 1, "threads_per_rank": threads,
               "metric": {"name": "s_per_step", "value": round(sps, 9)},
               "extra": extra, "job_id": None, "date": date, "valid": True,
               "notes": (f"raspa_bench_records ({name}): production "
                         f"{t['time_s']['prod']:.1f} s / {t['mc_steps']} MC steps; cycles "
                         f"{t['cycles']['init']}+{t['cycles']['equil']}+{t['cycles']['prod']}, "
                         f"total {t['time_s'].get('total', 0):.1f} s"
                         + (f"; {concurrent_runs} runs side by side" if concurrent_runs > 1 else ""))}
        bench.append(rec)
        if job_ids:
            prov.append({"id": rid, "benchmark_id": rid, "job_ids": [str(j) for j in job_ids]})

    if not bench:
        raise ValueError("no finished run among the outputs: nothing to record")
    ids = [r["id"] for r in bench]
    errs = [e for rec in bench for e in records.errors(facility, "benchmarks", rec)]
    errs += [e for p in prov for e in records.errors(facility, "benchmarks_provenance", p)]
    if len(set(ids)) != len(ids):
        errs.append("two runs would share an id: give each run a name")
    if errs:
        raise records.RecordsError("nothing appended:\n  " + "\n  ".join(errs)
                                   + ("\n(an id that exists: pass a tag, or supersede the old record)"
                                      if any("already exists" in e for e in errs) else ""))
    if not dry_run:
        records.append(facility, "benchmarks", bench)
        if prov:
            records.append(facility, "benchmarks_provenance", prov)
    return {"appended": [] if dry_run else ids, "dry_run": dry_run, "records": bench,
            "provenance": [p["id"] for p in prov], "warnings": warnings,
            "check_errors": [] if dry_run else records.check(facility)["errors"]}
