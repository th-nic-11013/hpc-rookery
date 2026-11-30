"""LAMMPS MLMD benchmark -> benchmarks records (MLMD benchmark gap 1).

The lammps pack's bench_mlmd.sh (planned by launch_plan run_type="benchmark",
code="lammps") times each case at each layout and writes bench.tsv, one row per
run. bench_records turns that table into one `benchmarks` record per case and
layout (copies run side by side are averaged, with extra.concurrent_runs), as the
16 records of the GPU/CPU benchmark (2026-11-29/30) were made by hand. Reading
the table is one `cat` on the login node (or a local copy); every record is
validated before any is written, and they go in as one batch.
"""
import csv
import datetime
import io
import re
import shlex

from hpc_agent_core import config
from hpc_agent_core.middleware import norm_path, run_command
from hpc_codes import packs, records

COLUMNS = ("case", "layout", "copy", "copies", "ranks", "threads", "status", "loop_s", "steps",
           "s_per_step", "natoms", "gpu_mem_mib")


def _home_path(path: str) -> str:
    """A shell word for a remote path (kept as hpc_codes.cp2k.tools spells it)."""
    p = norm_path(path)
    return shlex.quote(p) if p.startswith("/") else '"$HOME"/' + shlex.quote(p)


def _id_part(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def read_table(facility: str, bench_dir: str | None, table_path: str | None) -> tuple[list[dict], str]:
    if (bench_dir is None) == (table_path is None):
        raise ValueError("give bench_dir (the benchmark folder on the cluster) or table_path (a local "
                         "copy of its bench.tsv)")
    if table_path is not None:
        from pathlib import Path
        p = Path(table_path).expanduser()
        if not p.is_file():
            raise ValueError(f"{p} is not a file on this machine")
        text, where = p.read_text(), str(p)
    else:
        config.require_facility_configuration(facility)
        where = f"{bench_dir.rstrip('/')}/bench.tsv"
        text = run_command(facility, f"cat {_home_path(where)} 2>/dev/null || echo HPC_CODES_NO_TABLE")
        if "HPC_CODES_NO_TABLE" in text:
            raise ValueError(f"{where} does not exist: has the benchmark job run (bench_mlmd.sh writes "
                             "it), and is bench_dir the folder it ran in?")
    rows = list(csv.DictReader(io.StringIO(text.strip() + "\n"), delimiter="\t"))
    missing = [c for c in COLUMNS if rows and c not in rows[0]]
    if not rows or missing:
        raise ValueError(f"{where} is not bench_mlmd.sh's table" +
                         (f" (missing {missing})" if missing else " (no rows)"))
    return rows, where


def _num(v, kind=float):
    try:
        return kind(v) if v not in (None, "", "-") else None
    except ValueError:
        return None


def _sps(r: dict) -> float | None:
    """s/step of one run from its loop time and steps (the table's s_per_step is rounded)."""
    loop, steps = _num(r["loop_s"]), _num(r["steps"])
    return loop / steps if loop and steps else None


def bench_records(facility: str, cases: dict, method: dict, bench_dir: str | None = None,
                  table_path: str | None = None, device: str = "cpu", build_id: str | None = None,
                  job_ids: list[str] | None = None, date: str | None = None,
                  node_type: str | None = None, tag: str | None = None,
                  timestep_fs: float | None = None, dry_run: bool = False) -> dict:
    vals = packs.pack_values(facility, "lammps")
    if device not in ("cpu", "gpu"):
        raise ValueError('device is "cpu" or "gpu": where the runs of this table ran')
    if not isinstance(cases, dict) or not cases or not all(isinstance(s, dict) for s in cases.values()):
        raise ValueError('cases maps each case folder name to its benchmarks system block, e.g. '
                         '{"open-nvt": {"label": "UiO-66-conv", "atoms": 456, "elements": {...}, '
                         '"periodic": "xyz", "kpoints": "none"}}')
    if not isinstance(method, dict) or not method.get("model"):
        raise ValueError('method is the MLIP method block: {"model": ..., "precision": "f32", '
                         '"interface": "LAMMPS pair_style metatomic"}')
    if tag is not None and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", tag):
        raise ValueError(f"tag is a short lower-case id part, e.g. r3mhf32-f32: {tag!r}")
    gpu = vals.get("LAMMPS_GPU") if isinstance(vals.get("LAMMPS_GPU"), dict) else None
    if device == "gpu" and not gpu:
        raise ValueError(f"{facility}'s lammps pack has no LAMMPS_GPU: no GPU runs to record")
    rows, where = read_table(facility, bench_dir, table_path)
    build = packs.resolve_build(facility, "lammps", build_id or (gpu.get("build_id") if device == "gpu"
                                                                 else None))
    partition = gpu["partition"] if device == "gpu" else vals["LAMMPS_PARTITION"]
    if node_type is None:
        known = [r for r in records.query(facility, "benchmarks", {"partition": partition})
                 if r.get("node_type")]
        if not known:
            raise ValueError(f"no record names the node type of {partition}: pass node_type, e.g. "
                             "'GPU (bwgpu4), 1 H100 + 28 cores'")
        node_type = max(known, key=lambda r: str(r.get("date")))["node_type"]
    date = date or datetime.date.today().isoformat()
    tag = tag or _id_part(method["model"])[:12] + (f"-{method['precision']}" if method.get("precision")
                                                   else "")
    unknown = sorted({r["case"] for r in rows} - set(cases))
    if unknown:
        raise ValueError(f"the table has case(s) {unknown} that cases does not describe; give each its "
                         "system block (or leave the table's other cases out of the job)")

    groups: dict[tuple, list[dict]] = {}
    warnings = []
    for r in rows:
        if r["status"] == "not_started":
            continue
        groups.setdefault((r["case"], r["layout"]), []).append(r)
    skipped = sorted({(r["case"], r["layout"]) for r in rows if r["status"] == "not_started"})
    if skipped:
        warnings.append(f"not started (the job ran out of time): {skipped}; benchmark them again")

    # two cases of one system (e.g. its NVT and NPT timing) get the case in the id
    labels = [_id_part(cases[c].get("label", c)) for c in {c for c, _ in groups}]
    bench, prov = [], []
    for (case, lay), runs in sorted(groups.items()):
        system = cases[case]
        R, T, n = int(runs[0]["ranks"]), int(runs[0]["threads"]), int(runs[0]["copies"])
        ok_runs = [r for r in runs if r["status"] == "ok" and _sps(r)]
        natoms = {_num(r["natoms"], int) for r in ok_runs}
        if ok_runs and natoms != {system.get("atoms")}:
            raise ValueError(f"case {case}: the logs have {sorted(natoms)} atoms, its system block "
                             f"{system.get('atoms')}: is the case mapped to the right system?")
        ok = len(ok_runs) == len(runs) == n
        sps = [_sps(r) for r in ok_runs]
        value = sum(sps) / len(sps) if sps else 0.0
        extra = {}
        if n > 1:
            extra["concurrent_runs"] = n
        if ok and timestep_fs:
            extra["ns_per_day"] = round(86400 / value * timestep_fs * 1e-6, 4)
        mem = [_num(r["gpu_mem_mib"], int) for r in runs if _num(r["gpu_mem_mib"], int)]
        if device == "gpu" and mem:
            extra["gpu_mem_mib"] = max(mem)
        lay_id = lay if n > 1 else f"{R}x{T}"
        rid = (f"{facility}-lammps-{date}-{_id_part(system.get('label', case))}-mdstep-{tag}-{device}-"
               + (f"1x{T}" if device == "gpu" and R == 1 and n == 1 else f"1n-{lay_id}")
               + (f"-{re.sub(r'[^a-z0-9]+', '-', case.lower()).strip('-')}"
                  if labels.count(_id_part(system.get("label", case))) > 1 else ""))
        rec = {"id": rid, "facility": facility, "partition": partition, "node_type": node_type,
               "code": "lammps", "version": str(build["version"]), "build_id": build["build_id"],
               "system": system, "method": {**method, "device": device}, "run_type": "md_step",
               "nodes": 1, "ranks_per_node": R, "threads_per_rank": T,
               **({"gpus": 1} if device == "gpu" else {}),
               "metric": {"name": "s_per_step", "value": round(value, 8)},
               **({"extra": extra} if extra else {}),
               "job_id": None, "date": date, "valid": ok,
               "notes": (f"lammps_bench_records from {where} (case {case}, layout {lay}): last Loop time "
                         "/ its steps, warm-up excluded"
                         + (f"; {n} copies side by side, mean per copy: "
                            + ", ".join(f"{_sps(r) or 0:.4f}" for r in runs) if n > 1 else ""))}
        if not ok:
            bad = [r for r in runs if r not in ok_runs]
            rec["reason"] = ("run(s) " + ", ".join(f"{r['copy']}: {r['status']}" for r in bad)
                             if bad else f"{len(runs)} of {n} copies in the table")
        bench.append(rec)
        if job_ids:
            prov.append({"id": rid, "benchmark_id": rid, "job_ids": [str(j) for j in job_ids]})

    if not bench:
        raise ValueError(f"{where} has no run that started: nothing to record")
    ids = [r["id"] for r in bench]
    errs = [f"two case/layout groups would share the id {i}" for i in sorted({i for i in ids
                                                                               if ids.count(i) > 1})]
    errs += [e for rec in bench for e in records.errors(facility, "benchmarks", rec)]
    errs += [e for p in prov for e in records.errors(facility, "benchmarks_provenance", p)]
    if errs:
        raise records.RecordsError("nothing appended:\n  " + "\n  ".join(errs)
                                   + ("\n(an id that exists: pass a tag, or supersede the old record)"
                                      if any("already exists" in e for e in errs) else ""))
    if not dry_run:
        records.append(facility, "benchmarks", bench)
        if prov:
            records.append(facility, "benchmarks_provenance", prov)
    return {"appended": [] if dry_run else ids, "dry_run": dry_run,
            "valid": [r["id"] for r in bench if r["valid"]],
            "invalid": {r["id"]: r["reason"] for r in bench if not r["valid"]},
            "provenance": [p["id"] for p in prov], "records": bench, "warnings": warnings,
            "check_errors": [] if dry_run else records.check(facility)["errors"]}
