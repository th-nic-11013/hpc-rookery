"""One finished MLIP job -> one `benchmarks` record (gap VL-1).

kairo's verlet nano round had no record tool for MACE or LAMMPS job timings:
lammps_bench_records reads only the benchmark job's bench.tsv, and
cp2k_record_from_run only CP2K outputs. The timings are already in the parsers'
results (hyogo, local): mace_parse_log's epoch_wall_s (training), predict.py's
<model>.predictions.json wall_s (eval.sh scoring), lammps_parse_log's s_per_step
(MLMD). record_from_run turns one of them into a record of the run, with a
benchmarks_provenance record for the job ID, as cp2k_record_from_run does.
Local only: no cluster command.
"""
import datetime
import json
import re
from pathlib import Path

from hpc_codes import packs, records
from hpc_codes.cp2k.tools import _free_id, _id_part

_SYSTEM_FORM = ('system={"label": "UiO-66-prim", "elements": {"Zr": 6, "O": 32, "C": 48, "H": 28}, '
                '"periodic": "xyz", "kpoints": "none"} (atoms come from the run when it says)')
_METHOD_FORM = ('method={"model": "uio66-r4-m0 (Default head)", "precision": "f32", '
                '"interface": "LAMMPS pair_style metatomic"} (device is set from `device`)')


def _kind(parsed: dict) -> str:
    """Which parser made `parsed`: train (mace_parse_log), eval (predict.py) or md (lammps_parse_log)."""
    if "epoch_wall_s" in parsed and "epochs" in parsed:
        return "train"
    if "frames" in parsed and "wall_s" in parsed and isinstance(parsed.get("model"), dict):
        return "eval"
    if "s_per_step" in parsed and "runs" in parsed:
        return "md"
    raise ValueError("parsed is not a result this tool reads: hyogo's mace_parse_log (a training log), "
                     "predict.py's <model>.predictions.json (eval.sh; give its local path), or hyogo's "
                     "lammps_parse_log (an MLMD log). fs_download the file and parse it first")


def _load(parsed) -> dict:
    if isinstance(parsed, str):
        p = Path(parsed).expanduser()
        if not p.is_file():
            raise ValueError(f"{p} is not a file on this machine (fs_download it first)")
        try:
            return json.loads(p.read_text())
        except ValueError as e:
            raise ValueError(f"{p} is not json ({e}): give predict.py's predictions file") from None
    if not isinstance(parsed, dict):
        raise ValueError("parsed is a parse result (a mapping) or a predictions.json path")
    return parsed


def record_from_run(facility: str, parsed, device: str, system: dict | None = None,
                    method: dict | None = None, like: str | None = None, threads: int | None = None,
                    gpus: int | None = None, ranks: int | None = None, partition: str | None = None,
                    node_type: str | None = None, build_id: str | None = None,
                    job_id: str | None = None, date: str | None = None, tag: str | None = None,
                    notes: str | None = None, dry_run: bool = False,
                    train_atoms: int | None = None) -> dict:
    parsed = _load(parsed)
    kind = _kind(parsed)
    if train_atoms is not None and (kind != "train" or isinstance(train_atoms, bool)
                                    or not isinstance(train_atoms, int) or train_atoms < 1):
        raise ValueError("train_atoms is a training run's atoms per epoch (every head's training frames, "
                         "replay included), a whole number > 0; scoring and MD runs take none")
    code = "lammps" if kind == "md" else "mace"
    if device not in ("cpu", "gpu"):
        raise ValueError('device is "cpu" or "gpu": where the run computed')
    if device == "gpu" and not gpus:
        raise ValueError("device gpu: pass gpus, the GPUs the job used")
    if device == "cpu" and gpus:
        raise ValueError('device="cpu" takes no gpus')
    if tag is not None and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", tag):
        raise ValueError(f"tag is a short lower-case id part, e.g. r4m0-f32: {tag!r}")

    base, warnings = {}, []
    if like:
        found = records.query(facility, "benchmarks", {"id": like})
        if not found:
            raise ValueError(f"no benchmarks record {like!r} on {facility} (records_query to list them)")
        base = found[0]
        if base.get("code") != code:
            raise ValueError(f"like={like} is a {base.get('code')} record; this run is {code}")
    sys_ = {**(base.get("system") or {}), **(system or {})}
    meth = {**(base.get("method") or {}), **(method or {}), "device": device}
    if not sys_.get("label") or not meth.get("model"):
        raise ValueError(f"no system/method to record: pass like=<a {code} benchmarks id> or both blocks: "
                         f"{_SYSTEM_FORM}, {_METHOD_FORM}")
    if not isinstance(sys_.get("elements"), dict):
        raise ValueError(f"system.elements is a mapping symbol -> count. The block: {_SYSTEM_FORM}")
    sys_.setdefault("kpoints", "none")

    # the run's own facts: atoms, layout, timing
    reason, extra, said = None, {}, []
    if kind == "train":
        run_type, name, value = "train", "s_per_epoch", parsed.get("epoch_wall_s")
        epochs = sorted({r["epoch"] for r in parsed.get("epochs") or []})
        if epochs:
            extra["epochs"] = len(epochs)
        frames = (parsed.get("configurations") or {}).get("train")
        if frames:
            extra["train_frames"] = int(frames)
        if train_atoms:
            extra["train_atoms"] = int(train_atoms)
        else:
            warnings.append("no train_atoms: launch_plan cannot scale this timing to another training set "
                            "(pass the atoms per epoch, every head's training frames, replay included)")
        if value is None:
            reason = "fewer than two epochs logged: no time per epoch"
        if not parsed.get("finished"):
            warnings.append("the training did not finish (killed or time limit): the time per epoch "
                            "is still a valid timing")
        said.append(f"{len(epochs)} epochs" + (f", {frames} training frames" if frames else "")
                    + f", heads {parsed.get('heads')}" + (", finished" if parsed.get("finished") else
                                                          ", NOT finished"))
        natoms = None
        R = ranks or (gpus if device == "gpu" else 1)
        T = threads
    elif kind == "eval":
        run_type, name = "single_point", "wall_s"
        fr = parsed["frames"]
        sizes = {f.get("natoms") for f in fr}
        if len(sizes) != 1 or None in sizes:
            raise ValueError("the predictions are of frames with different atom counts: a record times "
                             "one system; score each system in its own file")
        natoms = sizes.pop()
        value = parsed["wall_s"] / len(fr) if fr else None
        if value is None:
            reason = "no frames scored"
        m = parsed["model"]
        said.append(f"{len(fr)} frames scored in {parsed['wall_s']} s (model load included, so an upper "
                    f"bound per call), model {m.get('name')} sha256 {str(m.get('sha256'))[:12]}, "
                    f"head {m.get('head')}, {m.get('dtype')}")
        if m.get("device") and m["device"].replace("cuda", "gpu") != device:
            raise ValueError(f"the predictions say device {m['device']}, not {device}")
        R, T = ranks or 1, threads
    else:
        run_type, name, value = "md_step", "s_per_step", parsed.get("s_per_step")
        natoms = parsed.get("natoms")
        R, T = ranks or parsed.get("ranks"), threads or parsed.get("threads")
        if parsed.get("error"):
            reason = f"LAMMPS error: {parsed['error']}"
        elif value is None:
            reason = "no 'Loop time' line: no run of the log finished"
        if parsed.get("ns_per_day"):
            extra["ns_per_day"] = round(float(parsed["ns_per_day"]), 3)
        if not parsed.get("finished"):
            warnings.append("no 'Total wall time': the job did not finish; the last finished run's "
                            "time per step is recorded")
        said.append(f"LAMMPS {parsed.get('version')}, last timed run of {len(parsed.get('runs') or [])}")
    if not T:
        raise ValueError("pass threads (per process): the run's log does not say")
    if not R:
        raise ValueError("pass ranks (processes): the run's log does not say")
    if natoms is not None:
        if sys_.get("atoms") not in (None, natoms):
            raise ValueError(f"system {sys_['label']} has {sys_['atoms']} atoms but the run has {natoms}: "
                             "wrong like= or a different structure")
        sys_["atoms"] = natoms
    elif not sys_.get("atoms"):
        raise ValueError("pass system.atoms: a training log does not say (for training, the largest "
                         "frame's atoms)")

    # build, partition and node type: argument, else like's, else the pack's
    vals = packs.pack_values(facility, code)
    prefix = code.upper()
    if build_id or not base:
        build = packs.resolve_build(facility, code, build_id)
        build_fields, version = {"build_id": build["build_id"]}, str(build["version"])
    else:
        build_fields = {k: base[k] for k in ("build_id", "build_external", "build_desc") if k in base}
        version = str(base["version"])
    if partition is None:
        if base.get("partition") is not None:
            partition = base["partition"]
        elif code == "lammps" and device == "gpu":
            partition = (vals.get("LAMMPS_GPU") or {}).get("partition")
        elif device == "cpu" and isinstance(vals.get(f"{prefix}_CPU"), dict):
            partition = vals[f"{prefix}_CPU"].get("partition")
        if partition is None:
            partition = vals.get(f"{prefix}_PARTITION")
    if partition is None:
        raise ValueError(f"no partition in {facility}'s {code} pack: pass partition")
    if node_type is None:
        node_type = base.get("node_type")
    if node_type is None:
        known = [r for r in records.query(facility, "benchmarks", {"partition": partition}) if r.get("node_type")]
        if not known:
            raise ValueError(f"no record names the node type of partition {partition!r} on {facility}: "
                             "pass node_type, e.g. '2x P100 16 GB, 80 threads'")
        node_type = max(known, key=lambda r: str(r.get("date")))["node_type"]

    date_source = "argument" if date else "today"
    date = date or datetime.date.today().isoformat()
    tag_given = tag is not None
    tag = tag or _id_part(meth["model"].split(" ")[0]) or None
    rt = {"train": "train", "single_point": "ef", "md_step": "mdstep"}[run_type]
    rid = (f"{facility}-{code}-{date}-{_id_part(sys_['label'])}-{rt}" + (f"-{tag}" if tag else "")
           + f"-{device}-1n-{R}x{T}" + (f"g{gpus}" if gpus else ""))
    rid, moved = _free_id(facility, rid, job_id, tag_given)
    if moved:
        warnings.append(moved + ": give the dry run and the real call the same arguments")
    rec = {"id": rid, "facility": facility, "partition": partition, "node_type": node_type,
           "code": code, "version": version, **build_fields, "system": sys_, "method": meth,
           "run_type": run_type, "nodes": 1, "ranks_per_node": int(R), "threads_per_rank": int(T),
           **({"gpus": int(gpus)} if gpus else {}),
           "metric": {"name": name, "value": round(float(value or 0.0), 4)},
           **({"extra": extra} if extra else {}), "job_id": None, "date": date, "valid": reason is None}
    if reason:
        rec["reason"] = reason
    text = "; ".join(x for x in [*said, notes or ""] if x)
    rec["notes"] = text + (f". Job {job_id}" if job_id else "") + " (mlip_record_from_run)"
    prov = {"id": rid, "benchmark_id": rid, "job_ids": [str(job_id)]} if job_id else None

    errs = records.errors(facility, "benchmarks", rec)
    if prov:
        errs += records.errors(facility, "benchmarks_provenance", prov)
    if errs:
        raise records.RecordsError("nothing appended:\n  " + "\n  ".join(errs))
    out = {"id": rid, "kind": kind, "valid": rec["valid"], "record": rec, "provenance": prov,
           "warnings": warnings, "date_source": date_source, "appended": False}
    if dry_run:
        return out
    records.append(facility, "benchmarks", rec)
    if prov:
        records.append(facility, "benchmarks_provenance", prov)
    out["appended"] = True
    return out
