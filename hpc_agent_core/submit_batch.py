"""submit_packs (TG-AL27a): the jobs of packed batches, submitted in one tool call.

A batch folder holds packs.json ({"packs": [{script, frames, spec}, ...]}). The checks are the
caller's (hpc_server._check_submit, the ones submit_job runs) plus the summed budget. The record
<batch_dir>/submitted-<facility>.json has one entry per script, written before the job is submitted
(job_id null) and completed after, so a job whose submit failed half-way is never sent twice.
"""
import contextlib
import fcntl
import json
import os
from pathlib import Path

from hpc_agent_core import submit_guard
from hpc_agent_core.models import JobSpec

MAX_SHOWN = 5     # refusals named in one message


def _load(path: Path, key: str, empty):
    if not path.is_file():
        return empty
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get(key), type(empty)):
        raise ValueError(f"{path} has no {key!r} {type(empty).__name__}")
    return data[key]


def _save(path: Path, jobs: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"jobs": jobs}, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def _locked(folders: list[Path]):
    """One submit_packs at a time per batch folder: two would both find the same jobs not yet sent."""
    handles = []
    try:
        for d in sorted(folders):
            h = open(d / ".submit.lock", "w")
            handles.append(h)
            try:
                fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"another submit_packs is submitting from {d}; wait for it to end")
        yield
    finally:
        for h in handles:
            h.close()


def _core_hours(facility: str, spec: JobSpec) -> float | None:
    try:
        wc = submit_guard.worst_case(facility, spec)
    except ValueError:
        return None
    return wc["core_hours"] if wc else None


def submit_packs(facility: str, batch_dirs: list[str], backend, check, dry_run: bool) -> dict:
    folders = [Path(d).expanduser().resolve() for d in batch_dirs]
    if not folders or len(set(folders)) != len(folders):
        raise ValueError("batch_dirs: one or more batch folders, each once")
    for d in folders:
        if not (d / "packs.json").is_file():
            raise ValueError(f"{d / 'packs.json'} is missing: batch_dirs are folders cp2k_pack_jobs wrote")
    if dry_run:
        return _run(facility, folders, backend, check, True)
    with _locked(folders):
        return _run(facility, folders, backend, check, False)


def _run(facility, folders, backend, check, dry_run) -> dict:
    records, pending, refusals, charged, unknown, seen = {}, [], [], [], [], {}
    already = 0
    for d in folders:
        path = d / f"submitted-{facility}.json"
        jobs = _load(path, "jobs", {})
        records[d] = (path, jobs)
        for script, e in jobs.items():
            charged.append((e.get("account"), e.get("core_hours")))
            seen[(e.get("directory"), e.get("executable"))] = f"{d.name}/{script}"
    for d in folders:
        jobs = records[d][1]
        for pack in _load(d / "packs.json", "packs", []):
            label = f"{d.name}/{pack.get('script')}"
            old = jobs.get(pack.get("script"))
            if old is not None:
                if old.get("frames") != pack.get("frames"):
                    refusals.append(f"{label}: packs.json changed since job {old.get('job_id')} was submitted "
                                    "under this script name (other frames)")
                elif old.get("job_id") is None:
                    unknown.append(label)
                else:
                    already += 1
                continue
            if not isinstance(pack.get("spec"), dict):
                refusals.append(f"{label}: packs.json has no spec for this job (written by an older "
                                "cp2k_pack_jobs). Submit it with submit_job, or pack again.")
                continue
            try:
                spec = JobSpec.model_validate(pack["spec"])
                check(facility, spec, backend)
            except ValueError as e:
                refusals.append(f"{label}: {e}")
                continue
            key = (spec.directory, spec.executable)
            if key in seen:
                refusals.append(f"{label}: the same directory and command as {seen[key]}")
                continue
            seen[key] = label
            pending.append((d, pack, spec, _core_hours(facility, spec), key))
    charged += [(spec.attributes.account, ch) for _, _, spec, ch, _ in pending]
    if submit_guard.enabled() and pending and not refusals:
        try:
            if any(ch is None for _, ch in charged):
                raise ValueError("a job's worst case cannot be read, so the batch's budget cannot be checked")
            submit_guard.check_batch_budget(facility, charged)
        except ValueError as e:
            refusals.append(str(e))
    total = round(sum(ch or 0 for _, ch in charged), 2)
    out = {"already_submitted": already, "unknown": unknown, "worst_case_core_hours": total,
           "records": [str(records[d][0]) for d in folders]}
    if dry_run:
        return {"dry_run": True, "submitted": False, "guard": "on" if submit_guard.enabled() else "off",
                "verdict": "refuse" if refusals else "accept", "refusals": refusals,
                "to_submit": len(pending), **out}
    if refusals:
        more = f" (and {len(refusals) - MAX_SHOWN} more)" if len(refusals) > MAX_SHOWN else ""
        raise ValueError(f"submit_packs submitted nothing: {len(refusals)} refusal(s): "
                         + " | ".join(refusals[:MAX_SHOWN]) + more)
    sent = []
    for n, (d, pack, spec, core_hours, key) in enumerate(pending):
        path, jobs = records[d]
        entry = jobs[pack["script"]] = {
            "job_id": None, "frames": pack.get("frames"), "name": spec.name, "directory": key[0],
            "executable": key[1], "account": spec.attributes.account, "core_hours": core_hours}
        _save(path, jobs)
        try:
            entry["job_id"] = backend.submit(spec)["job_id"]
        except Exception as e:  # report what went out; the entry stays, so this job is not sent again
            unknown.append(f"{d.name}/{pack['script']}")
            return {**out, "submitted": len(sent), "job_ids": sent, "not_submitted": len(pending) - n - 1,
                    "error": f"{d.name}/{pack['script']}: {type(e).__name__}: {e}"}
        _save(path, jobs)
        sent.append(entry["job_id"])
    return {**out, "submitted": len(sent), "job_ids": sent, "not_submitted": 0}
