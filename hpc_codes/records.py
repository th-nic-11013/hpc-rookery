"""File-backed records adapter: the one place that knows where records live.

Implements the `adapter:` contract of schemas/records.yaml (next to this
file, in schemas/): reads return both scopes, queries match exactly, writes only append,
records refer to each other by id. A later backend (the lab notebook)
replaces this module and keeps the tool signatures in server.py.

Two scopes per facility:
- facility: facilities/<dir>/records/<type>.yaml, shipped in the package
  (shared, versioned, read-only here);
- user: ~/.hpc-agent/records/<slug>/<type>.yaml, or $HPC_RECORDS_USER_DIR
  when set (tests). Every write lands here, also for facility-scope types:
  the installed package is a copy, not the repository.

Files are read at call time, never at import, so the server always starts.
"""
import os
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import yaml

import hpc_mcp  # noqa: F401 -- registers every facility, so slugs resolve without the server
from hpc_agent_core import config

SCHEMA_PATH = Path(__file__).parent / "schemas" / "records.yaml"


class RecordsError(ValueError):
    """A request or a record file the adapter refuses; the message says why."""


@lru_cache(maxsize=1)
def schema() -> dict:
    return yaml.safe_load(SCHEMA_PATH.read_text())


def types() -> dict:
    return schema()["record_types"]


def _type(rtype: str) -> dict:
    if rtype not in types():
        raise RecordsError(f"Unknown record type {rtype!r}. "
                           f"Valid types: {', '.join(types())}")
    return types()[rtype]


def facility_dir(facility: str) -> Path:
    """Shared records of a facility (raises ValueError for an unknown slug)."""
    return config.get_facility(facility).data_dir.parent / "records"


def user_dir(facility: str) -> Path:
    """This user's records of a facility. HPC_RECORDS_USER_DIR names the
    directory itself (one facility, as the tests use it); HPC_RECORDS_ROOT
    moves every facility's user records to <root>/<slug>/, e.g. into a
    lab-notebook repository that versions them."""
    config.get_facility(facility)
    override = os.environ.get("HPC_RECORDS_USER_DIR")
    if override:
        return Path(override)
    root = os.environ.get("HPC_RECORDS_ROOT")
    return Path(root) / facility if root else Path.home() / ".hpc-agent" / "records" / facility


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    doc = yaml.safe_load(path.read_text()) or {}
    if doc.get("schema_version") != schema()["schema_version"]:
        raise RecordsError(f"{path}: schema_version {doc.get('schema_version')!r}, "
                           f"expected {schema()['schema_version']}")
    return doc.get("records") or []


def _sources(facility: str, rtype: str) -> list[tuple[str, Path]]:
    out = []
    if _type(rtype)["scope"] == "facility":
        out.append(("facility", facility_dir(facility) / f"{rtype}.yaml"))
    out.append(("user", user_dir(facility) / f"{rtype}.yaml"))
    return out


def _read(facility: str, rtype: str) -> list[dict]:
    return [dict(r, _scope=scope)
            for scope, path in _sources(facility, rtype) for r in _load(path)]


def _get(rec, dotted: str):
    for part in dotted.split("."):
        if not isinstance(rec, dict) or part not in rec:
            return None
        rec = rec[part]
    return rec


def _matches(rec: dict, filters: dict) -> bool:
    # Equal as a value (nodes=2, valid=True) or as text (version="2026.2"),
    # so a caller need not know how YAML typed the stored field.
    for key, want in filters.items():
        have = _get(rec, key)
        if have != want and str(have) != str(want):
            return False
    return True


def _type_errors(t: str, v, where: str) -> list[str]:
    if v is None:
        return []
    ok = {"str": lambda: isinstance(v, str),
          "int": lambda: isinstance(v, int) and not isinstance(v, bool),
          "float": lambda: isinstance(v, (int, float)) and not isinstance(v, bool),
          "bool": lambda: isinstance(v, bool),
          "date": lambda: isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)}
    if t in ok:
        return [] if ok[t]() else [f"{where}: {v!r} is not {t}"]
    if t == "map":
        return [] if isinstance(v, dict) else [f"{where}: not a mapping"]
    if t.startswith("enum["):
        return [] if v in t[5:-1].split("|") else [f"{where}: {v!r} not in {t}"]
    if t.startswith("list["):
        if not isinstance(v, list):
            return [f"{where}: not a list"]
        return [e for i, x in enumerate(v) for e in _type_errors(t[5:-1], x, f"{where}[{i}]")]
    if t.startswith("map["):
        kt, vt = t[4:-1].split(",")
        if not isinstance(v, dict):
            return [f"{where}: not a mapping"]
        return [e for k, x in v.items()
                for e in _type_errors(kt, k, f"{where} key") + _type_errors(vt, x, f"{where}.{k}")]
    raise RecordsError(f"schema has unknown type {t}")


def _field_errors(spec: dict, rec: dict, where: str, code=None) -> list[str]:
    """`code` is the record's top-level code, for fields with `per_code`."""
    errs = [f"{where}: unknown field {k}" for k in rec if k not in spec and k != "_scope"]
    for name, f in spec.items():
        v = rec.get(name)
        at = f"{where}.{name}"
        if "per_code" in f:
            pc = f["per_code"]
            f = {**f, **pc.get(code, pc.get("*", {}))}
            at += f" (code {code})"
        if v is None:
            if f.get("required"):
                errs.append(f"{where}: missing required {name}")
            elif f.get("required_unless") and rec.get(f["required_unless"]) is None:
                errs.append(f"{where}: missing required {name} (or set {f['required_unless']})")
        elif "fields" in f:
            errs += (_field_errors(f["fields"], v, at, code) if isinstance(v, dict)
                     else [f"{at}: not a mapping"])
        elif "entries" in f:
            if not isinstance(v, dict):
                errs.append(f"{at}: not a mapping")
                continue
            for key, x in v.items():
                errs += _type_errors("str", key, f"{at} key")
                errs += (_field_errors(f["entries"], x, f"{at}[{key}]", code) if isinstance(x, dict)
                         else [f"{at}[{key}]: not a mapping"])
        else:
            errs += _type_errors(f["type"], v, at)
    return errs


def _record_errors(facility: str, rtype: str, rec: dict, scope: str) -> list[str]:
    rid = rec.get(_type(rtype)["id_field"])
    errs = _field_errors(_type(rtype)["fields"], rec, f"{rtype}[{rid}]", rec.get("code"))
    if "facility" in rec and rec["facility"] != facility:
        errs.append(f"{rtype}[{rid}]: facility {rec['facility']!r} in {facility}'s records")
    if rtype == "benchmarks":
        if rec.get("valid") is False and not rec.get("reason"):
            errs.append(f"benchmarks[{rid}]: valid is false but there is no reason")
        if rec.get("build_external") and not rec.get("build_desc"):
            errs.append(f"benchmarks[{rid}]: build_external needs build_desc")
        if scope == "facility" and rec.get("job_id") is not None:
            errs.append(f"benchmarks[{rid}]: shared records keep job_id null")
        m = rec.get("method") if isinstance(rec.get("method"), dict) else {}
        dft = [k for k, f in _type(rtype)["fields"]["method"]["fields"].items()
               if f.get("required_unless") == "model" and m.get(k) is not None]
        if m.get("model") is not None and dft:
            errs.append(f"benchmarks[{rid}]: method has a model and DFT fields {dft}: "
                        "an MLIP run records the model, a DFT run the functional")
        gpus = rec.get("gpus")
        if gpus is not None and isinstance(gpus, int) and (gpus < 1 or m.get("device") != "gpu"):
            errs.append(f"benchmarks[{rid}]: gpus {gpus} needs method.device gpu and at least 1 GPU "
                        "(a CPU run leaves gpus out)")
        extra = rec.get("extra") if isinstance(rec.get("extra"), dict) else {}
        if extra.get("gpu_mem_mib") is not None and m.get("device") != "gpu":
            errs.append(f"benchmarks[{rid}]: extra.gpu_mem_mib on a run whose method.device is not gpu")
        if extra.get("calls_timed") is not None and (rec.get("run_type") != "single_point"
                                                     or m.get("model") is None):
            errs.append(f"benchmarks[{rid}]: extra.calls_timed is for an MLIP single_point "
                        "(wall_s per energy+forces call)")
        if isinstance(rec.get("samples"), dict) and not errs:
            errs += _samples_errors(rec, f"benchmarks[{rid}]")
    return errs


def _samples_errors(rec: dict, where: str) -> list[str]:
    """A summary record (G36): its statistics are ordered, and its metric is
    the one the schema's `samples` doc derives from them."""
    s, metric = rec["samples"], rec.get("metric") or {}
    if s["n"] < 1:
        return [f"{where}: samples.n must be at least 1"]
    if not s["min"] <= s["median"] <= s["max"] or not s["min"] <= s["mean"] <= s["max"]:
        return [f"{where}: samples need min <= median, mean <= max"]
    if s["quantity"] == metric.get("name"):
        want, how = s["mean"], "samples.mean"
    elif s["quantity"] == "s_per_scf_step" and metric.get("name") == "wall_s":
        steps = (rec.get("extra") or {}).get("scf_steps")
        if not steps:
            return [f"{where}: a s_per_scf_step summary needs extra.scf_steps (median steps per run)"]
        want, how = s["mean"] * steps, "samples.mean x extra.scf_steps"
    else:
        return [f"{where}: samples.quantity {s['quantity']} does not go with metric {metric.get('name')}"]
    if abs(metric.get("value", 0) - want) > 1e-3 * abs(want) + 1e-3:
        return [f"{where}: metric.value {metric.get('value')} is not {how} ({want:.3f})"]
    return []


def _link_errors(recs: dict, unread: set = frozenset()) -> list[str]:
    """Links between record types; a link into a type whose file did not load (`unread`) is not checked."""
    errs = []
    builds = {r.get("build_id") for r in recs["software_registry"]}
    bench = {r.get("id") for r in recs["benchmarks"]}
    for r in recs["benchmarks"]:
        if "software_registry" in unread:
            break
        if r.get("build_id") not in builds and not r.get("build_external"):
            errs.append(f"benchmarks[{r.get('id')}]: build_id {r.get('build_id')} is not in "
                        "software_registry and not build_external")
    for p in recs["benchmarks_provenance"]:
        if "benchmarks" in unread:
            break
        if p.get("benchmark_id") not in bench:
            errs.append(f"benchmarks_provenance[{p.get('id')}]: unknown benchmark")
    return errs


def query(facility: str, rtype: str, filters: dict | None = None,
          fields: list[str] | None = None) -> list[dict]:
    hits = [r for r in _read(facility, rtype) if _matches(r, filters or {})]
    if fields:
        keep = [_type(rtype)["id_field"], "_scope", *fields]
        hits = [{f: _get(r, f) for f in keep} for r in hits]
    return hits


def superseded(facility: str, rtype: str) -> set[str]:
    """Ids that a later record of this type names in `supersedes` (append-only
    corrections): readers that pick one record should skip these."""
    return {r["supersedes"] for r in _read(facility, rtype) if r.get("supersedes")}


def errors(facility: str, rtype: str, record: dict) -> list[str]:
    """Why append() would refuse this record; empty if it would accept it."""
    if not isinstance(record, dict):
        raise RecordsError("the record must be one mapping")
    rec = {k: v for k, v in record.items() if k != "_scope"}
    idf = _type(rtype)["id_field"]
    errs = _record_errors(facility, rtype, rec, "user")
    if any(r.get(idf) == rec.get(idf) for r in _read(facility, rtype)):
        errs.append(f"{rtype}: {idf} {rec.get(idf)!r} already exists (append-only: "
                    "use a new id with supersedes)")
    return errs


def append(facility: str, rtype: str, record: dict | list) -> dict:
    """Append one record, or a list of records all-or-nothing: every record
    is validated (and the batch checked for repeated ids) before any is
    written, so a refused batch writes nothing."""
    if isinstance(record, list):
        return _append_many(facility, rtype, record)
    errs = errors(facility, rtype, record)
    if errs:
        raise RecordsError("not appended:\n  " + "\n  ".join(errs))
    return _write(facility, rtype, [record])[0]


def _append_many(facility: str, rtype: str, batch: list) -> dict:
    if not batch:
        raise RecordsError("not appended: the list of records is empty")
    idf = _type(rtype)["id_field"]
    errs = []
    for i, rec in enumerate(batch):
        errs += [f"record {i} ({rec.get(idf) if isinstance(rec, dict) else '?'}): {e}"
                 for e in errors(facility, rtype, rec)]
    ids = [r.get(idf) for r in batch]
    errs += [f"{rtype}: {idf} {i!r} appears more than once in the batch"
             for i in sorted({i for i in ids if ids.count(i) > 1}, key=str)]
    if errs:
        raise RecordsError(f"none of the {len(batch)} records appended:\n  " + "\n  ".join(errs))
    out = _write(facility, rtype, batch)
    return {"ids": [o["id"] for o in out], "count": len(out), "scope": "user", "path": out[0]["path"]}


class _NoAliases(yaml.SafeDumper):
    """kairo F1-f: records sharing one sub-mapping (a batch's `system`) were dumped as &id001 / *id001. PyYAML numbers
    anchors per dump, so the next batch's &id001 repeated one already in the file, which then no longer loaded and
    every record in it went missing (check: "unknown benchmark" for each provenance row). Write each value out."""

    def ignore_aliases(self, data):
        return True


def _write(facility: str, rtype: str, batch: list) -> list[dict]:
    recs = [{k: v for k, v in r.items() if k != "_scope"} for r in batch]
    idf = _type(rtype)["id_field"]
    path = user_dir(facility) / f"{rtype}.yaml"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rtype} records for {facility}, written by hpc-codes\n"
                        f"schema_version: {schema()['schema_version']}\nrecords:\n")
    with path.open("a") as fh:
        fh.write(yaml.dump(recs, Dumper=_NoAliases, sort_keys=False, allow_unicode=True, width=100))
    return [{"id": r.get(idf), "scope": "user", "path": str(path)} for r in recs]


def check(facility: str) -> dict:
    recs, counts, errs, unread = {}, {}, [], set()
    for rtype in types():
        recs[rtype] = []
        for scope, path in _sources(facility, rtype):
            try:
                loaded = _load(path)
            except (RecordsError, yaml.YAMLError) as exc:
                # F1-f: one line naming the file; links into its records are not checked (each would read "unknown")
                errs.append(f"{path}: does not load, so none of its {rtype} records were read: "
                            + " ".join(str(exc).split()))
                unread.add(rtype)
                continue
            for r in loaded:
                errs += _record_errors(facility, rtype, r, scope)
                recs[rtype].append(r)
        ids = [r.get(_type(rtype)["id_field"]) for r in recs[rtype]]
        errs += [f"{rtype}: duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
        counts[rtype] = len(recs[rtype])
    errs += _link_errors(recs, unread)
    return {"counts": counts, "errors": errs}


# ---- build records (T4) ------------------------------------------------------
_SMOKES = {"none", "import", "version", "smoke", "h2o-32", "two-node", "regtest-smoke", "regtest"}


def _exe_path(build: dict) -> str | None:
    """The binary path a build carries (record or check result). None when
    absent: the caller must give one (the fix for hard-wired `bin/lmp_mpi`)."""
    for key in ("exe_path", "EXE_PATH", "binary", "BIN"):
        v = build.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip().split("[")[0].strip() or None
    var = build.get("variant") or {}
    v = var.get("exe_path") if isinstance(var, dict) else None
    return v.strip().split("[")[0].strip() or None if isinstance(v, str) else None


def records_from_build(facility: str, build_id: str, code: str, version: str,
                       log_tail: str | list[str] = "", check_result: dict | None = None,
                       toolchain: str = "", install_path: str = "", env_script: str = "",
                       test_level: str | None = None, dry_run: bool = False,
                       target: str = "") -> dict:
    """Build a software_registry record from a build log tail and a check
    result, then append unless dry_run. Nothing is invented: `exe_path` comes
    from the check result's `binary` field (or the build dict's own `exe_path`);
    writes the widened `test_status.level` (PROPOSAL commit). Never marks a
    build default; never writes outside this facility's user-scope file.
    """
    if not isinstance(check_result, dict) or "ok" not in check_result:
        raise ValueError("check_result must be a *_check_build result dict ('ok' and 'binary' are read)")
    # a smoke result says which level it earned; nothing said means not tested
    shown = check_result.get("level")
    if shown and test_level and test_level != shown:
        raise ValueError(f"test_level {test_level!r} is not what the check showed ({shown!r})")
    test_level = test_level or shown or "none"
    if test_level not in _SMOKES:
        raise ValueError(f"test_level {test_level!r} must be one of {sorted(_SMOKES)}")
    if target not in ("cpu", "gpu"):
        raise ValueError(f"target must say what the build runs on, 'cpu' or 'gpu': {target!r}")
    tail = log_tail.splitlines() if isinstance(log_tail, str) else list(log_tail or [])
    exe_path = _exe_path(check_result) or _exe_path(dict(
        install_path=install_path, exe_path=check_result.get("binary")))
    if not exe_path:
        raise ValueError("no exe_path: the check result's 'binary' field (or the build's "
                         "exe_path) must name the executable (the verlet lesson: a hard-wired "
                         "bin/lmp_mpi breaks whenever the installed layout differs)")
    date = datetime.now(timezone.utc).date().isoformat()
    rec = {
        "build_id": build_id, "facility": facility, "code": code, "version": version,
        "variant": {"exe": "other", "target": target, "libs": []},
        "toolchain": toolchain, "install_path": install_path, "exe_path": exe_path,
        "env_script": env_script,
        "test_status": {"level": test_level,
                        "result": "pass" if check_result.get("ok") else "fail",
                        "detail": (f"check_build {'passed' if check_result.get('ok') else 'FAILED'}; "
                                   f"build log tail: {len(tail)} line(s)")},
        "default": False, "date": date,
        "notes": "recorded by records_from_build",
        "_scope": "user",
    }
    if dry_run:
        return {"dry_run": True, "record": {k: v for k, v in rec.items() if k != "_scope"},
                "build_id": build_id, "appended": False}
    res = append(facility, "software_registry", rec)
    return {"build_id": build_id, "id": res.get("id"), "appended": True,
            "path": res.get("path"),
            "record": {k: v for k, v in rec.items() if k != "_scope"}}
