"""hpc_codes MCP tools: records.

hpc_codes/server.py loads every module in this folder. A new records tool goes here;
a new group of tools is a new module beside this one.
"""
from hpc_codes import records, timings
from hpc_codes.mcp_tools import _tool

# records_query without `fields`: whole records up to LEAN_OVER hits, summary rows
# above it (kairo live run 1, gap 17: 42 CP2K benchmarks in full were 77 k characters).
LEAN_OVER = 5
SUMMARY = {
    "benchmarks": ("id", "_scope", "system.label", "method.functional", "method.dispersion",
                   "method.model", "run_type", "nodes", "metric.value", "valid"),
    "software_registry": ("build_id", "_scope", "code", "version", "default", "env_script"),
    "benchmarks_provenance": ("id", "_scope", "benchmark_id", "job_ids"),
    "campaign": ("id", "_scope", "campaign", "taken_at", "total", "counts"),
}


def _summary_row(r: dict, keep: tuple) -> dict:
    """One record as its key fields (dotted paths flattened, as `fields`
    returns them), unset ones left out."""
    row = {}
    for path in keep:
        v = r
        for part in path.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        if v is not None:
            row[path] = v
    return {**row, "_summary": True}


@_tool
def records_query(facility: str, record_type: str, filters: dict | None = None,
                  fields: list[str] | None = None, full: bool = False) -> list[dict]:
    """Read records of one type for a facility, from both scopes (the
    shared records shipped with the facility, and this user's own). Each
    result carries `_scope` ("facility" or "user").

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        record_type: software_registry, benchmarks, benchmarks_provenance
            or campaign.
        filters: exact matches on field values; dotted keys reach nested
            fields, e.g. {"code": "cp2k", "default": true} or
            {"system.label": "H2O-64", "nodes": 1}. A number or a version
            matches whether stored as text or as a number.
        fields: return only these fields (dotted paths allowed), plus the
            id and `_scope`. Omitted: whole records when 5 or fewer
            match; more than 5 come back as summary rows (the id,
            `_scope`, the record type's key fields, unset ones left out,
            and `_summary: true`). Pick ids from them, then narrow with
            filters (e.g. {"id": ...}) or ask for the fields you need.
        full: true for whole records however many match (large).
    """
    hits = records.query(facility, record_type, filters, fields)
    if fields or full or len(hits) <= LEAN_OVER:
        return hits
    keep = SUMMARY.get(record_type, ("id", "build_id", "_scope"))
    return [_summary_row(r, keep) for r in hits]


@_tool
def records_append(facility: str, record_type: str, record: dict | list[dict]) -> dict:
    """Validate one record, or a list of records, against the schema and
    append it to this user's records. Never edits or removes a record: a
    correction is a new record whose `supersedes` names the old id. Refuses
    an invalid record or an id that already exists, saying why. A list is
    all-or-nothing: every record is checked first (and an id repeated in
    the list is refused), and one bad record writes none of them; append a
    benchmark matrix in one call, not one call per record. Returns {"id",
    "scope", "path"}; for a list {"ids", "count", "scope", "path"}.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        record_type: software_registry, benchmarks, benchmarks_provenance
            or campaign.
        record: the record (or a list of records) as a mapping of that record_type's fields, with
            every required one (schemas/records.yaml lists them). benchmarks:
            id, facility, partition, node_type, code, version, build_id,
            system {label, atoms, elements, periodic, kpoints}, method
            {functional, basis, cutoff_ry, hybrid, scf; or model for an
            MLIP}, run_type, nodes, ranks_per_node, threads_per_rank,
            metric {name, value}. software_registry: build_id, facility,
            code, version, build, toolchain, install_path, env_script,
            tests, default, date. Run records_check after appending.
    """
    return records.append(facility, record_type, record)


@_tool
def records_check(facility: str) -> dict:
    """Validate every record of a facility in both scopes, and the links
    between them (each benchmark's build_id resolves or is marked
    build_external). Returns {"counts": {type: n}, "errors": [...]}; an
    empty errors list means everything is valid.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
    """
    return records.check(facility)


@_tool
def records_summarise_timings(facility: str, table_path: str, like: str | None = None,
                              base: dict | None = None, frame_prefix: str | None = None,
                              date: str | None = None, tag: str | None = None,
                              min_samples: int = 10, notes: str | None = None,
                              dry_run: bool = False, nelm: int | None = None) -> dict:
    """Turn a table of production timings (one row per run, e.g. per
    labelled frame) into summary `benchmarks` records and append them to
    this user's records: one record per layout group, never one per run.
    Rows with different nodes, ranks, threads, layout (VASP: kpar, ncore,
    npar), nbands or nkpts are never pooled. Each record's `samples` holds
    n and the mean, std (n - 1), min, median and max of seconds per SCF
    step (each run's SCF loop time / its SCF steps), with the SCF step
    range and the time per run; `metric` is wall_s = mean s per SCF step x
    extra.scf_steps (the median steps per run). A group with fewer than
    min_samples runs is still recorded, with a warning. Unconverged runs
    are left out: nscf >= nelm (pass the run's SCF step limit, VASP NELM;
    a run stopped there timed an unconverged SCF), or a false `converged`
    column; without either, a warning says they can't be told apart. Every record is
    validated before any is written. Local only: no cluster command.

    Returns {"appended", "groups": [{id, n, layout, s_per_scf_step, std,
    scf_steps: [min, median, max]}], "warnings", "records",
    "check_errors"}. Read the warnings to the user.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        table_path: a local tab- or comma-separated table with a header
            row. Needs columns ranks (total), nodes, nscf (SCF steps) and
            loop (SCF loop seconds, VASP LOOP+); optional frame, threads
            (default 1), nbands, nkpts and the layout keys in lower case.
        like: a benchmarks id of the same system and method to copy code,
            version, build, partition, node_type, system and method from.
        base: benchmarks fields instead of like, or keys overriding like's
            (system and method are merged key by key). Keys: code, version,
            build_id, partition, node_type, system {label, atoms, elements,
            periodic, kpoints}, method {functional, basis, cutoff_ry, hybrid,
            scf}, run_type ("single_point").
        frame_prefix: keep only rows whose frame starts with this, e.g.
            "Ti2CO2/": a record has one system, so a table of several
            systems' frames is summarised once per system.
        date: YYYY-MM-DD for the records and ids; omit for today.
        tag: id part, e.g. "prod", when the same system is summarised twice
            on one date.
        min_samples: warn about a layout group with fewer runs than this.
        notes: appended to the generated notes.
        dry_run: build and validate the records but append nothing.
        nelm: the SCF step limit the runs used (VASP NELM): rows with
            nscf >= nelm stopped unconverged and are left out.
    """
    return timings.summarise(facility, table_path, like, base, frame_prefix, date, tag,
                             min_samples, notes, dry_run, nelm)


@_tool
def records_from_build(facility: str, build_id: str, code: str, version: str,
                       log_tail: str | list[str] = "", check_result: dict | None = None,
                       toolchain: str = "", install_path: str = "", env_script: str = "",
                       test_level: str | None = None, dry_run: bool = False,
                       target: str = "") -> dict:
    """Turn a finished build's log tail and its check_result into one
    software_registry record and append it (unless dry_run). The binary path
    (exe_path) is read from check_result's `binary` field, never hard-wired:
    the verlet lesson (`bin/lmp_mpi` broke whenever the install layout differed)
    is why this field exists. The record's test_status.level is the schema's
    enum (none | import | version | smoke | h2o-32 | two-node | regtest-smoke |
    regtest). This tool never marks a build default.

    Returns {"build_id", "record", "appended" (bool), ...} (or {"dry_run": true,
    "record", "appended": false} when dry_run).

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        build_id: a stable name, e.g. "cp2k-2026.2-psmp-cpu-gcc".
        code: lower-case code name, e.g. "cp2k".
        version: release, e.g. "2026.2".
        log_tail: the last lines of the build log (or its tail as a list of strings).
        check_result: the *_check_build result dict (must include 'ok'),
            e.g. from cp2k_check_build.
        toolchain: compiler + MPI + math, e.g. 'GCC 13.2, Open MPI 4.1.6, MKL'.
        install_path: build folder on the facility, with ~ for home.
        env_script: file to source before running the binary.
        test_level: the highest test that was run (the schema's levels).
            Left out: the level of a *_smoke_build result, else "none". A smoke
            result cannot be recorded at another level.
        dry_run: build and validate the record but append nothing.
        target: "cpu" or "gpu", what the build runs on. Required.
    """
    return records.records_from_build(facility, build_id, code, version,
                                      log_tail=log_tail, check_result=check_result,
                                      toolchain=toolchain, install_path=install_path,
                                      env_script=env_script, test_level=test_level,
                                      dry_run=dry_run, target=target)


@_tool
def mlip_record_from_run(facility: str, parsed: dict | str, device: str, system: dict | None = None,
                         method: dict | None = None, like: str | None = None,
                         threads: int | None = None, gpus: int | None = None, ranks: int | None = None,
                         partition: str | None = None, node_type: str | None = None,
                         build_id: str | None = None, job_id: str | None = None,
                         date: str | None = None, tag: str | None = None,
                         notes: str | None = None, dry_run: bool = False,
                         train_atoms: int | None = None) -> dict:
    """Turn one finished MLIP job into a `benchmarks` record and append it
    to this user's records, with a benchmarks_provenance record for the job
    ID: a MACE training (run_type train, metric s_per_epoch), a MACE scoring
    job (eval.sh / predict.py: single_point, wall_s per frame, model load
    included) or an MLMD run (LAMMPS: md_step, s_per_step, extra
    ns_per_day). One record per job, for any facility (verlet, leapfrog,
    HOKUSAI). Local only: no cluster command.

    Before it: fs_download the log and parse it with hyogo's
    mace_parse_log (training log) or lammps_parse_log (log.lammps) and pass
    that whole result as `parsed`; for a scoring job pass the local path of
    its eval/<labels>/<model>.predictions.json instead.

    A run without a timing (one epoch logged, no finished LAMMPS run, a
    LAMMPS error) is recorded with valid: false and a reason. An id that
    exists gets -j<job_id> (or -2, ...); a job already in
    benchmarks_provenance is refused (recorded once).

    Returns {"id", "kind" (train | eval | md), "valid", "record",
    "provenance", "warnings", "date_source", "appended"}. Read the warnings
    to the user. The date is part of the id: give the dry run and the real
    call the same date.

    Args:
        facility: Facility slug, e.g. "verlet". See get_facilities().
        parsed: mace_parse_log's or lammps_parse_log's result, unchanged;
            or the local path of a predictions.json.
        device: "gpu" or "cpu", where the model ran.
        system: {label, elements {symbol: count}, periodic, kpoints "none";
            atoms for a training run (its largest frame); a scoring or MD
            run gives atoms itself}.
        method: {model (the model's name and head), precision "f32"|"f64",
            interface, e.g. "mace run_train", "ASE MACECalculator",
            "LAMMPS pair_style metatomic"}; device is set from `device`.
        like: a benchmarks id of the same code to copy system, method,
            build, partition and node_type from; system/method override keys.
        threads: CPU threads per process (a training log does not say).
        gpus: GPUs the job used (device gpu).
        ranks: processes; default the GPUs (training), 1 (scoring), the
            LAMMPS log's MPI tasks (MD).
        partition, node_type: default like's, else the code pack's partition
            and the newest record's node type on it.
        build_id: a software_registry build of the code; default like's,
            else the pack's default build.
        job_id: the scheduler job ID, kept in benchmarks_provenance.
        date: YYYY-MM-DD of the run; omit for today.
        tag: id part, default from the model name.
        notes: appended to the generated notes.
        dry_run: build and validate the record, append nothing.
        train_atoms: a training run's atoms per epoch: the atoms of every
            head's training frames, replay included (MACE's log counts
            frames only). launch_plan(run_type="train") scales s_per_epoch
            by it; a training record without it is not used there.
    """
    from hpc_codes import mlip_records
    return mlip_records.record_from_run(facility, parsed, device, system, method, like, threads, gpus,
                                        ranks, partition, node_type, build_id, job_id, date, tag, notes,
                                        dry_run, train_atoms)
