"""hpc_codes MCP tools: raspa (RASPA3 Monte Carlo: GCMC, TMMC, placement).

hpc_codes/server.py loads every module in this folder. A new raspa tool goes here.
Inputs and output parsing are hyogo's (raspa_make_input, raspa_parse_output).
"""
from hpc_codes import build_check, raspa
from hpc_codes.mcp_tools import _tool


@_tool
def raspa_check_build(facility: str, build_id: str | None = None) -> dict:
    """Check that a recorded RASPA3 build still works on the cluster: its
    env script exists, <install_path>/bin/raspa3 is there with no shared
    library missing (ldd; the MKL shim for BLAS/LAPACK), RASPA_DIR (force
    fields and molecules) exists after sourcing the env script, and the
    installed RPM's version matches the record. Read-only, no permission
    step needed. kairo's E0 calls it for a run with code raspa.

    Returns {"ok", "build_id", "env_script_ok", "binary", "version",
    "raspa_dir", "raspa_dir_ok", "missing_libs", "warnings"}.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        build_id: a software_registry build_id (code raspa); omit for the
            default build.
    """
    return build_check.raspa_check_build(facility, build_id)


@_tool
def raspa_bench_records(facility: str, runs: list[dict], system: dict, method: dict, threads: int,
                        concurrent_runs: int = 1, local: bool = False, build_id: str | None = None,
                        job_ids: list[str] | None = None, date: str | None = None,
                        node_type: str | None = None, tag: str | None = None,
                        dry_run: bool = False) -> dict:
    """Turn finished RASPA3 runs of one box and method into `benchmarks`
    records (run_type mc_step), one per run, appended to this user's records
    in one batch; launch_plan(code="raspa", run_type="mc_step") then plans
    and sizes Monte Carlo points of that box from them. metric s_per_step =
    the production time / the production MC steps (both printed at the end
    of output_*.txt), with extra.molecules (the production mean, all
    components), extra.cycles and extra.mc_steps. Reads only those lines,
    with one grep over all the outputs on the login node (no permission
    step), or the local files (local=true). A run cut by the time limit
    prints no timing and is left out with a warning. Every record is
    validated before any is written; an id that exists stops the call. Run
    with dry_run=true first and show the records.

    Returns {"appended", "dry_run", "records", "provenance", "warnings",
    "check_errors"}.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        runs: [{"output": "<run folder>", "name": "p0.80"}]: the folder raspa3
            ran in (its newest output/output_*.txt is read) or the output
            file itself; name (an id part) defaults to the run folder's.
        system: the benchmarks system block the runs share: {"label":
            "UiO-66-conv-2x2x2-water", "atoms": <framework atoms, 0 for a
            box of molecules only>, "elements": {<framework composition>},
            "periodic": "xyz", "kpoints": "none", "cell_volume_A3": ...}.
        method: {"model": "<force field>", "interface": "RASPA3 gcmc" |
            "RASPA3 tmmc" | "RASPA3 nvt" | "RASPA3 npt"}.
        threads: OMP_NUM_THREADS of each raspa3 run.
        concurrent_runs: raspa3 runs that shared the job side by side.
        local: true when the outputs are files on this machine.
        build_id: the software_registry build timed; omit for the default.
        job_ids: the scheduler job ID(s), kept in benchmarks_provenance.
        date: YYYY-MM-DD of the runs; omit for today.
        node_type: hardware label; omit to reuse the partition's records'.
        tag: extra id part, e.g. "ads" or "des".
        dry_run: build and validate the records, append nothing.
    """
    return raspa.bench_records(facility, runs, system, method, threads, concurrent_runs, local,
                               build_id, job_ids, date, node_type, tag, dry_run)
