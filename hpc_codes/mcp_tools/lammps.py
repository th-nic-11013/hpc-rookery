"""hpc_codes MCP tools: lammps (the MLMD benchmark's records).

hpc_codes/server.py loads every module in this folder. A new lammps tool goes here;
a new group of tools is a new module beside this one.
"""
from hpc_codes import lammps
from hpc_codes.mcp_tools import _tool


@_tool
def lammps_bench_records(facility: str, cases: dict, method: dict, bench_dir: str | None = None,
                         table_path: str | None = None, device: str = "cpu",
                         build_id: str | None = None, job_ids: list[str] | None = None,
                         date: str | None = None, node_type: str | None = None,
                         tag: str | None = None, timestep_fs: float | None = None,
                         dry_run: bool = False) -> dict:
    """Turn a finished MLMD benchmark job (the lammps pack's bench_mlmd.sh,
    planned by launch_plan run_type="benchmark", code="lammps") into
    `benchmarks` records and append them to this user's records in one
    batch: one md_step record per case and layout, s_per_step = the timed
    run's Loop time / its steps (the warm-up excluded). Copies run side by
    side (layout CxRxT) are averaged per copy, with extra.concurrent_runs;
    GPU runs carry gpus 1 and extra.gpu_mem_mib (the peak nvidia-smi saw).
    A run that failed, timed out or didn't finish is recorded with valid:
    false and a reason; a slot the job had no time to start is left out
    (warned). Two cases of one system (its NVT and NPT timing) get the case
    name in the id. Every record is validated before any is written; an id
    that exists stops the whole call. Reads bench.tsv with one `cat` on the
    login node (no permission step), or a local copy.

    Returns {"appended", "dry_run", "valid", "invalid": {id: reason},
    "provenance", "records", "warnings", "check_errors"}. Read the
    warnings to the user; then launch_plan plans runs of these systems
    from the records (with device_choice when both devices are timed).

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        cases: each case folder name (cases/<case>/ in the benchmark folder)
            -> its benchmarks system block {label, atoms, elements, periodic,
            kpoints "none"; optional cell_volume_A3}, e.g. {"open-nvt":
            {"label": "UiO-66-conv", "atoms": 456, "elements": {"Zr": 24, "O":
            128, "C": 192, "H": 112}, "periodic": "xyz", "kpoints": "none"}}.
        method: the MLIP method block {model, precision, interface}; device
            is set from `device`.
        bench_dir: the benchmark folder on the cluster (it holds bench.tsv).
        table_path: instead, a local copy of bench.tsv.
        device: "cpu" (the pack's partition) or "gpu" (LAMMPS_GPU's).
        build_id: the software_registry build timed; omit for the default
            (GPU: LAMMPS_GPU's build).
        job_ids: the scheduler job ID(s), kept in benchmarks_provenance.
        date: YYYY-MM-DD of the runs; omit for today.
        node_type: hardware label; omit to reuse the partition's records'.
        tag: id part for the model, e.g. "r3mhf32-f32"; default from the model.
        timestep_fs: the MD timestep, for extra.ns_per_day.
        dry_run: build and validate the records, append nothing.
    """
    return lammps.bench_records(facility, cases, method, bench_dir, table_path, device, build_id,
                                job_ids, date, node_type, tag, timestep_fs, dry_run)


@_tool
def lammps_check_build(facility: str, build_id: str | None = None) -> dict:
    """Check that a recorded LAMMPS build still works on the cluster: its
    env script exists, <install_path>/bin/lmp_mpi runs, no shared library
    is missing (ldd), `lmp_mpi -h` gives the recorded version, lists every
    package of the record's variant.libs (e.g. ML-METATOMIC, EXTRA-PAIR for
    D3, PLUMED) and has the facility's pair style (the lammps pack's
    LAMMPS_PAIR_STYLE, also launch_plan's `pair_style`): pair_style
    metatomic, or pair_style mliap with the KOKKOS, ML-IAP and PYTHON
    packages. Read-only (runs `lmp -h` on the login node), no permission
    step needed. kairo's E0 calls it for a run with code lammps.

    Returns {"ok", "build_id", "env_script_ok", "binary", "version",
    "packages", "recorded_packages", "missing_packages", "missing_libs",
    "pair_style", "pair_style_ok", "pair_metatomic" (kept for old callers),
    "warnings"}.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        build_id: a software_registry build_id (code lammps); omit for the
            default build. HOKUSAI's D3 build is
            lammps-4jul2026-metatomic-d3-mpi-cpu-gcc.
    """
    from hpc_codes import build_check
    return build_check.lammps_check_build(facility, build_id)
