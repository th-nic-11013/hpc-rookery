"""hpc_codes MCP tools: mace.

hpc_codes/server.py loads every module in this folder. A new tool for MACE runs
goes here. mlip_committee_job_render writes an active-learning round's
committee-scoring job (hpc_codes/mlip_committee.py); local only.
"""
from hpc_agent_core import config
from hpc_codes import mlip_committee, packs
from hpc_codes.mcp_tools import _tool


@_tool
def mlip_committee_job_render(facility: str, pool: list[str], members: dict, remote_dir: str,
                              out_dir: str, head: str | None = "Default", dtype: str = "float64",
                              dispersion: str = "none", trust_lo: float | None = None,
                              trust_hi: float | None = None, threads: int = 28,
                              env_script: str | None = None,
                              hyogo_src: str = "~/agent/work/tools/hyogo-src",
                              name: str | None = None, safety: float = 2.0,
                              memory_gib: float | None = None, note: str | None = None,
                              overwrite: bool = False) -> dict:
    """Write the run folder of a MACE committee-scoring job (an active-learning
    round's pool scored by K members) and its submit_job spec. Local only:
    writes out_dir, never touches the cluster.

    The folder holds pool/<file>.extxyz (copies), the mace pack's predict.py
    and run_pool.sh, which runs predict.py on each pool file with every
    member (CPU, OMP threads, one file at a time; a file whose members all
    have predictions is skipped, so a resubmit finishes what is left), then
    `python -m hyogo.mace.committee_run` (mlip_committee with no mcp SDK) on
    the cluster. Only committee/{scores.npy, scores.json, committee.csv,
    committee.json} come back; predictions stay on the cluster.

    Walltime: frames x atoms x members at the rate of job 9965272 (3,948 x
    456-atom frames x 4 members in 2.8 h at 28 threads) plus 10 s per model
    load, times safety, rounded up to 15 min (at least 30 min).

    Before it: the pool extxyz files (structure_to_extxyz, framework_check),
    the members' .model files on the cluster. After it: fs_stat
    preflight.fs_stat (hyogo checkout with committee_run, else fs_upload
    one), fs_upload upload.local_path -> upload.remote_path,
    render_job_script(facility, spec), show it, submit_job(facility, spec);
    when done fs_download each download.fs_download item, then
    mlip_select_frames(**then.mlip_select_frames, ...).

    Returns {"out_dir", "files", "pool": [{file, frames, atoms_max}],
    "frames", "members", "estimate": {seconds, duration, safety, basis},
    "spec", "upload", "preflight", "download", "then", "warnings"}.

    Refuses: fewer than 2 members; member, head or file names with
    characters other than letters, digits, _ . -; two pool files with one
    name; a pool file that is not local plain .extxyz; remote paths that are
    not absolute or ~/; trust_lo >= trust_hi; a non-empty out_dir without
    overwrite.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        pool: local pool extxyz files, in pool order (mlip_select_frames'
            order).
        members: {name: model path on the cluster}; name names the
            predictions file (e.g. {"r3m0": "~/agent/work/.../m.model"}).
        remote_dir: the job folder on the cluster, under ~/agent/work/.
        out_dir: the local run folder to write (uploaded as remote_dir).
        head: model head for every member (None: predict.py's default).
        dtype: "float64" (default) or "float32".
        dispersion: "none" or "included": what the members' energies hold.
        trust_lo, trust_hi: sigma_F_max window in meV/A for the summary.
        threads: OMP threads, = cores requested (default 28, the basis).
        env_script: the MLIP env to source; default the mace build's
            env_script in software_registry.
        hyogo_src: hyogo checkout on the cluster (holds hyogo/).
        name: job name (default out_dir's name).
        safety: factor on the time estimate (default 2).
        memory_gib: memory to request (default the partition's).
        note: extra comment lines for run_pool.sh's header.
        overwrite: replace an existing out_dir.
    """
    config.get_facility(facility)
    vals = packs.pack_values(facility, "mace")
    cpu = vals.get("MACE_CPU") or {}
    if env_script is None:
        env_script = packs.resolve_build(facility, "mace")["env_script"]
    return mlip_committee.render(pool, members, remote_dir, out_dir, env_script=env_script,
                                 partition=cpu.get("partition"), head=head, dtype=dtype,
                                 dispersion=dispersion, trust_lo=trust_lo, trust_hi=trust_hi,
                                 threads=threads, hyogo_src=hyogo_src, name=name, safety=safety,
                                 memory_gib=memory_gib, note=note, overwrite=overwrite)
