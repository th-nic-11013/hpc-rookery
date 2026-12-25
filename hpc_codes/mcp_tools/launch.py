"""hpc_codes MCP tools: launch.

hpc_codes/server.py loads every module in this folder. A new launch tool goes here;
a new group of tools is a new module beside this one.

Launch planning. Local: reads records and pack values, never the cluster.
"""
from typing import Annotated, Literal

from pydantic import Field

from hpc_agent_core import submit_guard
from hpc_codes import launch
from hpc_codes.mcp_tools import _tool


# In the schema, not only the docstring: small models dropped `steps` on "a cell optimisation
# of about 30 steps" (kairo L1-launch-01, 2/10 on 2026-11-26) and got no total estimate.
STEPS = ("MD or optimisation steps the run will take; pass the count the user gives (\"about 30 "
         "steps\" -> 30); eval: energy+forces calls, frames x models; train: epochs. Without it the estimate has no total.")


@_tool
def launch_plan(facility: str, code: str, run_type: str, system: dict,
                method: dict | None = None, build_id: str | None = None,
                nodes: int | None = None, optimize: Literal["cost", "time"] = "cost",
                steps: Annotated[int | None, Field(description=STEPS)] = None, hfx_memory_mb: int | None = None,
                gpus: int | None = None, device: Literal["gpu", "cpu"] | None = None,
                layout: str | None = None, cycles: int | dict | None = None,
                runs: int | None = None, partition: str | None = None) -> dict:
    """How to launch a run of `code` on this facility: the build, the
    ranks x threads layout and node count, a job-spec fragment for
    submit_job, and a cost estimate, from the recorded builds and
    benchmark timings. Local only: never contacts the cluster.

    Merge `job_spec` into the submit_job spec and add name, directory,
    executable (with `build.executable`, the build's binary, when the plan
    gives one; never a guessed name) and attributes.duration
    (`estimate.suggested_duration` when present). Keep `job_spec.plan_signature` when there is one: the
    server's submit guard is on and submit_job refuses a spec without it
    or with other resources or attributes. `basis.match` says how good the timing is: "exact"
    (this system was benchmarked), "similar" (a system within 30 % in
    size; the time is rough) or "none" (a common layout and no estimate;
    benchmark first if the job is long). With no timing of the code on the
    facility at all (a new facility), "none" comes with
    `basis.default_layout`: "pack" (the pack's default) or "generic" (every
    core, 4/2/1 threads per rank, never measured; a warning says so). It is
    signed like any plan, so a guarded harness can submit the short first
    benchmark; set its duration yourself. When the label is recorded but
    not with the `method` asked for, `basis.why` says so and lists the
    recorded values; no time is scaled across methods.

    geo_opt / cell_opt with no optimisation record of this or a similar
    system fall back to a single_point record of the same label and
    method as the per-step time (one energy+forces evaluation): the
    estimate is "s_per_step", rough, times `steps`, and a warning says
    so. It is conservative: on HOKUSAI an HSE06 cell_opt step of 456-atom
    UiO-66 averaged 423 s against 464 s for the single point with
    forces and stress (0.91x). `basis.run_type` names the run type whose
    timing was used. Optimisation records are always preferred.

    Hybrids: when the exact record carries its HFX memory (hfx_eri_mib,
    peak_mib_per_rank, written by cp2k_record_from_run), `memory` gives
    the exchange integrals per rank at the planned layout, the estimated
    peak per rank against the rank's share of node memory, and
    suggested_hfx_memory_mb for cp2k_make_input's hfx.memory_mb. A node
    count whose ranks wouldn't fit is not chosen, and a fixed one gets a
    warning; so does an hfx_memory_mb below the integrals per rank (CP2K
    then computes the rest on the fly and the estimate is too low).
    Rough: it assumes the integrals total about the same at any layout.

    Packs differ (the facility's pack values say which kind):
    - cp2k fills every core of every node (R x T = cores per node).
    - a partial-node pack (lammps: MLIP MD) may use fewer cores than the
      node has; the cost counts the cores used, optimize="cost" picks the
      fewest core-seconds per step, and a warning says the node is shared.
      With nothing recorded it returns the pack's default layout. An MLIP
      layout on part of a node also warns that its timing assumed a quiet
      node (a shared one ran MLMD at half speed) and names the fastest.
      Where the facility measured one GPU (<CODE>_GPU, lammps on HOKUSAI),
      device="gpu" plans that run from the GPU timings (one GPU and the
      cores it is billed as, `resources.gpus` 1), and an md_step or
      single_point plan with exact timings on both devices adds
      `device_choice`: {cpu, gpu (layout, partition, value,
      core_hours_per_unit, total_wall_s, total_core_hours, record_id),
      speedup_gpu, break_even_wait_fraction, gpu_saves_wall_s (with steps),
      why, how}: the GPU run finishes first while its extra queue wait stays
      below gpu_saves_wall_s. Tell the user both, with the GPU queue's
      usual wait; plan again with the other device for its signed spec.
    - a GPU pack (mace: training, replay selection) takes `gpus`: one
      process per GPU on one node, each with the cores a GPU is billed
      as. run_type "train" (or "finetune") is timed from the train records
      mlip_record_from_run wrote on the same partition (GPU model), GPUs
      and threads (device="cpu": the CPU layout): pass
      system.train_atoms (atoms per epoch, every head's training frames,
      replay included) and steps = epochs; s_per_epoch is scaled by
      train_atoms and estimate.suggested_duration is the walltime.
      Over <CODE>_MAX_WALL_S, estimate.epochs_per_job says what fits in a
      job. With no such record `estimate` is null and the walltime is
      yours to set (time a 2-epoch copy and record it). `layout.distributed` is true for more
      than one GPU: pass it to mace_make_finetune's `distributed`. Where the
      facility shares GPUs by memory (leapfrog), the plan's
      custom_attributes.gpu_mem_mib is the memory per GPU for this run_type
      (train, single_point for scoring), signed like the rest.
      partition= picks another of the pack's GPU partitions (HOKUSAI:
      "gpu_i", 24 h, for short tests; default "gpu"); the plan is signed
      for it and a warning gives its wall-time limit.
      device="cpu" plans the same runs on CPU nodes from the facility's
      measured layout (<CODE>_CPU): one process, threads bound to cores
      (OMP_PROC_BIND/OMP_PLACES and srun --cpu-bind), the node to itself
      where the facility says so. Unbound or spread over both sockets,
      MACE training ran 4-10x slower. Refused where nothing is measured.

    Layout override: layout="RxT" with nodes=N takes that layout instead
    of the best one, only when this system (label), method and run type
    has a valid record at R x T on N nodes ("exact" match); the plan is
    signed for it. Anything else is refused, naming the recorded valid
    layouts per node count: pick one of them, or benchmark first.

    run_type="benchmark" (a CPU pack with benchmark scripts, e.g. cp2k)
    plans the layout-scan benchmark job itself, as bench_job.sh asks: one
    exclusive node, every core one process of one thread, no launcher
    (the scripts launch each run), `attributes.duration` set from the
    stage timeouts and the pack's smoke and scan layouts (at least
    00:30:00, at most 00:53:00; also `estimate.suggested_duration`, with
    the worst case in `estimate.worst_case_core_hours`), and
    `benchmark.environment` (BENCH_LIMIT_S, SMOKE_LAYOUTS, SCAN_LAYOUTS,
    SMOKE_TIMEOUT, SCAN_TIMEOUT), already in `job_spec.environment`. Submit
    it as `job_spec` plus name, directory (the uploaded benchmark folder)
    and cp2k_bench_input(scripts=true)'s `submit_fields`: its executable,
    and its environment ADDED to job_spec.environment (keep
    BENCH_LIMIT_S: the scripts' time guard reads it). nodes other than 1
    is refused.

    run_type="mc_step" (raspa: a GCMC point, a TMMC window, a fixed-N
    placement) plans one Monte Carlo run, one job per point: one process of
    T threads on one node, no launcher; the executable is raspa3 in the
    point's folder. Only when the user asks for packing, `runs` points side
    by side in one job (the largest loading of the batch in
    system["molecules"], `cpu_cores_per_process` = runs x T, a loop starting
    raspa3 in each folder in the background and then `wait`). The timing is seconds per MC step from the record of the same
    label and method (method.interface "RASPA3 gcmc" / "tmmc" / "nvt" /
    "npt", method.model the force field) whose production molecules are
    nearest system["molecules"] (`basis.options`: per thread count); the
    total is cycles (init + equil + prod) x max(20, molecules) steps.
    A walltime past the partition's limit is capped there, and
    `estimate.cycles_per_job` plus a warning say how many cycles fit and how
    to continue from the restart file. No record of the label: the pack's
    default threads, no estimate. e.g. system={"label":
    "UiO-66-conv-2x2x2-water", "atoms": 3648, "molecules": 1000},
    method={"interface": "RASPA3 gcmc"}, cycles={"init": 5000, "equil":
    15000, "prod": 60000}.

    code lammps and code mace: `pair_style` is how MACE runs in this
    facility's LAMMPS (the lammps pack's LAMMPS_PAIR_STYLE: "metatomic" or
    "mliap"; null without a lammps pack). Export the fine-tuned model for it
    and write the MD input with it. A lammps pack's LAMMPS_RUN_ARGS (switches
    such as a KOKKOS build's) come as `job_spec.arguments`: keep them and add
    `-in <input>` after them. A lammps pack whose LAMMPS_PARTITION is its
    LAMMPS_GPU partition plans the GPU run when device is omitted.

    Returns {"build", "layout", "basis": {match, run_type, why, record_ids,
    options: [per node count: layout, value, core_hours_per_unit,
    efficiency, memory (hybrids)]}, "job_spec", "estimate" | null,
    "device_choice" (see above, when both devices are timed),
    "memory": {eri_total_mib, eri_per_rank_mib, est_peak_mib_per_rank,
    limit_mib_per_rank, fits, suggested_hfx_memory_mb, record_id, rough}
    | null, "warnings"}, plus "benchmark": {environment, smoke_layouts,
    scan_layouts, runs, needed_s, limit_s} for run_type="benchmark". Read
    the memory warnings to the user.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        code: code pack, e.g. "cp2k".
        run_type: aimd_step, md_step (MLIP or classical MD), single_point,
            geo_opt, cell_opt, train (GPU packs; "finetune" is the same;
            system.train_atoms = atoms per epoch), benchmark (the
            layout-scan benchmark job), mc_step (a Monte Carlo point,
            raspa) or eval (score MLIP models on labelled frames, GPU
            packs such as mace: steps = frames x models; timed from the
            MLIP single_point records on the plan's partition and threads,
            start-up from extra.first_step_s).
        system: mapping with key "atoms" (int, required); optional "label"
            (str, e.g. "UiO-66-conv") finds an exact record, "electrons"
            (int) sharpens "similar". e.g. {"atoms": 456, "label": "UiO-66-conv"}.
        method: optional mapping of exact filters on the recorded method;
            keys are the benchmarks method fields: functional (str), hybrid
            (bool), basis (str), cutoff_ry (float), dispersion (str: records
            say "D3", "D3BJ" or null; cp2k_make_input's d3 "zero", "bj",
            "none" match them too), model (str, MLIP), e.g. {"functional": "revPBE", "hybrid": false,
            "cutoff_ry": 450}.
        build_id: a software_registry build_id; omit for the default build.
        nodes: fix the node count; omit to choose one.
        optimize: "cost" (fewest core-hours, the default) or "time"
            (fastest at >= 70 % parallel efficiency).
        steps: MD or optimisation steps the run will take; pass the count the
            user gives ("about 30 steps" -> 30). Without it no total estimate.
        hfx_memory_mb: the HFX MAX_MEMORY per MPI rank the input will use
            (cp2k_make_input's hfx.memory_mb, 3000 by default there), to
            check the integrals fit in it.
        gpus: GPUs for a GPU pack (default 1); with device="gpu" on a CPU
            pack with <CODE>_GPU, only 1; otherwise refused for a CPU pack.
        device: "gpu" for a CPU pack's measured GPU run (lammps MLMD);
            "cpu" to run a GPU pack's job (mace: training, replay
            selection) on CPU nodes; omit (or "gpu") for GPUs.
        layout: "<ranks per node>x<threads per rank>", e.g. "16x7", with
            nodes: use that recorded layout (see above); omit to choose.
        cycles: mc_step only: {"init": ..., "equil": ..., "prod": ...} (the
            input's cycles; a continuation with no initialization: init 0)
            or one total. Without it no total estimate.
        runs: mc_step only: points side by side in one job (default 1, one
            point per job; more only when the user asked for packing).
        partition: a GPU pack's partition other than its default, among
            the pack's GPU partitions (e.g. "gpu_i"); refused on CPU.

    The result's over_time_s is how long the scheduler lets the job run
    past its walltime (and bills it); submit_job's worst case adds it.
    """
    result = launch.plan(facility, code, run_type, system, method, build_id, nodes,
                         optimize, steps, hfx_memory_mb, gpus, device, layout, cycles, runs,
                         partition=partition)
    # kairo F13-7: the scheduler's overtime grace, so a harness's own worst case matches submit_guard's
    result["over_time_s"] = submit_guard.over_time_s(
        facility, ((result.get("job_spec") or {}).get("attributes") or {}).get("queue_name"))
    if submit_guard.enabled():
        # G95: submit_job then accepts only this job_spec's resources and attributes.
        result["job_spec"]["plan_signature"] = submit_guard.sign(facility, result["job_spec"])
    return result
