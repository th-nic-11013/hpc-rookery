"""launch_plan: from "what to run" to "how to launch it here".

A workflow says which code, run type, system and method it wants to run;
this answers with the build, the ranks x threads layout and node count,
a job-spec fragment for submit_job, and a cost estimate, all taken from
software_registry, the benchmarks records and the facility's pack values.
Local only: it reads records and values and never contacts the cluster.

The launch line is the pack value <CODE>_LAUNCH, a mapping of templates
({R}, {T}, {N}, {G}, {env_script} and any other pack value by name), so a
PBS or PJM facility, or another code, brings its own.

Three optional pack values widen the CP2K-shaped default (fill every core
of every node; with nothing recorded on the facility, a generic flagged
layout), each only for the pack that sets it (G38):
- <CODE>_PARTIAL_NODE true: a layout may use fewer cores than the node has
  (an MLIP MD run is fastest at 1 rank x 56 threads of 112), and cost is
  counted on the cores the layout uses;
- <CODE>_EXCLUSIVE_FROM_S n (with _PARTIAL_NODE): an MLIP MD leg whose
  estimated wall time is at least n seconds asks for its node alone
  (exclusive_node_use), is billed for every core of it, and takes the
  fastest layout unless layout= is given (an MLMD leg sharing a node ran at
  about half speed; the user's rule after kairo live-mlmd-1). With no steps
  the length is unknown: the plan stays shared and a warning says so;
- <CODE>_DEFAULT_LAYOUT "RxT": the layout when nothing is recorded yet,
  instead of the generic one (every core, 4, 2 or 1 threads per rank,
  basis.default_layout "generic", flagged in the warnings);
- <CODE>_GPUS_PER_NODE (with <CODE>_CORES_PER_GPU): a GPU pack. The plan
  takes `gpus`, runs one process per GPU on one node, and needs no timing.
  A GPU pack may also set <CODE>_CPU, the facility's measured CPU layout
  for the same runs (device="cpu"): one process with threads bound to
  cores, on a node of its own if the facility says so.

run_type "benchmark" plans the layout-scan benchmark job itself (the pack's
bench_job.sh): one exclusive node, <CODE>_CORES_PER_NODE processes of one
core, no launcher (the scripts launch each run), a walltime from the stage
scripts' timeouts and the pack's smoke and scan layouts, and the settings
bench_job.sh reads from the environment. layout="RxT" (with nodes) picks
one of the matched system's valid recorded layouts instead of the best one.
"""
import math
import re
from collections import Counter

from hpc_agent_core import config
from hpc_codes import packs, records

RUN_TYPES = ("aimd_step", "md_step", "single_point", "geo_opt", "cell_opt", "train", "benchmark")
SIMILAR_ATOMS = 0.30      # a "similar" system has atoms within +-30 %
MIN_EFFICIENCY = 0.7      # optimize="time" won't buy speed below this
MEM_HEADROOM = 0.9        # a rank may use this share of its slice of node memory
#: threads per rank for the generic layout when nothing is recorded on a facility
#: (the first that divides the cores per node): few enough ranks to stay clear of
#: per-rank memory trouble, every core used (HOKUSAI 112 -> 28x4, Seva 48 -> 12x4)
GENERIC_THREADS = (4, 2, 1)
#: the benchmark job (run_type "benchmark"; the pack's bench_job.sh): the stage
#: scripts' default seconds per run (stage1_smoke.sh, stage2_scan.sh), the time a
#: run needs left before it starts beyond its timeout (30 s kill grace + 60 s,
#: run_layouts.sh), start-up and summary, and the template's --time (0:53:00).
#: The walltime is the sum over the smoke and scan runs, in whole minutes, at
#: least DURATION_FLOOR_S (the benchmark job's own floor) and at most BENCH_MAX_S.
BENCH_TIMEOUTS = {"SMOKE_TIMEOUT": 120, "SCAN_TIMEOUT": 240}
BENCH_RUN_MARGIN_S = 90
BENCH_OVERHEAD_S = 120
BENCH_MAX_S = 53 * 60
DURATION_FLOOR_S = 1800
#: a run's suggested walltime (_duration) is rounded up to this step: 15 min, so a
#: short single point is not billed a 30-min worst case (1 HOKUSAI node: 28 core-h, not 56)
DURATION_STEP_S = 900


def _method_key(r: dict) -> tuple:
    m = r["method"]
    if m.get("model") is not None:   # an MLIP record (G37): no DFT fields
        return (r["system"]["label"], m["model"], m.get("precision"), m.get("interface"),
                m.get("device"), r["version"])
    return (r["system"]["label"], m["functional"], m["basis"], m["cutoff_ry"],
            m.get("rel_cutoff_ry"), m["hybrid"], r["version"])


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b)
    return str(a).strip().lower() == str(b).strip().lower()


# Records say "D3" / "D3BJ" / null; hyogo's cp2k_make_input says d3="zero" / "bj" /
# "none" (kairo live run 1, gap 20: method.dispersion="zero" matched nothing).
DISPERSION_ALIASES = {"zero": "d3", "d3zero": "d3", "d30": "d3", "bj": "d3bj",
                      "none": None, "null": None, "off": None, "no": None, "": None}
DISPERSION_NOTE = ('dispersion: records say "D3" (zero damping; cp2k_make_input d3="zero"), '
                   '"D3BJ" (d3="bj") or null (d3="none"); either spelling matches')


def _dispersion(v):
    """One spelling per dispersion correction: D3, d3="zero" and D3(0) are
    the same; D3BJ, D3(BJ) and d3="bj" are the same; none/null/off are None."""
    if v is None or v is False:
        return None
    key = "".join(c for c in str(v).lower() if c.isalnum())
    return DISPERSION_ALIASES.get(key, key)


def _method_matches(m: dict, k: str, v) -> bool:
    if k == "dispersion":
        return _dispersion(m.get(k)) == _dispersion(v)
    return _same(m.get(k), v)


def _fill(obj, subs: dict):
    if isinstance(obj, dict):
        return {k: _fill(v, subs) for k, v in obj.items()}
    return str(obj).format_map(subs)


def _duration(seconds: float) -> str:
    """Walltime with headroom: 1.5x plus 10 min, rounded up to DURATION_STEP_S (15 min)."""
    s = math.ceil((seconds * 1.5 + 600) / DURATION_STEP_S) * DURATION_STEP_S
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:00"


def _hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _benchmark_plan(facility, code, prefix, vals, build_id, nodes, steps, layout) -> dict:
    """The layout-scan benchmark job as the pack's bench_job.sh asks for it:
    one exclusive node, every core one process of one thread (each run is
    launched by the scripts, so the plan has no launcher), a walltime that
    covers the smoke and scan runs, and the settings bench_job.sh reads."""
    if nodes not in (None, 1):
        raise ValueError(f"a {code} benchmark job runs on one node (bench_job.sh); nodes={nodes} is not "
                         "possible here. Multi-node layouts are timed with the benchmark skill's "
                         "multinode_layouts_job.sh, outside launch_plan.")
    if layout is not None:
        raise ValueError('layout= picks a recorded layout for a run; a benchmark job scans the pack\'s '
                         f'layouts ({prefix}_SCAN_LAYOUTS)')
    if steps is not None:
        raise ValueError("steps is not a benchmark setting: the MD steps are in the inputs "
                         "(cp2k_bench_input steps / smoke_steps)")
    smoke = str(vals.get(f"{prefix}_SMOKE_LAYOUTS") or "").split()
    scan = str(vals.get(f"{prefix}_SCAN_LAYOUTS") or "").split()
    if not smoke or not scan:
        raise ValueError(f"{facility}'s {code} pack has no {prefix}_SMOKE_LAYOUTS and {prefix}_SCAN_LAYOUTS, "
                         "so it has no benchmark job to plan")
    cores = int(vals[f"{prefix}_CORES_PER_NODE"])
    partition = vals.get(f"{prefix}_PARTITION")
    build = packs.resolve_build(facility, code, build_id)
    smoke_s, scan_s = BENCH_TIMEOUTS["SMOKE_TIMEOUT"], BENCH_TIMEOUTS["SCAN_TIMEOUT"]
    need = (len(smoke) * (smoke_s + BENCH_RUN_MARGIN_S) + len(scan) * (scan_s + BENCH_RUN_MARGIN_S)
            + BENCH_OVERHEAD_S)
    limit = min(BENCH_MAX_S, max(DURATION_FLOOR_S, math.ceil(need / 60) * 60))
    duration = _hms(limit)
    env = {"BENCH_LIMIT_S": str(limit), "SMOKE_LAYOUTS": " ".join(smoke), "SCAN_LAYOUTS": " ".join(scan),
           **{k: str(v) for k, v in BENCH_TIMEOUTS.items()}}
    attributes = {"duration": duration}
    if partition:
        attributes["queue_name"] = partition
    job_spec = {"environment": dict(env),
                "resources": {"node_count": 1, "processes_per_node": cores, "cpu_cores_per_process": 1,
                              "exclusive_node_use": True},
                "attributes": attributes}
    warnings = []
    if need > limit:
        warnings.append(f"the smoke and scan runs may need {need} s, more than the {limit} s cap: the "
                        "scripts will not start the last scan layouts (NOT STARTED), so stage 2 fails "
                        "with what finished recorded; scan fewer layouts (SCAN_LAYOUTS) to fit")
    why = (f"the benchmark job (bench_job.sh): one exclusive node, {cores} processes of one core, "
           f"{len(smoke)} smoke run(s) of up to {smoke_s} s and {len(scan)} scan run(s) of up to "
           f"{scan_s} s, each needing {BENCH_RUN_MARGIN_S} s more left to start, plus "
           f"{BENCH_OVERHEAD_S} s start-up; walltime {duration} (at least {_hms(DURATION_FLOOR_S)}, "
           f"at most {_hms(BENCH_MAX_S)}). Stage 3 (VALIDATE_INPUT) is not budgeted: keep it none")
    worst = round(limit * cores / 3600, 2)
    return {"build": {k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
            "layout": {"nodes": 1, "ranks_per_node": cores, "threads_per_rank": 1},
            "basis": {"match": "none", "run_type": "benchmark", "record_ids": [], "options": [], "why": why},
            "job_spec": job_spec,
            "estimate": {"metric": "wall_s", "value": need, "rough": True, "core_hours_per_unit": None,
                         "total_wall_s": float(min(need, limit)), "total_core_hours": worst,
                         "worst_case_core_hours": worst, "suggested_duration": duration},
            "memory": None,
            "benchmark": {"environment": env, "smoke_layouts": smoke, "scan_layouts": scan,
                          "runs": len(smoke) + len(scan), "needed_s": need, "limit_s": limit},
            "warnings": warnings}


def _mlmd_benchmark_plan(facility, code, prefix, vals, build_id, nodes, steps, layout, gpus,
                         device) -> dict:
    """MLMD benchmark gap 1: the job the pack's bench_mlmd.sh runs in, which times every
    case at every layout of <CODE>_BENCH (CPU: one node to itself, copies side by side;
    device="gpu": one GPU of <CODE>_GPU). The script launches each run, so the spec has no
    launcher; its environment carries the layouts, the binary and the time guard."""
    bench = vals[f"{prefix}_BENCH"]
    if nodes not in (None, 1):
        raise ValueError(f"a {code} benchmark job runs on one node; nodes={nodes} is not possible")
    if layout is not None:
        raise ValueError(f"layout= picks a recorded layout for a run; the benchmark job times "
                         f"{prefix}_BENCH's layouts (narrow them with the LAYOUTS environment variable)")
    if steps is not None:
        raise ValueError('steps is not a benchmark setting: the warm-up and timed steps are in each '
                         'case\'s input (hyogo lammps_make_input mode "time")')
    gpu_cfg = vals.get(f"{prefix}_GPU") if isinstance(vals.get(f"{prefix}_GPU"), dict) else None
    on_gpu = device == "gpu"
    if on_gpu and not gpu_cfg:
        raise ValueError(f"{facility}'s {code} pack has no {prefix}_GPU: no GPU benchmark to plan")
    if gpus not in (None, 1) or (gpus and not on_gpu):
        raise ValueError('a GPU benchmark uses one GPU: pass device="gpu" and no gpus (or gpus=1)')
    if on_gpu:
        cores, partition = int(gpu_cfg["cores_per_gpu"]), gpu_cfg["partition"]
        procs, threads, exclusive = 1, cores, False
        layouts = str(bench.get("gpu_layouts") or f"1x{cores}").split()
        build = packs.resolve_build(facility, code, build_id or gpu_cfg.get("build_id"))
        srun_opts = bench.get("gpu_srun_opts", "--mpi=pmix --cpu-bind=cores")
    else:
        cores, partition = int(vals[f"{prefix}_CORES_PER_NODE"]), vals.get(f"{prefix}_PARTITION")
        procs, threads = int(bench["processes"]), int(bench["threads"])
        exclusive = bool(bench.get("exclusive", True))
        layouts = str(bench["layouts"]).split()
        build = packs.resolve_build(facility, code, build_id)
        srun_opts = bench.get("srun_opts", "--mpi=pmix --cpu-bind=cores --exact")
    have = procs * threads
    for lay in layouts:
        f = [int(x) for x in lay.split("x")]
        if len(f) not in (2, 3) or (len(f) == 3 and f[0] * f[1] * f[2] > have) or f[-2] * f[-1] > have:
            raise ValueError(f"{prefix}_BENCH layout {lay} needs more than the {have} cores the job has")
    exe = (vals.get(f"{prefix}_EXE") or {}).get(build["build_id"])
    if not exe:
        raise ValueError(f"{prefix}_EXE names no binary for build {build['build_id']}: add it to "
                         f"facilities/{facility}/codes/{code}/values.json")
    limit, run_timeout = int(bench.get("limit_s", 3600)), int(bench.get("run_timeout_s", 900))
    env = {"LMP": exe, "LAYOUTS": " ".join(layouts), "BENCH_LIMIT_S": str(limit),
           "RUN_TIMEOUT": str(run_timeout), "SRUN_OPTS": srun_opts,
           **{k: v for k, v in (vals.get(f"{prefix}_LAUNCH") or {}).get("environment", {}).items()
              if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    resources = {"node_count": 1, "processes_per_node": procs, "cpu_cores_per_process": threads,
                 **({"gpus": 1} if on_gpu else {}), **({"exclusive_node_use": True} if exclusive else {})}
    attributes = {"duration": _hms(limit), **({"queue_name": partition} if partition else {})}
    job_spec = {"pre_launch": f"source {build['env_script']}", "environment": dict(env),
                "resources": resources, "attributes": attributes}
    slots = sum(1 for _ in layouts)
    why = (f"the MLMD benchmark job (bench_mlmd.sh): "
           + (f"one GPU and its {cores} cores on {partition}" if on_gpu else
              f"one {partition} node{' to itself' if exclusive else ''}, {procs} x {threads} cores")
           + f"; every case at {' '.join(layouts)} ({slots} slot(s) per case, copies side by side "
           f"count once), each run up to {run_timeout} s; walltime {_hms(limit)}, and a slot that "
           "could not finish in what is left is not started (not_started in bench.tsv)")
    billed = cores if (exclusive or on_gpu) else have
    warnings = [f"cases x {slots} slots x up to {run_timeout} s must fit in {_hms(limit)}: with more "
                "cases, narrow LAYOUTS or split the cases over two jobs"]
    if on_gpu:
        warnings.append(f"{partition} jobs can wait hours to a day in the queue")
    return {"build": {k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
            "layout": {"nodes": 1, "ranks_per_node": procs, "threads_per_rank": threads,
                       **({"gpus": 1, "device": "gpu"} if on_gpu else {})},
            "basis": {"match": "none", "run_type": "benchmark", "record_ids": [], "options": [],
                      "why": why},
            "job_spec": job_spec,
            "estimate": {"metric": "wall_s", "value": None, "rough": True, "core_hours_per_unit": None,
                         "total_wall_s": None, "total_core_hours": round(limit * billed / 3600, 2),
                         "worst_case_core_hours": round(limit * billed / 3600, 2),
                         "suggested_duration": _hms(limit)},
            "memory": None,
            "benchmark": {"environment": env, "layouts": layouts, "script": "bench_mlmd.sh",
                          "limit_s": limit, "run_timeout_s": run_timeout},
            "warnings": warnings}


def _layouts_text(rows: list[dict]) -> str:
    by_nodes: dict[int, list[str]] = {}
    for r in sorted(rows, key=lambda r: (r["nodes"], r["metric"]["value"])):
        lt = f"{r['ranks_per_node']}x{r['threads_per_rank']}"
        if lt not in by_nodes.setdefault(r["nodes"], []):
            by_nodes[r["nodes"]].append(lt)
    return "; ".join(f"{n} node(s): {', '.join(ls)}" for n, ls in sorted(by_nodes.items())) or "none"


def _used(r: dict) -> int:
    """Cores per node a record's layout occupies (the whole node for a
    full-node pack, fewer for a partial-node one)."""
    return r["ranks_per_node"] * r["threads_per_rank"]


def _per_node(group: list[dict], by_cost: bool = False) -> dict[int, dict]:
    """The best record at each node count: the fastest, or with by_cost
    (a partial-node pack asked for cost) the fewest core-seconds per unit."""
    score = (lambda r: r["metric"]["value"] * _used(r)) if by_cost else (lambda r: r["metric"]["value"])
    best = {}
    for r in group:
        n = r["nodes"]
        if n not in best or score(r) < score(best[n]):
            best[n] = r
    return best


def _options(best: dict[int, dict]) -> list[dict]:
    one = best.get(1)
    out = []
    for n, r in sorted(best.items()):
        v = r["metric"]["value"]
        out.append({"nodes": n, "layout": f"{r['ranks_per_node']}x{r['threads_per_rank']}",
                    "value": v, "core_hours_per_unit": round(v * n * _used(r) / 3600, 4),
                    "efficiency": round(one["metric"]["value"] / (n * v), 2) if one else None,
                    "record_id": r["id"]})
    return out


def _node_mib(facility: str, partition: str | None) -> float | None:
    """Memory per node of the partition, from the facility's bundled facts."""
    if not partition:
        return None
    try:
        parts = config.load_facts(facility).get("partitions") or []
    except (OSError, ValueError):
        return None
    for p in parts:
        if isinstance(p, dict) and p.get("name") == partition and p.get("memory_per_node_gib"):
            return float(p["memory_per_node_gib"]) * 1024
    return None


def _hfx_info(group: list[dict]) -> dict | None:
    """The exact-exchange memory of a recorded hybrid: the ERIs kept in RAM
    (a total over ranks, about the same at any layout) and what each rank
    holds besides them (peak per rank minus its share of the ERIs). From the
    newest record of the group that has both (cp2k_record_from_run writes
    them; G16)."""
    have = [r for r in group if (r.get("extra") or {}).get("hfx_eri_mib")
            and (r.get("extra") or {}).get("peak_mib_per_rank")]
    if not have:
        return None
    r = max(have, key=lambda r: str(r["date"]))
    eri, peak = r["extra"]["hfx_eri_mib"], r["extra"]["peak_mib_per_rank"]
    ranks = r["nodes"] * r["ranks_per_node"]
    return {"record_id": r["id"], "eri_total_mib": eri, "base_mib_per_rank": max(peak - eri / ranks, 0.0)}


def _memory_at(info: dict, nodes: int, rpn: int, node_mib: float | None) -> dict:
    per_rank = info["eri_total_mib"] / (nodes * rpn)
    peak = info["base_mib_per_rank"] + per_rank
    limit = node_mib / rpn * MEM_HEADROOM if node_mib else None
    return {"eri_per_rank_mib": round(per_rank), "est_peak_mib_per_rank": round(peak),
            "limit_mib_per_rank": round(limit) if limit else None,
            "fits": None if limit is None else peak <= limit}


def _gpu_plan(facility, code, prefix, vals, launch, run_type, build_id, nodes, gpus) -> dict:
    """A GPU pack's plan: one process per GPU on one node, no timing needed."""
    per_node, per_gpu = int(vals[f"{prefix}_GPUS_PER_NODE"]), int(vals[f"{prefix}_CORES_PER_GPU"])
    gpus = 1 if gpus is None else gpus
    if not 1 <= gpus <= per_node:
        raise ValueError(f"gpus must be 1 to {per_node} on {facility} ({per_node} GPUs per node, "
                         "one node per job)")
    if nodes not in (None, 1):
        raise ValueError(f"{facility}'s {code} pack runs on one node per job; nodes={nodes} is not possible")
    build = packs.resolve_build(facility, code, build_id)
    partition = vals.get(f"{prefix}_PARTITION")
    subs = {k: v for k, v in vals.items() if not isinstance(v, (dict, list))}
    subs.update(R=gpus, T=per_gpu, N=1, G=gpus, env_script=build["env_script"])
    job_spec = {**_fill(launch, subs),
                "resources": {"node_count": 1, "processes_per_node": gpus,
                              "cpu_cores_per_process": per_gpu, "gpus": gpus},
                "attributes": {"queue_name": partition} if partition else {}}
    why = (f"{gpus} GPU(s), one process each with {per_gpu} cores (what a GPU is billed as); "
           "no timing is recorded for GPU runs, so there is no estimate")
    return {"build": {k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
            "layout": {"nodes": 1, "ranks_per_node": gpus, "threads_per_rank": per_gpu, "gpus": gpus,
                       "distributed": gpus > 1},
            "basis": {"match": "none", "run_type": None, "record_ids": [], "options": [], "why": why},
            "job_spec": job_spec, "estimate": None, "memory": None,
            "warnings": [f"no {run_type} timing on GPUs is recorded: set the walltime yourself; "
                         f"{gpus} GPU(s) are billed as {gpus * per_gpu} cores per hour"]}


def _cpu_plan(facility, code, prefix, vals, run_type, build_id, nodes, gpus) -> dict:
    """A GPU pack's runs on CPU nodes, from the facility's measured <CODE>_CPU layout:
    one process, threads bound to cores, no timing needed."""
    cpu = vals.get(f"{prefix}_CPU")
    if not isinstance(cpu, dict):
        raise ValueError(f"{facility}'s {code} pack has no {prefix}_CPU layout, so it plans GPU runs only. "
                         f"Measure a CPU layout first (a short run with threads bound to cores), then "
                         f"add {prefix}_CPU to facilities/{facility}/codes/{code}/values.json.")
    if gpus:
        raise ValueError('device="cpu" takes no gpus')
    if nodes not in (None, 1):
        raise ValueError(f"{facility}'s {code} pack runs on one node per job; nodes={nodes} is not possible")
    threads, per_node = int(cpu["threads"]), int(cpu["cores_per_node"])
    exclusive = bool(cpu.get("exclusive"))
    build = packs.resolve_build(facility, code, build_id)
    subs = {k: v for k, v in vals.items() if not isinstance(v, (dict, list))}
    subs.update(R=1, T=threads, N=1, G=0, env_script=build["env_script"])
    resources = {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": threads}
    if exclusive:
        resources["exclusive_node_use"] = True
    if cpu.get("memory_gib"):
        resources["memory"] = int(float(cpu["memory_gib"]) * 2**30)
    job_spec = {**_fill(cpu["launch"], subs), "resources": resources,
                "attributes": {"queue_name": cpu["partition"]} if cpu.get("partition") else {}}
    why = (f"{prefix}_CPU: {threads} threads bound to cores, the fastest layout measured here"
           + (f" ({cpu['source']})" if cpu.get("source") else "")
           + "; no timing is recorded for training, so there is no estimate")
    warnings = [f"no {run_type} timing on CPU is recorded: set the walltime yourself (a 2-epoch copy "
                "of the run gives s/epoch)"]
    if exclusive:
        warnings.append(f"the node is yours alone, so the job is billed for all {per_node} cores; "
                        "other runs can share it only inside this job (one srun --exact step each)")
    else:
        warnings.append(f"uses {threads} of {per_node} cores; other jobs on the node can slow it")
    return {"build": {k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
            "layout": {"nodes": 1, "ranks_per_node": 1, "threads_per_rank": threads, "gpus": 0,
                       "distributed": False, "device": "cpu"},
            "basis": {"match": "none", "run_type": None, "record_ids": [], "options": [], "why": why},
            "job_spec": job_spec, "estimate": None, "memory": None, "warnings": warnings}


def plan(facility: str, code: str, run_type: str, system: dict, method: dict | None = None,
         build_id: str | None = None, nodes: int | None = None, optimize: str = "cost",
         steps: int | None = None, hfx_memory_mb: int | None = None,
         gpus: int | None = None, device: str | None = None, layout: str | None = None,
         compare: bool = True) -> dict:
    """See launch_plan. `compare` (internal): for a CPU pack with a measured
    <CODE>_GPU, also plan the other device and add `device_choice`."""
    result = _plan(facility, code, run_type, system, method, build_id, nodes, optimize, steps,
                   hfx_memory_mb, gpus, device, layout)
    if compare and result.get("_gpu_capable"):
        _add_device_choice(result, facility, code, run_type, system, method, steps, optimize)
    result.pop("_gpu_capable", None)
    return result


def _add_device_choice(result, facility, code, run_type, system, method, steps, optimize) -> None:
    """MLMD benchmark gap 2: with timings of the same system on both devices,
    say which finishes first and how much extra queue wait the GPU can afford.
    The other device's spec is not included: plan it with device= to get it signed.
    A GPU plan is compared with the fastest CPU layout (optimize="time"), so the
    GPU's advantage is not overstated; a CPU plan with the GPU at its own optimize."""
    on_gpu = result["layout"].get("device") == "gpu"
    mine = result.get("estimate")
    if not mine or result["basis"]["match"] != "exact":
        return
    model = (result["basis"].get("method") or {}).get("model")
    alt_method = {**(method or {}), **({"model": model} if model else {})}
    try:
        other = plan(facility, code, run_type, system, alt_method, None, None,
                     "time" if on_gpu else optimize, steps,
                     None, None, "cpu" if on_gpu else "gpu", None, compare=False)
    except ValueError:
        return
    theirs = other.get("estimate")
    if not theirs or other["basis"]["match"] != "exact":
        return

    def side(r):
        e, lay = r["estimate"], r["layout"]
        return {"layout": f"{lay['ranks_per_node']}x{lay['threads_per_rank']}"
                          + (f" + {lay['gpus']} GPU" if lay.get("gpus") else ""),
                "partition": r["job_spec"]["attributes"].get("queue_name"),
                "value": e["value"], "metric": e["metric"],
                "core_hours_per_unit": e["core_hours_per_unit"],
                "total_wall_s": e["total_wall_s"], "total_core_hours": e["total_core_hours"],
                "record_id": r["basis"]["record_ids"][0]}
    cpu, gpu = (other, result) if on_gpu else (result, other)
    c, g = side(cpu), side(gpu)
    choice = {"cpu": c, "gpu": g, "speedup_gpu": round(c["value"] / g["value"], 2),
              # the GPU run finishes first while its extra queue wait stays below this
              "break_even_wait_fraction": round(1 - g["value"] / c["value"], 3)}
    if c["total_wall_s"] is not None and g["total_wall_s"] is not None:
        save = c["total_wall_s"] - g["total_wall_s"]
        choice["gpu_saves_wall_s"] = round(save, 1)
        choice["why"] = (f"the GPU run finishes first if it waits in the queue less than "
                         f"{_hms(int(max(save, 0)))} longer than the CPU run "
                         f"({choice['break_even_wait_fraction']:.0%} of the CPU run's wall time); "
                         "HOKUSAI's gpu_i has waited hours to a day (monitoring-jobs notes)")
    else:
        choice["why"] = (f"the GPU run finishes first if its extra queue wait stays below "
                         f"{choice['break_even_wait_fraction']:.0%} of the CPU run's wall time; "
                         "pass steps for the times")
    choice["how"] = (f"this plan is for {'gpu' if on_gpu else 'cpu'}; call launch_plan with "
                     f"device=\"{'cpu' if on_gpu else 'gpu'}\" for the other one's signed job_spec")
    result["device_choice"] = choice


def _plan(facility: str, code: str, run_type: str, system: dict, method: dict | None = None,
          build_id: str | None = None, nodes: int | None = None, optimize: str = "cost",
          steps: int | None = None, hfx_memory_mb: int | None = None,
          gpus: int | None = None, device: str | None = None, layout: str | None = None) -> dict:
    if device not in (None, "gpu", "cpu"):
        raise ValueError('device must be "gpu" or "cpu"')
    if run_type not in RUN_TYPES:
        raise ValueError(f"run_type must be one of {', '.join(RUN_TYPES)}")
    if optimize not in ("cost", "time"):
        raise ValueError('optimize must be "cost" or "time"')
    if not isinstance(system, dict) or not isinstance(system.get("atoms"), int):
        raise ValueError('system needs at least {"atoms": <int>}; also give "label" when known')
    if nodes is not None and nodes < 1:
        raise ValueError("nodes must be at least 1")
    if hfx_memory_mb is not None and hfx_memory_mb < 1:
        raise ValueError("hfx_memory_mb is the input's HFX MAX_MEMORY per MPI rank, in MiB")
    if layout is not None:
        if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", str(layout)):
            raise ValueError(f'layout is "<ranks per node>x<threads per rank>", e.g. "16x7": {layout!r}')
        if nodes is None and run_type != "benchmark":
            raise ValueError("layout= needs nodes=: the layout is picked among the records at that node count")
    vals = packs.pack_values(facility, code)
    prefix = code.upper().replace("-", "_")
    launch = vals.get(f"{prefix}_LAUNCH")
    if not isinstance(launch, dict):
        raise ValueError(f"{facility}'s {code} pack values have no {prefix}_LAUNCH template")
    if run_type == "benchmark" and isinstance(vals.get(f"{prefix}_BENCH"), dict):
        return _mlmd_benchmark_plan(facility, code, prefix, vals, build_id, nodes, steps, layout,
                                    gpus, device)
    # device="cpu" on a CPU pack is the default spelled out, so it takes a layout (live-mlmd-1 gap 9)
    if (layout is not None or run_type == "benchmark") and (gpus or device == "gpu"
                                                            or vals.get(f"{prefix}_GPUS_PER_NODE")):
        raise ValueError(f"layout= and run_type=\"benchmark\" are for CPU packs; {facility}'s {code} plan "
                         "takes neither with gpus or device=\"gpu\" (a GPU layout is the measured one)")
    if run_type == "benchmark":
        return _benchmark_plan(facility, code, prefix, vals, build_id, nodes, steps, layout)
    if vals.get(f"{prefix}_GPUS_PER_NODE"):
        if device == "cpu":
            return _cpu_plan(facility, code, prefix, vals, run_type, build_id, nodes, gpus)
        return _gpu_plan(facility, code, prefix, vals, launch, run_type, build_id, nodes, gpus)
    # a CPU pack may also have a measured GPU layout (lammps: MLMD on one GPU, gap 2)
    gpu_cfg = vals.get(f"{prefix}_GPU") if isinstance(vals.get(f"{prefix}_GPU"), dict) else None
    if device == "gpu" and not gpu_cfg:
        raise ValueError(f"{facility}'s {code} pack is a CPU pack (no {prefix}_GPUS_PER_NODE or "
                         f"{prefix}_GPU); drop device")
    if gpus and device != "gpu":
        raise ValueError(f"{facility}'s {code} pack is a CPU pack (no {prefix}_GPUS_PER_NODE); drop gpus"
                         + (' or pass device="gpu"' if gpu_cfg else ""))
    on_gpu = device == "gpu"
    if on_gpu:
        gpus = 1 if gpus is None else gpus
        if gpus != 1:
            raise ValueError(f"{facility}'s {prefix}_GPU plans one GPU per run, as measured; gpus={gpus} "
                             "is not timed (one run per GPU: submit several jobs)")
        if nodes not in (None, 1):
            raise ValueError(f"a {code} GPU run is one GPU on one node; nodes={nodes} is not possible")
        cores, partial = int(gpu_cfg["cores_per_gpu"]), False
        partition, launch = gpu_cfg["partition"], gpu_cfg["launch"]
        build = packs.resolve_build(facility, code, build_id or gpu_cfg.get("build_id"))
    else:
        cores = int(vals[f"{prefix}_CORES_PER_NODE"])
        partial = bool(vals.get(f"{prefix}_PARTIAL_NODE"))
        partition = vals.get(f"{prefix}_PARTITION")
        build = packs.resolve_build(facility, code, build_id)
    exclusive = False         # <CODE>_EXCLUSIVE_FROM_S: a long MLMD leg on a node of its own
    warnings = []

    replaced = records.superseded(facility, "benchmarks")   # G33: corrected records
    every = [r for r in records.query(facility, "benchmarks", {"code": code})
             if r.get("valid") and r["id"] not in replaced
             and (_used(r) <= cores if partial else _used(r) == cores)
             and (partition is None or r["partition"] == partition)
             and (r["method"].get("device") or "cpu") == ("gpu" if on_gpu else "cpu")]
    label = system.get("label")
    newest = lambda g: max(str(r["date"]) for r in g)

    def groups_of(rt: str) -> list[list[dict]]:
        groups: dict[tuple, list[dict]] = {}
        for r in every:
            if r["run_type"] == rt and all(_method_matches(r["method"], k, v)
                                           for k, v in (method or {}).items()):
                groups.setdefault(_method_key(r), []).append(r)
        return list(groups.values())

    def exact_of(groups: list[list[dict]]) -> list[list[dict]]:
        return [g for g in groups if label and _same(g[0]["system"]["label"], label)]

    def distance(g):
        s, key = g[0]["system"], ("electrons" if system.get("electrons") and g[0]["system"].get("electrons")
                                  else "atoms")
        return abs(math.log(s[key] / system[key]))

    groups = groups_of(run_type)
    exact = exact_of(groups)
    timing_run_type = run_type
    if not exact:
        near = [g for g in groups if distance(g) <= math.log(1 + SIMILAR_ATOMS)]
        if not near and run_type in ("geo_opt", "cell_opt"):
            # An optimisation step is one energy+forces (+stress) evaluation
            # restarting from the previous wavefunction, so a single point of
            # the same system and method bounds it from above (HOKUSAI, HSE06
            # UiO-66-conv: 423 s per cell_opt step vs 464 s single point).
            exact = exact_of(groups_of("single_point"))
            if exact:
                timing_run_type = "single_point"
                warnings.append(f"no {run_type} timing for {label}; the per-step time is its "
                                "single_point time (one energy+forces evaluation), which is "
                                "conservative: an optimisation step restarts from the previous "
                                "wavefunction and was 0.91x the single point for HSE06 UiO-66")
    if exact:
        match, group = "exact", max(exact, key=newest)
        if len(exact) > 1:
            warnings.append(f"{len(exact)} method variants of {label} are recorded; used the newest. "
                            "Pass method (functional, cutoff_ry, ...) to choose.")
    else:
        # newest first, so min() breaks a distance tie towards the newest
        group = min(sorted(near, key=newest, reverse=True), key=distance) if near else None
        match = "similar" if group else "none"

    if layout is not None and match != "exact":
        what = (f"only a similar system ({group[0]['system']['label']}) is recorded" if group else
                "nothing of it is recorded")
        raise ValueError(f"layout={layout} picks among the valid recorded layouts of {label or 'this system'} "
                         f"with this method and run type ({run_type}), and {what}. Benchmark it first "
                         '(launch_plan run_type="benchmark"), or omit layout.')

    memory = None
    if group:
        best = _per_node(group, by_cost=partial and optimize == "cost")
        options = _options(best)
        # G7: a hybrid's exchange integrals must fit in each rank's memory
        hfx = _hfx_info(group) if match == "exact" else None
        node_mib = _node_mib(facility, partition) if hfx else None
        if hfx:
            for o in options:
                o["memory"] = _memory_at(hfx, o["nodes"], best[o["nodes"]]["ranks_per_node"], node_mib)
            fit = [o for o in options if o["memory"]["fits"] is not False]
            if nodes is None and fit and len(fit) < len(options):
                skipped = [o["nodes"] for o in options if o["memory"]["fits"] is False]
                warnings.append(f"memory: {skipped} node(s) would not hold this hybrid's exchange "
                                f"integrals ({hfx['eri_total_mib']} MiB in all); chose among the rest")
                options_for_choice = fit
            else:
                options_for_choice = options
        else:
            options_for_choice = options
        picked = None
        if layout is not None:
            lr, lt = (int(x) for x in layout.split("x"))
            at = [r for r in group if r["nodes"] == nodes and (r["ranks_per_node"], r["threads_per_rank"]) == (lr, lt)]
            if not at:
                bad = [r for r in records.query(facility, "benchmarks", {"code": code})
                       if not r.get("valid") and r["run_type"] == timing_run_type
                       and _same(r["system"]["label"], group[0]["system"]["label"])
                       and r["nodes"] == nodes and (r["ranks_per_node"], r["threads_per_rank"]) == (lr, lt)]
                raise ValueError(
                    f"layout {layout} on {nodes} node(s) has no valid record for {group[0]['system']['label']} "
                    f"({timing_run_type}, this method)"
                    + (f" (its record {bad[0]['id']} is marked invalid)" if bad else "")
                    + f". Recorded valid layouts: {_layouts_text(group)}. Pick one of them, or benchmark "
                    "that layout first.")
            picked = min(at, key=lambda r: r["metric"]["value"])
            n = nodes
        elif nodes is not None:
            n = min(best, key=lambda k: (abs(k - nodes), k))
            if n != nodes:
                warnings.append(f"no timing on {nodes} node(s); layout taken from {n} node(s), no estimate")
        elif optimize == "cost":
            n = min(options_for_choice, key=lambda o: (o["core_hours_per_unit"], o["nodes"]))["nodes"]
        else:
            if 1 not in best:
                warnings.append("no 1-node timing, so efficiency is unknown; chose by cost instead")
                n = min(options_for_choice, key=lambda o: (o["core_hours_per_unit"], o["nodes"]))["nodes"]
            else:
                ok = [o for o in options_for_choice
                      if o["efficiency"] is not None and o["efficiency"] >= MIN_EFFICIENCY]
                n = min(ok or options_for_choice, key=lambda o: o["value"])["nodes"]
        chosen = picked or best[n]
        R, T = chosen["ranks_per_node"], chosen["threads_per_rank"]
        nodes = nodes or n
        s = chosen["system"]
        from_sp = timing_run_type != run_type
        basis = {"match": match, "run_type": timing_run_type, "system": s["label"], "atoms": s["atoms"],
                 "method": chosen["method"], "record_ids": [chosen["id"]], "options": options,
                 "why": ((f"layout {layout} at {n} node(s), as asked (layout=)" if picked else
                          f"cheapest layout (fewest core-seconds per unit) at {n} node(s)"
                          if partial and optimize == "cost" else f"fastest layout at {n} node(s)")
                         + f" of the recorded {s['label']} "
                         f"({s['atoms']} atoms, {chosen['method'].get('functional') or chosen['method'].get('model')})"
                         + ("" if match == "exact" else "; a similar system, so the time is rough")
                         + (f"; no {run_type} record, so its single_point time stands in for one "
                            "step (rough, conservative)" if from_sp else ""))}
        if chosen["build_id"] != build["build_id"]:
            warnings.append(f"timing measured with {chosen['build_id']}, plan uses {build['build_id']}"
                            + ("" if str(chosen["version"]) == str(build["version"]) else
                               " (a different version: time may differ)"))
        if hfx:
            m = _memory_at(hfx, nodes, R, node_mib)
            headroom = (m["limit_mib_per_rank"] - hfx["base_mib_per_rank"]
                        if m["limit_mib_per_rank"] else None)
            want = math.ceil(m["eri_per_rank_mib"] * 1.2 / 100) * 100
            memory = {**m, "eri_total_mib": hfx["eri_total_mib"], "record_id": hfx["record_id"],
                      "rough": True,
                      # CP2K's HFX MAX_MEMORY per rank (cp2k_make_input hfx.memory_mb):
                      # the ERIs plus 20 %, never past what the rank can spare
                      "suggested_hfx_memory_mb": (int(min(want, headroom)) if headroom and headroom > 0
                                                  else want)}
            if m["fits"] is False:
                warnings.append(f"memory: at {nodes} node(s) x {R} ranks each rank needs about "
                                f"{m['est_peak_mib_per_rank']} MiB (exchange integrals "
                                f"{m['eri_per_rank_mib']} MiB/rank) but can use about "
                                f"{m['limit_mib_per_rank']} MiB: use more nodes, or expect an "
                                "out-of-memory kill")
            if hfx_memory_mb is not None and m["eri_per_rank_mib"] > hfx_memory_mb:
                warnings.append(f"memory: the exchange integrals need about {m['eri_per_rank_mib']} "
                                f"MiB per rank at this layout but HFX MAX_MEMORY is {hfx_memory_mb}: "
                                "CP2K computes the rest on the fly, so each step costs more than "
                                f"the estimate; set hfx memory_mb to {memory['suggested_hfx_memory_mb']} "
                                "or use more nodes")
            if node_mib is None:
                warnings.append(f"memory: no memory_per_node_gib for partition {partition} in "
                                f"{facility}'s facts, so only the HFX MAX_MEMORY check ran")
        elif group and match == "exact" and chosen["method"].get("hybrid"):
            warnings.append("memory: this hybrid timing has no recorded HFX memory "
                            "(hfx_eri_mib, peak_mib_per_rank), so the memory check was skipped; "
                            "record hybrid runs with cp2k_record_from_run")
        estimate = None
        if nodes == n:
            v = chosen["metric"]["value"]
            used = _used(chosen)
            total = v if run_type == "single_point" else (v * steps if steps else None)
            long_from = vals.get(f"{prefix}_EXCLUSIVE_FROM_S")
            mlmd_leg = (partial and not on_gpu and long_from is not None and chosen["method"].get("model")
                        and run_type != "single_point")
            if mlmd_leg and total is None:
                warnings.append(f"no steps, so the leg's length is unknown: a leg of {_hms(int(float(long_from)))} "
                                "or more asks for its node alone (exclusive_node_use, every core billed); "
                                "pass steps to plan it")
            if mlmd_leg and total is not None and total >= float(long_from):
                exclusive = True
                if not picked:        # the whole node is billed, so the fastest layout is also the cheapest
                    fastest = min((r for r in group if r["nodes"] == n), key=lambda r: r["metric"]["value"])
                    if fastest is not chosen:
                        chosen, R, T = fastest, fastest["ranks_per_node"], fastest["threads_per_rank"]
                        v = chosen["metric"]["value"]
                        total = v * steps
                        basis.update(record_ids=[chosen["id"]], method=chosen["method"],
                                     why=basis["why"].replace("cheapest layout (fewest core-seconds per unit)",
                                                              "fastest layout"))
                used = cores
                warnings.append(
                    f"a long MLMD leg ({_hms(int(total))}, at least {_hms(int(float(long_from)))}) asks for the {partition} node alone (exclusive_node_use) "
                    f"and is billed for all {cores} cores: an MLMD leg sharing a node ran at about half speed "
                    "(cycle D1, 2026-11-29). It may wait longer for an idle node")
            unit_ch = v * n * used / 3600
            if partial and used < cores:
                warnings.append(f"layout {R}x{T} uses {used} of {cores} cores per node: the job is "
                                f"billed for {used}, and the other cores may go to another job")
                if chosen["method"].get("model"):
                    fastest = min(group, key=lambda r: r["metric"]["value"])
                    warnings.append(
                        f"the timing assumes the rest of the node is quiet: an MLMD leg sharing an "
                        f"{partition} node ran at about half speed (cycle D1, 2026-11-29). For a long "
                        "run prefer the fastest layout (optimize=\"time\""
                        + (f": {fastest['ranks_per_node']}x{fastest['threads_per_rank']}, "
                           f"{fastest['metric']['value']:.3g} s/step" if fastest is not chosen else "")
                        + ") or watch steps/h in the log")
            estimate = {"metric": "s_per_step" if from_sp else chosen["metric"]["name"], "value": v,
                        "rough": match != "exact" or from_sp,
                        "core_hours_per_unit": round(unit_ch, 4),
                        "total_wall_s": round(total, 1) if total is not None else None,
                        "total_core_hours": round(total * n * used / 3600, 2) if total is not None else None,
                        "suggested_duration": _duration(total) if total is not None else None}
    else:
        fallback = [r for r in every if r["run_type"] == run_type] or every
        default = f"1x{cores}" if on_gpu else vals.get(f"{prefix}_DEFAULT_LAYOUT")
        default_layout = None
        if not fallback and default:
            R, T = (int(x) for x in str(default).split("x"))
            nodes = nodes or 1
            default_layout = "pack"
        elif not fallback:
            # Nothing recorded at all: a new facility. Refusing here left a guarded
            # harness (G95) no signed spec, so not even the benchmark that fills the
            # records could run (kairo Seva probe). A generic, flagged layout instead.
            T = next(t for t in GENERIC_THREADS if cores % t == 0)
            R, nodes = cores // T, nodes or 1
            default_layout = "generic"
        if default_layout == "pack":
            why = (f"no {code} timing is recorded on {facility}; {R}x{T} is the pack's default layout "
                   + (f"(one GPU and its {cores} cores, {prefix}_GPU)" if on_gpu
                      else f"({prefix}_DEFAULT_LAYOUT)"))
            warnings.append(f"no {code} timing recorded; layout from the pack default, no estimate")
        elif default_layout == "generic":
            why = (f"no {code} timing is recorded on {facility} at all (a new facility?): {R}x{T} on "
                   f"{nodes} node(s) is a generic default ({prefix}_CORES_PER_NODE {cores} split into "
                   f"{T} threads per rank), not a measured layout, and there is no estimate")
            warnings.append(f"NO {code} TIMINGS ON {facility}: generic default layout {R}x{T}, not measured. "
                            f"Use it for a short first job only (the {facility}-{code}-benchmark run that "
                            "fills the records); set attributes.duration short yourself, there is no "
                            "estimate. Plan again once a timing is recorded.")
        else:
            firsts = Counter()
            for g in {_method_key(r) + (r["nodes"],): None for r in fallback}:
                rows = [r for r in fallback if _method_key(r) + (r["nodes"],) == g]
                f = min(rows, key=lambda r: r["metric"]["value"])
                firsts[(f["ranks_per_node"], f["threads_per_rank"])] += 1
            (R, T), wins = firsts.most_common(1)[0]
            nodes = nodes or 1
            common = (f"{R}x{T} is the fastest layout in {wins} of {sum(firsts.values())} "
                      "recorded cases")
            rts = (run_type, "single_point") if run_type in ("geo_opt", "cell_opt") else (run_type,)
            labelled = [r for r in every if label and r["run_type"] in rts
                        and _same(r["system"]["label"], label)]
            if labelled and method:
                wanted = ", ".join(f"{k}={v}" for k, v in method.items())
                recorded = "; ".join(
                    f"{k}: " + ", ".join(sorted({str(r["method"].get(k)) for r in labelled}))
                    for k in method)
                why = (f"{label} is recorded, but not with {wanted}; recorded for {label}: "
                       f"{recorded}. No timing is scaled across methods; {common}")
                if "dispersion" in method:
                    why += f". {DISPERSION_NOTE}"
                warnings.append(f"no timing for {label} with {wanted}; run {facility}-{code}-benchmark "
                                "first if the job is long")
            else:
                why = f"no recorded system like this; {common}"
                if method:
                    pool = [r for r in every if r["run_type"] in rts] or every
                    why += ("; recorded method values: " + "; ".join(
                        f"{k}: " + ", ".join(sorted({str(r["method"].get(k)) for r in pool}))
                        for k in method))
                    if "dispersion" in method:
                        why += f". {DISPERSION_NOTE}"
                warnings.append(f"no timing for a system like this; run {facility}-{code}-benchmark "
                                "first if the job is long")
        basis = {"match": "none", "run_type": None, "record_ids": [], "options": [], "why": why}
        if default_layout:
            basis["default_layout"] = default_layout
        estimate = None

    subs = {k: v for k, v in vals.items() if not isinstance(v, (dict, list))}
    subs.update(R=R, T=T, N=nodes, env_script=build["env_script"])
    job_spec = {**_fill(launch, subs),
                "resources": {"node_count": nodes, "processes_per_node": R, "cpu_cores_per_process": T,
                              **({"gpus": gpus} if on_gpu else {}),
                              **({"exclusive_node_use": True} if exclusive else {})},
                "attributes": {"queue_name": partition} if partition else {}}
    lay = {"nodes": nodes, "ranks_per_node": R, "threads_per_rank": T}
    if on_gpu:
        lay.update(gpus=gpus, device="gpu")
        warnings.append(f"one GPU is billed as {cores} cores; {partition} jobs can wait hours to a day "
                        "in the queue: compare device_choice with the CPU plan before a short run")
    # the binary the job runs, from the pack's <CODE>_EXE (live-mlmd-1 gap 4: the D3 CPU build has only
    # bin/lmp_mpi, and a job script guessed `lmp`); a pack with no such map leaves it to the code's skill
    exe = (vals.get(f"{prefix}_EXE") or {}).get(build["build_id"])
    return {"build": {**{k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
                      **({"executable": exe} if exe else {})},
            "layout": lay, "basis": basis, "job_spec": job_spec, "estimate": estimate, "memory": memory,
            "warnings": warnings, "_gpu_capable": bool(gpu_cfg) and run_type in ("md_step", "single_point")}
