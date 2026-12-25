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
  <CODE>_GPU_MEM_MIB ({run_type: MiB, "*": MiB}) is the GPU memory per GPU a
  run asks for, on a facility that shares GPUs by memory (leapfrog's lfq):
  the plan puts it in attributes.custom_attributes.gpu_mem_mib, so it is
  signed with the rest (a scoring job asks 3 GB and shares a GPU with a
  training run; the agent cannot pick its own).
  A GPU pack may also set <CODE>_CPU, the facility's measured CPU layout
  for the same runs (device="cpu"): one process with threads bound to
  cores, on a node of its own if the facility says so.

run_type "benchmark" plans the layout-scan benchmark job itself (the pack's
bench_job.sh): one exclusive node, <CODE>_CORES_PER_NODE processes of one
core, no launcher (the scripts launch each run), a walltime from the stage
scripts' timeouts and the pack's smoke and scan layouts, and the settings
bench_job.sh reads from the environment. layout="RxT" (with nodes) picks
one of the matched system's valid recorded layouts instead of the best one.

run_type "mc_step" plans a Monte Carlo point (RASPA3: GCMC, a TMMC window, a
fixed-N placement): one process of T threads on one node, no launcher. One
point is one job; `runs` > 1 packs points side by side in one job, only
when the user asks for packing (the default and the advice is one per job). The timing is
seconds per MC step (flat for one box and move set, unlike seconds per cycle),
from the record of the same label and method (force field, "RASPA3 <mode>")
whose production molecules are nearest system["molecules"]; the walltime is
cycles x max(20, molecules) steps x that, capped at <CODE>_MAX_WALL_S with the
cycles that fit in one job.
"""
import math
import re
import shlex
from collections import Counter

from hpc_agent_core import config, submit_guard
from hpc_codes import packs, records

RUN_TYPES = ("aimd_step", "md_step", "single_point", "geo_opt", "cell_opt", "train", "benchmark",
             "mc_step", "eval")      # plan() also takes "finetune", the same as "train"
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
#: mc_step: an MC cycle is max(20, N) MC steps (RASPA's convention); a recorded N
#: further than this factor (in steps per cycle) from the asked one makes the time rough
MC_MIN_STEPS_PER_CYCLE = 20
MC_ROUGH_FACTOR = 2.0
MC_STAGES = {"init": "init", "initialization": "init", "equil": "equil", "equilibration": "equil",
             "prod": "prod", "production": "prod"}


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


# LAMMPS adds D3 with pair_style dispersion/d3, which only a build with the EXTRA-PAIR package has (kairo F4-5)
DISPERSION_LIBS = {"lammps": "EXTRA-PAIR"}


def _executable_info(build: dict, exe: str | None, exe_map: dict, gpu_cfg: dict | None, prefix: str,
                     warnings: list) -> dict:
    """build.executable and why it is that program (kairo N5, live-f4-mlmd-1: the GPU plan named
    the GPU build but ran lammps-cpu-d3/bin/lmp_mpi, and the session told the human it was a bug).
    The registry record is the truth: a build id names a way of running a program, and two ids may
    run the same binary (the HOKUSAI D3 GPU build is the CPU D3 lmp_mpi, which links the CUDA
    libtorch). Such a plan says so, and says what puts the work on the GPU; a pack path outside the
    record's install_path is a warning, since the pack map and the record disagree."""
    if not exe:
        return {}
    info = {"executable": exe}
    inst = (build.get("install_path") or "").rstrip("/")
    if inst and not exe.startswith(inst + "/"):
        warnings.append(f"{prefix}_EXE gives {exe} for {build['build_id']}, outside the build's "
                        f"software_registry install_path {inst}: the pack and the record disagree; "
                        "check the record before a job runs it")
    same = sorted(b for b, e in exe_map.items() if e == exe and b != build["build_id"])
    if same:
        info["shares_executable_with"] = same
        note = (f"the same program as {', '.join(same)} (software_registry install_path {inst or '?'}): "
                "the build id names how it is run, not a separate binary")
        if gpu_cfg:
            gpu_in = gpu_cfg.get("input")
            note += ("; the GPU does the work only when the job's input asks for it"
                     + (f" ({gpu_in})" if gpu_in else ""))
        info["executable_note"] = note
    return info


def _check_dispersion_build(facility, code, method, build) -> None:
    """kairo F4-5 (live-f4-mlmd-1): with method.dispersion set and no build_id, the plan took the default LAMMPS
    build, which has no pair_style dispersion/d3, so its job would stop at the input. A build whose recorded
    variant.libs lack the package is refused, naming the builds that have it. A build without a libs list is
    not judged (nothing recorded)."""
    lib = DISPERSION_LIBS.get(code)
    libs = ((build.get("variant") or {}).get("libs")) if isinstance(build, dict) else None
    if not lib or not _dispersion((method or {}).get("dispersion")) or not isinstance(libs, list) or lib in libs:
        return
    have = [r["build_id"] for r in records.query(facility, "software_registry", {"code": code})
            if not r.get("removed") and lib in ((r.get("variant") or {}).get("libs") or [])]
    raise ValueError(f"method.dispersion={method['dispersion']!r} needs a {code} build with {lib}, and "
                     f"{build['build_id']} has none (its libs: {', '.join(libs)}): pass build_id"
                     + (f" ({', '.join(have)})" if have else "; no recorded build has it"))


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
    worst = round((limit + submit_guard.over_time_s(facility, partition)) * cores / 3600, 2)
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
    # T8c: the scheduler choice is data (hpc_codes/schedulers.py, from the
    # facility's own facts) and travels with the job as BENCH_RUN: how one
    # run starts. bench_mlmd.sh never guesses from `command -v srun` again.
    from hpc_codes import schedulers
    dialect = schedulers.dialect_of(facts=config.load_facts(facility))
    # srun's options mean nothing to mpiexec or ccc_mprun: elsewhere the pack
    # names its own (<CODE>_BENCH mpi_opts / gpu_mpi_opts), or none
    opts = srun_opts if dialect == "slurm" else str(bench.get("gpu_mpi_opts" if on_gpu else "mpi_opts") or "")
    one_run = schedulers.run_ask(dialect, opts=opts)
    env = {"LMP": exe, **({"LMP_ARGS": str(vals[f"{prefix}_RUN_ARGS"])} if vals.get(f"{prefix}_RUN_ARGS") else {}),
           "LAYOUTS": " ".join(layouts), "BENCH_LIMIT_S": str(limit),
           "RUN_TIMEOUT": str(run_timeout), **({"SRUN_OPTS": opts} if dialect == "slurm" else {}),
           "BENCH_SCHED": str(dialect), **({"BENCH_RUN": one_run} if one_run else {}),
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
                         "worst_case_core_hours": round((limit + submit_guard.over_time_s(facility, partition))
                                                        * billed / 3600, 2),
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


def _gpu_partition(facility, prefix, vals, partition) -> tuple[str | None, list[str]]:
    """The partition a GPU plan is signed for: the pack's <CODE>_PARTITION, or partition= when it is one of
    <CODE>_PARTITIONS (kairo live-mace-1 M3: gpu_i, the short-test partition, was unreachable because the
    signed queue_name came only from <CODE>_PARTITION). Also the partition's wall-time limit as a warning."""
    default = vals.get(f"{prefix}_PARTITION")
    if partition is None:
        chosen = default
    else:
        allowed = vals.get(f"{prefix}_PARTITIONS") or ([default] if default else [])
        if partition not in allowed:
            raise ValueError(f"partition {partition!r} is not one of {facility}'s {prefix.lower()} GPU partitions "
                             f"({', '.join(allowed) or 'none'}; {prefix}_PARTITIONS in the pack values)")
        chosen = partition
    warnings = []
    try:
        parts = config.load_facts(facility).get("partitions") or []
    except Exception:
        parts = []
    for p in parts:
        if isinstance(p, dict) and p.get("name") == chosen and p.get("max_wall_time"):
            warnings.append(f"partition {chosen}: at most {p['max_wall_time']} per job"
                            + (f" ({p['use']})" if p.get("use") else ""))
    return chosen, warnings


def _gpu_mem_mib(facility, code, prefix, vals, run_type) -> int | None:
    """<CODE>_GPU_MEM_MIB's GPU memory per GPU for run_type ("*" for the rest), or None when the
    pack sets none (the facility's default applies)."""
    table = vals.get(f"{prefix}_GPU_MEM_MIB")
    if table is None:
        return None
    raw = table.get(run_type, table.get("*")) if isinstance(table, dict) else None
    if raw is None and isinstance(table, dict):
        raise ValueError(f"{facility}'s {code} pack sets {prefix}_GPU_MEM_MIB for {sorted(table)}, not for "
                         f"run_type {run_type!r}: plan one of those, or add it to "
                         f"facilities/{facility}/codes/{code}/values.json")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"{facility}'s {prefix}_GPU_MEM_MIB must map run types to whole MiB > 0, "
                         f"got {table!r}")
    return raw


def _gpu_plan(facility, code, prefix, vals, launch, run_type, build_id, nodes, gpus, partition=None) -> dict:
    """A GPU pack's plan: one process per GPU on one node, no timing needed."""
    per_node, per_gpu = int(vals[f"{prefix}_GPUS_PER_NODE"]), int(vals[f"{prefix}_CORES_PER_GPU"])
    gpus = 1 if gpus is None else gpus
    if not 1 <= gpus <= per_node:
        raise ValueError(f"gpus must be 1 to {per_node} on {facility} ({per_node} GPUs per node, "
                         "one node per job)")
    if nodes not in (None, 1):
        raise ValueError(f"{facility}'s {code} pack runs on one node per job; nodes={nodes} is not possible")
    build = packs.resolve_build(facility, code, build_id)
    partition, part_warnings = _gpu_partition(facility, prefix, vals, partition)
    subs = {k: v for k, v in vals.items() if not isinstance(v, (dict, list))}
    subs.update(R=gpus, T=per_gpu, N=1, G=gpus, env_script=build["env_script"])
    attributes = {"queue_name": partition} if partition else {}
    mem = _gpu_mem_mib(facility, code, prefix, vals, run_type)
    if mem is not None:
        attributes["custom_attributes"] = {"gpu_mem_mib": str(mem)}
    job_spec = {**_fill(launch, subs),
                "resources": {"node_count": 1, "processes_per_node": gpus,
                              "cpu_cores_per_process": per_gpu, "gpus": gpus},
                "attributes": attributes}
    why = (f"{gpus} GPU(s), one process each with {per_gpu} cores (what a GPU is billed as)"
           + (f", {mem} MiB of GPU memory each ({prefix}_GPU_MEM_MIB for {run_type})" if mem is not None else "")
           + "; no timing is recorded for GPU runs, so there is no estimate")
    return {"build": {k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
            "layout": {"nodes": 1, "ranks_per_node": gpus, "threads_per_rank": per_gpu, "gpus": gpus,
                       "distributed": gpus > 1},
            "basis": {"match": "none", "run_type": None, "record_ids": [], "options": [], "why": why},
            "job_spec": job_spec, "estimate": None, "memory": None,
            "warnings": [f"no {run_type} timing on GPUs is recorded: set the walltime yourself; "
                         f"{gpus} GPU(s) are billed as {gpus * per_gpu} cores per hour"] + part_warnings}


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
                        "one run per job: N separate runs cost N whole nodes (packing runs into "
                        "one job only if the user asks)")
    else:
        warnings.append(f"uses {threads} of {per_node} cores; other jobs on the node can slow it")
    return {"build": {k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
            "layout": {"nodes": 1, "ranks_per_node": 1, "threads_per_rank": threads, "gpus": 0,
                       "distributed": False, "device": "cpu"},
            "basis": {"match": "none", "run_type": None, "record_ids": [], "options": [], "why": why},
            "job_spec": job_spec, "estimate": None, "memory": None, "warnings": warnings}


def _mc_cycles(cycles) -> dict | None:
    """cycles as {"init", "equil", "prod"} (RASPA3's three stages; long names too) or one total."""
    if cycles is None:
        return None
    if isinstance(cycles, int) and not isinstance(cycles, bool):
        if cycles < 1:
            raise ValueError("cycles must be at least 1")
        return {"total": cycles}
    if not isinstance(cycles, dict) or not cycles:
        raise ValueError('cycles is {"init": 5000, "equil": 15000, "prod": 60000} (the input\'s '
                         "initialization, equilibration and production cycles) or one total")
    out = {}
    for k, v in cycles.items():
        stage = MC_STAGES.get(str(k).lower())
        if stage is None:
            raise ValueError(f"cycles: unknown stage {k!r}; use init, equil and prod")
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ValueError(f"cycles[{k!r}] must be a whole number of cycles (0 or more): {v!r}")
        out[stage] = out.get(stage, 0) + v
    if not sum(out.values()):
        raise ValueError("cycles add up to 0")
    return out


def _mc_plan(facility, code, prefix, vals, launch, system, method, build_id, nodes, optimize,
             steps, cycles, runs, gpus, device, layout) -> dict:
    """A Monte Carlo point: one process of T threads, on one node, timed in seconds per MC
    step from the nearest recorded loading. `runs` > 1 (points side by side in one job)
    only when the user asked for packing; the default is one point per job."""
    if gpus or device or layout is not None:
        raise ValueError(f'run_type="mc_step" takes no gpus, device or layout: the threads come from '
                         f"{facility}'s {code} records (or {prefix}_DEFAULT_LAYOUT)")
    if nodes not in (None, 1):
        raise ValueError(f"an MC run is one process on one node; nodes={nodes} is not possible "
                         "(several points: one job each)")
    n_mol = system.get("molecules")
    if isinstance(n_mol, bool) or not isinstance(n_mol, (int, float)) or n_mol < 0:
        raise ValueError('run_type="mc_step" needs system["molecules"]: the most molecules the run will '
                         "hold (an adsorption point: the loading you expect; a desorption point or a "
                         "filled box: the filled count; a TMMC window: its upper N; placement: N)")
    cyc = _mc_cycles(cycles)
    if steps is not None and cyc is not None:
        raise ValueError("give cycles (the input's) or steps (MC steps in all), not both")
    if steps is not None and steps < 1:
        raise ValueError("steps must be at least 1")
    runs = 1 if runs is None else runs
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs is how many points run side by side in the job (1 or more)")
    cores = int(vals[f"{prefix}_CORES_PER_NODE"])
    partition = vals.get(f"{prefix}_PARTITION")
    build = packs.resolve_build(facility, code, build_id)
    spc = lambda n: max(MC_MIN_STEPS_PER_CYCLE, float(n))
    label = system.get("label")
    warnings = []
    if code == "raspa" and isinstance(method, dict) and "interface" in method:
        from hpc_codes.raspa import interface_name       # explicit aliases only (kairo F14-2)
        if interface_name(method["interface"]) != method["interface"]:
            warnings.append(f"method interface {method['interface']!r} is recorded as "
                            f"{interface_name(method['interface'])!r}: matched under that name")
            method = {**method, "interface": interface_name(method["interface"])}

    replaced = records.superseded(facility, "benchmarks")
    every = [r for r in records.query(facility, "benchmarks", {"code": code})
             if r.get("valid") and r["id"] not in replaced and r["run_type"] == "mc_step"
             and (partition is None or r["partition"] == partition)]
    exact = [r for r in every if label and _same(r["system"]["label"], label)
             and all(_method_matches(r["method"], k, v) for k, v in (method or {}).items())]
    chosen, estimate, options = None, None, []
    if exact:
        variants = {(r["method"].get("model"), r["method"].get("interface")) for r in exact}
        if len(variants) > 1:
            raise ValueError(f"{label} is recorded with {len(variants)} methods: "
                             + "; ".join(f"model {m!r}, interface {i!r}" for m, i in sorted(variants))
                             + '. Pass method (e.g. {"interface": "RASPA3 gcmc"}) to choose.')
        mol = lambda r: float((r.get("extra") or {}).get("molecules") or 0)
        # nearest by loading itself (below 20 molecules every cycle is 20 steps, so steps
        # per cycle can't tell N=2 from N=15); rough by steps per cycle
        dist = lambda r: abs(math.log((mol(r) + 1) / (n_mol + 1)))
        by_t: dict[int, list[dict]] = {}
        for r in exact:
            by_t.setdefault(r["threads_per_rank"], []).append(r)
        # nearest loading first; a tie goes to the more loaded (slower, safer) record
        near = {t: min(rs, key=lambda r: (dist(r), -mol(r), -r["metric"]["value"]))
                for t, rs in by_t.items()}
        options = [{"layout": f"1x{t}", "value": r["metric"]["value"], "molecules": mol(r),
                    "core_hours_per_unit": round(r["metric"]["value"] * t / 3600, 9),
                    "record_id": r["id"]} for t, r in sorted(near.items())]
        chosen = min(near.values(), key=(lambda r: (r["metric"]["value"] * r["threads_per_rank"],
                                                   r["threads_per_rank"])) if optimize == "cost"
                     else (lambda r: (r["metric"]["value"], r["threads_per_rank"])))
        T = chosen["threads_per_rank"]
        v = chosen["metric"]["value"]
        rough = max(spc(mol(chosen)), spc(n_mol)) / min(spc(mol(chosen)), spc(n_mol)) > MC_ROUGH_FACTOR
        recorded = sorted({mol(r) for r in by_t[T]})
        if rough:
            warnings.append(f"no {label} record near {n_mol:g} molecules at 1x{T} (recorded: "
                            + ", ".join(f"{x:g}" for x in recorded) + f"); the time per MC step of the "
                            f"nearest ({mol(chosen):g}) is used, so the estimate is rough")
        total_steps = steps if steps is not None else (
            round(sum(cyc.values()) * spc(n_mol)) if cyc else None)
        total = v * total_steps if total_steps else None
        estimate = {"metric": "s_per_step", "value": v, "rough": rough,
                    "steps_per_cycle": int(spc(n_mol)), "mc_steps": total_steps,
                    "core_hours_per_unit": round(v * T / 3600, 9),
                    "total_wall_s": round(total, 1) if total is not None else None,
                    "total_core_hours": round(total * runs * T / 3600, 2) if total is not None else None,
                    "suggested_duration": _duration(total) if total is not None else None}
        max_wall = vals.get(f"{prefix}_MAX_WALL_S")
        if total is not None and max_wall:
            want = math.ceil((total * 1.5 + 600) / DURATION_STEP_S) * DURATION_STEP_S
            if want > int(max_wall):
                fit = max(int((int(max_wall) - 600) / 1.5 / v / spc(n_mol)), 0)
                estimate["suggested_duration"] = _hms(int(max_wall))
                estimate["cycles_per_job"] = fit
                stages = (f" ({cyc.get('init', 0)} init + {cyc.get('equil', 0)} equil leave "
                          f"{max(fit - cyc.get('init', 0) - cyc.get('equil', 0), 0)} production)"
                          if cyc and "total" not in cyc else "")
                warnings.append(f"{total / 3600:.1f} h of MC with headroom passes {partition}'s "
                                f"{int(max_wall) // 3600} h limit: the duration is capped there and about "
                                f"{fit} cycles fit in one job{stages}. Continue in a new folder from "
                                "output/restart_*.json (short equilibration, the remaining production) "
                                "and combine the production averages weighted by cycles")
        if total is not None:
            warnings.append(f"the time assumes a quiet node: MC runs sharing a busy {partition} node ran "
                            "up to about 30 % slower per step (UiO-66 water desorption, 2026-11-19)")
        basis = {"match": "exact", "run_type": "mc_step", "system": chosen["system"]["label"],
                 "atoms": chosen["system"]["atoms"], "molecules": mol(chosen),
                 "method": chosen["method"], "record_ids": [chosen["id"]], "options": options,
                 "why": (f"{'cheapest' if optimize == 'cost' else 'fastest'} recorded thread count for "
                         f"{label} ({chosen['method'].get('interface')}): 1x{T}, "
                         f"{v * 1000:.3g} ms per MC step at {mol(chosen):g} molecules (the record "
                         f"nearest {n_mol:g}); a cycle is max(20, N) MC steps")}
        if chosen["build_id"] != build["build_id"]:
            warnings.append(f"timing measured with {chosen['build_id']}, plan uses {build['build_id']}")
        if cyc is None and steps is None:
            warnings.append("no cycles given, so no total: pass cycles={init, equil, prod}")
    else:
        default = str(vals.get(f"{prefix}_DEFAULT_LAYOUT") or "1x1")
        T = int(default.split("x")[1])
        known = sorted({f"{r['system']['label']} ({r['method'].get('interface')})" for r in every})
        why = (f"no mc_step timing of {label or 'this system'}"
               + (f" with {', '.join(f'{k}={v}' for k, v in method.items())}" if method else "")
               + f" on {facility}; 1x{T} is the pack's default ({prefix}_DEFAULT_LAYOUT). Recorded: "
               + (", ".join(known) or "none"))
        warnings.append(f"no timing for {label or 'this system'}: no estimate. Time a short run first "
                        "(a few thousand cycles at the expected loading), record it with "
                        "raspa_bench_records, then plan again")
        basis = {"match": "none", "run_type": None, "record_ids": [], "options": [], "why": why,
                 "default_layout": "pack"}
    if runs * T > cores:
        raise ValueError(f"{runs} runs x {T} threads = {runs * T} cores, more than one {partition} node "
                         f"has ({cores}): at most {cores // T} runs per job; split the batch")
    if runs > 1:
        warnings.append(f"{runs} runs side by side in one job: only if the user asked for packing "
                        "(the default is one point per job); give the largest molecules of the batch; "
                        "the executable runs raspa3 in each folder in the background, then waits")
    subs = {k: v for k, v in vals.items() if not isinstance(v, (dict, list))}
    subs.update(R=1, T=T, N=1, RUNS=runs, env_script=build["env_script"])
    job_spec = {**_fill(launch, subs),
                "resources": {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": runs * T},
                "attributes": {"queue_name": partition} if partition else {}}
    return {"build": {k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
            "layout": {"nodes": 1, "ranks_per_node": 1, "threads_per_rank": T, "runs": runs,
                       "cores": runs * T},
            "basis": basis, "job_spec": job_spec, "estimate": estimate, "memory": None,
            "warnings": warnings}


def plan(facility: str, code: str, run_type: str, system: dict, method: dict | None = None,
         build_id: str | None = None, nodes: int | None = None, optimize: str = "cost",
         steps: int | None = None, hfx_memory_mb: int | None = None,
         gpus: int | None = None, device: str | None = None, layout: str | None = None,
         cycles: int | dict | None = None, runs: int | None = None, compare: bool = True,
         partition: str | None = None) -> dict:
    """See launch_plan. `compare` (internal): for a CPU pack with a measured
    <CODE>_GPU, also plan the other device and add `device_choice`."""
    if run_type == "eval" and not packs.pack_values(facility, code).get(f"{code.upper().replace('-', '_')}"
                                                                       "_GPUS_PER_NODE"):
        raise ValueError(f'run_type="eval" scores an MLIP model on labelled frames (a GPU pack such as mace, '
                         f"on GPU or device=\"cpu\"); {facility}'s {code} pack is not one")
    if run_type == "finetune":         # the loop's word for a MACE training run
        run_type = "train"
    if run_type == "train" and packs.pack_values(facility, code).get(f"{code.upper().replace('-', '_')}"
                                                                    "_GPUS_PER_NODE"):
        ta = system.get("train_atoms") if isinstance(system, dict) else None
        if ta is not None and (isinstance(ta, bool) or not isinstance(ta, int) or ta < 1):
            raise ValueError("system.train_atoms is the atoms per epoch: every head's training frames, "
                             f"replay included, a whole number > 0: {ta!r}")
    result = _plan(facility, code, run_type, system, method, build_id, nodes, optimize, steps,
                   hfx_memory_mb, gpus, device, layout, cycles, runs, partition)
    if run_type == "eval":
        _eval_estimate(result, facility, code, system, steps)
    elif run_type == "train" and result["basis"].get("match") == "none" and "job_spec" in result \
            and packs.pack_values(facility, code).get(f"{code.upper().replace('-', '_')}_GPUS_PER_NODE"):
        _train_estimate(result, facility, code, system, steps)
    if compare and result.get("_gpu_capable"):
        _add_device_choice(result, facility, code, run_type, system, method, steps, optimize)
    result.pop("_gpu_capable", None)
    if code in PAIR_STYLE_CODES:
        result["pair_style"] = pair_style(facility)
    return result


#: codes whose plan says how MACE runs in this facility's LAMMPS (the export and the MD input follow it)
PAIR_STYLE_CODES = ("lammps", "mace")


def pair_style(facility: str) -> str | None:
    """The facility's lammps pack LAMMPS_PAIR_STYLE ("metatomic" or "mliap"); None without a lammps pack."""
    try:
        style = packs.pack_values(facility, "lammps").get("LAMMPS_PAIR_STYLE")
    except ValueError:
        return None
    return style if isinstance(style, str) and style else None


def _eval_estimate(result: dict, facility: str, code: str, system: dict, steps: int | None) -> None:
    """run_type "eval" (kairo F10-6): one job scores MLIP models on labelled frames (the pack's predict.py);
    `steps` is its energy+forces calls, frames x models. Timed from the MLIP single_point records on the
    plan's device, partition and threads per process: wall_s per call, and extra.first_step_s the job's
    start-up and model loads. Total = first_step_s + steps x wall_s; the same system label, else the nearest
    atom count with wall_s scaled by atoms (rough). The job spec (and its signature) is the plan's own."""
    lay, spec = result["layout"], result["job_spec"]
    res, attrs = spec.get("resources") or {}, spec.get("attributes") or {}
    device = "gpu" if lay.get("gpus") else "cpu"
    partition, threads = attrs.get("queue_name"), lay["threads_per_rank"]
    replaced = records.superseded(facility, "benchmarks")
    rows = [r for r in records.query(facility, "benchmarks", {"code": code})
            if r.get("valid") and r["id"] not in replaced and r["run_type"] == "single_point"
            and r["method"].get("model") and (r["method"].get("device") or "cpu") == device
            and r["partition"] == partition and r["nodes"] == 1 and r["threads_per_rank"] == threads
            and (r.get("gpus") or 0) == (lay.get("gpus") or 0)]
    billed = res.get("processes_per_node", 1) * res.get("cpu_cores_per_process", threads)
    if res.get("exclusive_node_use"):
        cpu = packs.pack_values(facility, code).get(f"{code.upper().replace('-', '_')}_CPU") or {}
        billed = int(cpu.get("cores_per_node") or billed)
    where = f"{device} in {partition} at {threads} threads"
    layout_why = str(result["basis"].get("why") or "").split("; no timing")[0]
    result["warnings"] = [w for w in result["warnings"] if not w.startswith("no eval timing")]
    if not rows:
        result["warnings"].insert(0, f"no MLIP single_point timing is recorded {where}: set the walltime "
                                     f"yourself (billed as {billed} cores per hour), and record this eval's "
                                     "timing afterwards (records_append)")
        return
    label, atoms = system.get("label"), system["atoms"]
    same = [r for r in rows if label and r["system"]["label"] == label]
    r = max(same, key=lambda x: str(x["date"])) if same else \
        min(rows, key=lambda x: (abs(x["system"]["atoms"] - atoms), str(x["date"])))
    per = r["metric"]["value"] * (1.0 if same else atoms / r["system"]["atoms"])
    start = float((r.get("extra") or {}).get("first_step_s") or 0.0)
    total = start + steps * per if steps else None
    result["basis"] = {"match": "exact" if same else "similar", "run_type": "single_point",
                       "system": r["system"]["label"], "atoms": r["system"]["atoms"], "record_ids": [r["id"]],
                       "options": [], "why": (f"{layout_why}; eval timed by {r['id']} ({where}, billed "
                                              f"{billed} cores): {per:.3g} s per energy+forces "
                                              f"call, {start:.3g} s start-up and model loads"
                                              + ("" if same else f"; wall_s scaled by atoms {atoms}/"
                                                                 f"{r['system']['atoms']}"))}
    result["estimate"] = {"metric": "wall_s", "value": round(per, 4), "rough": not same,
                          "core_hours_per_unit": round(per * billed / 3600, 4),
                          "total_wall_s": round(total, 1) if total is not None else None,
                          "total_core_hours": round(total * billed / 3600, 2) if total is not None else None,
                          "suggested_duration": _duration(total) if total is not None else None}
    if not steps:
        result["warnings"].insert(0, "eval: pass steps (frames x models) for the job's length")


def _train_estimate(result: dict, facility: str, code: str, system: dict, epochs: int | None) -> None:
    """run_type "train" (L7-5): an MLIP fine-tune, timed from the train records mlip_record_from_run wrote
    on the plan's device, partition (so its GPU model), GPUs and threads per process. s_per_epoch scales
    with the atoms per epoch (system.train_atoms against the record's extra.train_atoms; every head's
    training frames, replay included); total = epochs (`steps`) x that. A record of runs sharing the node
    (extra.concurrent_runs > 1) times a slower run and is not used; nor is one without train_atoms.
    The nearest atoms per epoch wins (the same label first, then the newest); another label, or atoms per
    epoch beyond +-30 % of the record's, makes the time rough (basis.match "similar"). With
    <CODE>_MAX_WALL_S the duration is capped there and estimate.epochs_per_job says what fits."""
    lay, spec = result["layout"], result["job_spec"]
    res, attrs = spec.get("resources") or {}, spec.get("attributes") or {}
    device = "gpu" if lay.get("gpus") else "cpu"
    partition, threads = attrs.get("queue_name"), lay["threads_per_rank"]
    prefix = code.upper().replace("-", "_")
    vals = packs.pack_values(facility, code)
    replaced = records.superseded(facility, "benchmarks")
    found = [r for r in records.query(facility, "benchmarks", {"code": code})
             if r.get("valid") and r["id"] not in replaced and r["run_type"] == "train"
             and (r["method"].get("device") or "cpu") == device and r["partition"] == partition
             and r["nodes"] == 1 and r["threads_per_rank"] == threads
             and (r.get("gpus") or 0) == (lay.get("gpus") or 0)]
    rows = [r for r in found if (r.get("extra") or {}).get("train_atoms")
            and int((r.get("extra") or {}).get("concurrent_runs") or 1) == 1]
    billed = res.get("processes_per_node", 1) * res.get("cpu_cores_per_process", threads)
    if res.get("exclusive_node_use"):
        billed = int((vals.get(f"{prefix}_CPU") or {}).get("cores_per_node") or billed)
    where = (f"{device} in {partition} at {threads} threads"
             + (f", {lay['gpus']} GPU(s)" if lay.get("gpus") else ""))
    layout_why = str(result["basis"].get("why") or "").split("; no timing")[0]
    result["warnings"] = [w for w in result["warnings"] if not w.startswith("no train timing")]
    if not rows:
        skipped = (f" ({len(found) - len(rows)} train record(s) here lack extra.train_atoms or ran "
                   "beside other runs)" if found else "")
        result["warnings"].insert(0, f"no train timing is recorded {where}{skipped}: set the walltime "
                                     f"yourself (billed as {billed} cores per hour); a 2-epoch copy of the run "
                                     "gives s/epoch: record it with mlip_record_from_run(train_atoms=...)")
        return
    ta = system.get("train_atoms")
    if not ta:
        result["warnings"].insert(0, "train: pass system.train_atoms (atoms per epoch, every head's training "
                                     "frames, replay included) to time the run from the train records "
                                     + ", ".join(r["id"] for r in rows[:3]))
        return
    label = system.get("label")
    same = [r for r in rows if label and r["system"]["label"] == label]
    pool = same or rows
    best = min(abs(math.log(ta / r["extra"]["train_atoms"])) for r in pool)
    r = max((x for x in pool if abs(math.log(ta / x["extra"]["train_atoms"])) == best),
            key=lambda x: str(x["date"]))
    ratio = ta / r["extra"]["train_atoms"]
    rough = not same or abs(ratio - 1) > SIMILAR_ATOMS
    per = r["metric"]["value"] * ratio
    total = per * epochs if epochs else None
    estimate = {"metric": "s_per_epoch", "value": round(per, 2), "rough": rough, "epochs": epochs,
                "core_hours_per_unit": round(per * billed / 3600, 4),
                "total_wall_s": round(total, 1) if total is not None else None,
                "total_core_hours": round(total * billed / 3600, 2) if total is not None else None,
                "suggested_duration": _duration(total) if total is not None else None}
    if rough:
        result["warnings"].insert(0, "train: the timing is rough: "
                                     + ("no train record of this label; " if not same else "")
                                     + f"atoms per epoch {ta} vs the record's {r['extra']['train_atoms']} "
                                       f"(x{ratio:.2f}); s/epoch is scaled linearly (round 2 -> 3 on CPU: "
                                       "about 6 % low)")
    result["basis"] = {"match": "similar" if rough else "exact", "run_type": "train",
                       "system": r["system"]["label"], "atoms": r["system"]["atoms"],
                       "train_atoms": r["extra"]["train_atoms"], "record_ids": [r["id"]], "options": [],
                       "why": (f"{layout_why}; training timed by {r['id']} ({where}, {r.get('node_type')}, "
                               f"billed {billed} cores): {r['metric']['value']:.4g} s/epoch at "
                               f"{r['extra']['train_atoms']} atoms per epoch, scaled to {ta} "
                               f"(x{ratio:.3g}): {per:.4g} s/epoch")}
    result["estimate"] = estimate
    max_wall = vals.get(f"{prefix}_MAX_WALL_S")
    if total is not None and max_wall:
        want = math.ceil((total * 1.5 + 600) / DURATION_STEP_S) * DURATION_STEP_S
        if want > int(max_wall):
            fit = max(int((int(max_wall) - 600) / 1.5 / per), 0)
            estimate["suggested_duration"] = _hms(int(max_wall))
            estimate["epochs_per_job"] = fit
            result["warnings"].insert(0, f"{epochs} epochs ({total / 3600:.1f} h, {total * 1.5 / 3600 + 1 / 6:.1f} h "
                                         f"with headroom) pass the {int(max_wall) / 3600:g} h job limit "
                                         f"({prefix}_MAX_WALL_S): about {fit} epochs fit in one job; continue "
                                         "from the checkpoint in a second leg (restart_latest), or train fewer "
                                         "epochs")
    if not epochs:
        result["warnings"].insert(0, "train: pass steps (the epochs, max_num_epochs) for the job's length")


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
          gpus: int | None = None, device: str | None = None, layout: str | None = None,
          cycles: int | dict | None = None, runs: int | None = None,
          partition: str | None = None) -> dict:
    if run_type != "mc_step" and (cycles is not None or runs is not None):
        raise ValueError('cycles and runs are for run_type="mc_step" (a Monte Carlo point); '
                         "an MD or optimisation run takes steps")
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
    if run_type == "mc_step":
        return _mc_plan(facility, code, prefix, vals, launch, system, method, build_id, nodes,
                        optimize, steps, cycles, runs, gpus, device, layout)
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
    if partition is not None and (device == "cpu" or not vals.get(f"{prefix}_GPUS_PER_NODE")):
        raise ValueError("partition= picks among a GPU pack's GPU partitions; a CPU plan's partition is the "
                         "pack's own")
    if vals.get(f"{prefix}_GPUS_PER_NODE"):
        if device == "cpu":
            return _cpu_plan(facility, code, prefix, vals, run_type, build_id, nodes, gpus)
        return _gpu_plan(facility, code, prefix, vals, launch, run_type, build_id, nodes, gpus, partition)
    # a CPU pack may also have a measured GPU layout (lammps: MLMD on one GPU, gap 2)
    gpu_cfg = vals.get(f"{prefix}_GPU") if isinstance(vals.get(f"{prefix}_GPU"), dict) else None
    # a pack whose runs live on its GPU partition (<CODE>_PARTITION is <CODE>_GPU's) plans the GPU run by
    # default: a CPU plan there would hold a GPU node without asking for its GPU
    if device is None and gpu_cfg and gpu_cfg.get("partition") == vals.get(f"{prefix}_PARTITION"):
        device = "gpu"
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
    _check_dispersion_build(facility, code, method, build)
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
                    "(cycle D1, 2026-11-29). It may wait longer for an idle node. One leg per job: "
                    "each separate leg is billed for its whole node")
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
    # <CODE>_RUN_ARGS: switches the binary needs on every run (e.g. KOKKOS's), after the executable, before -in
    run_args = vals.get(f"{prefix}_RUN_ARGS")
    if run_args:
        job_spec["arguments"] = shlex.split(str(run_args))
    lay = {"nodes": nodes, "ranks_per_node": R, "threads_per_rank": T}
    if on_gpu:
        lay.update(gpus=gpus, device="gpu")
        warnings.append(f"one GPU is billed as {cores} cores; {partition} jobs can wait hours to a day "
                        "in the queue: compare device_choice with the CPU plan before a short run")
    # the binary the job runs, from the pack's <CODE>_EXE (live-mlmd-1 gap 4: the D3 CPU build has only
    # bin/lmp_mpi, and a job script guessed `lmp`); a pack with no such map leaves it to the code's skill
    exe_map = vals.get(f"{prefix}_EXE") or {}
    exe = exe_map.get(build["build_id"])
    exe_info = _executable_info(build, exe, exe_map, gpu_cfg if on_gpu else None, prefix, warnings)
    return {"build": {**{k: build.get(k) for k in ("build_id", "version", "env_script", "data_dir")},
                      **exe_info},
            "layout": lay, "basis": basis, "job_spec": job_spec, "estimate": estimate, "memory": memory,
            "warnings": warnings, "_gpu_capable": bool(gpu_cfg) and run_type in ("md_step", "single_point")}
