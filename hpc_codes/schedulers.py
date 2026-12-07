"""Scheduler dialects as data (machine-prep T8c).

Which scheduler a job sits on is a facility fact — the scoring machine's own
probe (`machine_probe`'s `scheduler.on_node`) or the score's bundled facts
(`scheduler` field in its data/<slug>_config.json) — and never a guess from
`command -v srun` or a `$SLURM_JOB_ID` sniff inside a template. This table
names, per dialect: the job id variable those facts imply, how one run inside
the job starts, and the run-folder expressions the bench/layout scripts
render. The scheduler backends (`hpc_agent_core/compute/*`) and the
Slurm/PBS/GridEngine/PJM submit paths stay untouched: this is only the
job-script vocabulary the code packs fill in.

The `slurm` row's strings reproduce baseline hpc-rookery@2652ecb's operative
bench/layout lines exactly (regression check
`scheduler_choice_is_data_and_slurm_matches_baseline.py` pins them), so a
Slurm facility keeps the paths it had before T5's fallbacks were added.
"none/local" is the LocalBackend arm: `BENCH_RUN_ID` names the run folders and
no scheduler launcher runs anything.

Lookup is data all the way down. This module never runs a command, never
submits, and never installs anything.
"""
from __future__ import annotations

import re

#: one row per scheduler dialect. The string fields are what the rendered
#: bench/layout script reads; they are never computed from a live guess:
#:   job_id_var  the variable the scheduler exports in the job
#:   id_setup    the one line that gives the job script its RUN_ID (baseline
#:               operand text for slurm)
#:   run_dir     the runs/<id> path expression (build_tmpl.sh's STAGEDIR, S2)
#:   job_path    the same id without a guard (log line, summary glob)
#:   dry_id      how dryrun.sh's fake job id is exported (so the stages write
#:               the runs/ folder the dry run expects)
#:   run_ask     how one run starts inside the job: a launcher template whose
#:               {OPTS} is the score's option line and {R}/{T} are the
#:               layout's ranks and threads ("" = run the binary itself)
#:   node_opt    the launcher's multi-node flags in run_layouts.sh (optional;
#:               elsewhere CP2K_BENCH_LAUNCH uses {N} and {RPN} itself)
SCHEDULERS: dict = {
    "slurm": {
        "job_id_var": "SLURM_JOB_ID",
        "id_setup": "RUN_ID=${SLURM_JOB_ID:?run inside the Slurm job}",
        "run_dir": "${SLURM_JOB_ID:?run inside the Slurm job}",
        "job_path": "${SLURM_JOB_ID}",
        "dry_id": "SLURM_JOB_ID=${ID}",
        "run_ask": "srun {OPTS} --ntasks={R} --cpus-per-task={T}",
        "node_opt": "--nodes=${BENCH_NODES} --ntasks-per-node=$(( R / BENCH_NODES ))",
        "facts_names": ("slurm", "sbatch", "slurm job"),
    },
    "pbs": {
        "job_id_var": "PBS_JOBID",
        "id_setup": "RUN_ID=${PBS_JOBID:?run inside the PBS job}",
        "run_dir": "${PBS_JOBID:?run inside the PBS job}",
        "job_path": "${PBS_JOBID}",
        "dry_id": "PBS_JOBID=${ID}",
        "run_ask": "mpiexec {OPTS} -n {R}",
        "facts_names": ("pbs", "pbs professional", "qsub", "altair", "altair pbs"),
    },
    "gridengine": {
        "job_id_var": "JOB_ID",
        "id_setup": "RUN_ID=${JOB_ID:?run inside the Grid Engine job}",
        "run_dir": "${JOB_ID:?run inside the Grid Engine job}",
        "job_path": "${JOB_ID}",
        "dry_id": "JOB_ID=${ID}",
        "run_ask": "mpiexec {OPTS} -n {R}",
        "facts_names": ("gridengine", "grid engine", "sge", "oge"),
    },
    "pjm": {
        "job_id_var": "PJM_JOBID",
        "id_setup": "RUN_ID=${PJM_JOBID:?run inside the PJM job}",
        "run_dir": "${PJM_JOBID:?run inside the PJM job}",
        "job_path": "${PJM_JOBID}",
        "dry_id": "PJM_JOBID=${ID}",
        "run_ask": "mpiexec {OPTS} -n {R}",
        "facts_names": ("pjm", "pjsub", "fujitsu pjm"),
    },
    "bridge": {
        "job_id_var": "BRIDGE_JOBID",
        "id_setup": "RUN_ID=${BRIDGE_JOBID:?run inside the Bridge job}",
        "run_dir": "${BRIDGE_JOBID:?run inside the Bridge job}",
        "job_path": "${BRIDGE_JOBID}",
        "dry_id": "BRIDGE_JOBID=${ID}",
        "run_ask": "ccc_mprun {OPTS} -n {R}",
        "facts_names": ("bridge", "ccc_msub", "tgcc bridge", "msub"),
    },
    "none/local": {
        "job_id_var": "BENCH_RUN_ID",
        "id_setup": 'RUN_ID=${BENCH_RUN_ID:-local-$(date +%s)}',
        "run_dir": "${BENCH_RUN_ID:-local-$(date +%s)}",
        "job_path": "${BENCH_RUN_ID}",
        "dry_id": "BENCH_RUN_ID=${ID}",
        "run_ask": "",
        "facts_names": ("none/local", "local", "none"),
    },
}

#: machine_probe's `scheduler.on_node` values in one place
ON_NODE_TO_DIALECT = {
    "slurm": "slurm", "pbs": "pbs", "gridengine": "gridengine", "sge": "gridengine",
    "pjm": "pjm", "bridge": "bridge",
    "none/local": "none/local", "local": "none/local",
}


class UnknownScheduler(ValueError):
    """The facts named a scheduler this table has no row for."""


def names(dialect: str) -> dict:
    """One row of SCHEDULERS; the row, never a code branch."""
    try:
        return SCHEDULERS[dialect]
    except KeyError:
        raise UnknownScheduler(
            f"unknown scheduler dialect {dialect!r}; the rows are "
            f"{', '.join(SCHEDULERS)} (add one here first, with the score's own job id variable)"
        ) from None


def run_ask(dialect: str, opts: str = "") -> str:
    """How one run starts inside a job on this dialect: the row's launcher
    template with `opts` (the score's own option line, e.g. --mpi=pmix
    --cpu-bind=cores) in place of {OPTS}. {R}/{T} stay for the bench script's
    per-layout numbers. The no-scheduler row returns "": run the binary.
    """
    ask = names(dialect)["run_ask"]
    if not ask:
        return ""
    ask = ask.replace("{OPTS}", " ".join(str(opts or "").split()))
    return " ".join(ask.split())


def tokens(dialect: str) -> dict:
    """The [[SCHED_*]] tokens the bench/layout templates carry, filled from
    this row (baseline slurm operands for slurm)."""
    row = names(dialect)
    return {"SCHED_ID_SETUP": row["id_setup"], "SCHED_RUN_DIR": row["run_dir"],
            "SCHED_RUN_REF": row["job_path"], "SCHED_DRY_ID": row["dry_id"],
            "SCHED_NODE_OPT": row.get("node_opt", "")}


def render(text: str, dialect: str, overrides: dict | None = None) -> str:
    """A script template filled for one dialect: every [[SCHED_*]] token, and
    no #SBATCH header where the scheduler is not Slurm. `overrides` (the pack
    values) may pin a token, e.g. a facility's own job id variable."""
    for key, value in tokens(dialect).items():
        own = (overrides or {}).get(key)
        if isinstance(own, str) and own and not own.startswith("{{"):
            value = own
        text = text.replace(f"[[{key}]]", value)
    if dialect != "slurm":
        text = "".join(line for line in text.splitlines(keepends=True)
                       if not line.startswith(("#SBATCH", "#------ slurm option")))
    return text


def _norm(text: str) -> str:
    return " ".join(str(text).split()).strip().lower()


def dialect_of(facts: dict | str | None = None, machine: dict | None = None) -> str:
    """The scheduler dialect of this machine, from its facts as data.

    `machine`: machine_probe's facts of the node the script runs on (its
    `scheduler.on_node` is what meets the job launcher, so it wins). `facts`:
    the facility's bundled facts (`scheduler` field: a name like "slurm" or a
    block whose `type`/`submit` names the dialect). Only facts that say
    "none" or "local" give "none/local": missing, malformed or unknown facts
    raise UnknownScheduler, so a scheduled job never loses its launcher.
    """
    on_node = ((machine or {}).get("scheduler") or {}).get("on_node")
    if on_node is not None:
        d = ON_NODE_TO_DIALECT.get(_norm(on_node))
        if d:
            return d
        raise UnknownScheduler(
            f"machine_probe's scheduler.on_node is {on_node!r}, which SCHEDULERS has no row for")
    if isinstance(facts, str):
        facts = {"scheduler": facts}
    block = (facts or {}).get("scheduler")
    if block is None and facts:
        # a dual-scheduler facility (cell2026) names its default as data too
        dflt = facts.get("default_scheduler")
        if dflt is None and isinstance(facts.get("schedulers"), list) and facts["schedulers"]:
            first = facts["schedulers"][0]
            dflt = (first.get("name") or first.get("type")) if isinstance(first, dict) else first
        block = dflt
    if isinstance(block, dict):
        block = " ".join(str(block.get(k) or "") for k in ("type", "submit", "submission", "name"))
    if not isinstance(block, str) or not block.strip():
        raise UnknownScheduler(
            f"the facts name no scheduler ({block!r}): set \"scheduler\" in the facility's data facts "
            "(\"none\" for a machine without one)")
    text = _norm(block)
    if text in SCHEDULERS["none/local"]["facts_names"]:
        return "none/local"
    if "bridge" in text and "slurm" in text:   # "TGCC Bridge over Slurm": the interface wins
        return "bridge"
    # whole words only; the longest matching alias wins, so "Altair Grid Engine"
    # is gridengine even though "altair" also names PBS
    hit = max(((len(alias), dialect) for dialect, row in SCHEDULERS.items() if dialect != "none/local"
               for alias in row["facts_names"]
               if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", text)),
              default=None, key=lambda pair: pair[0])
    if hit:
        return hit[1]
    raise UnknownScheduler(
        f"the facility facts name scheduler {block!r}, which SCHEDULERS has no row for; "
        f"add its alias to this table (rows: {', '.join(SCHEDULERS)})"
    )
