"""Black-hole node check (TG-AL29c).

A black-hole node ends every job sent to it almost at once and the scheduler
still reports most of them COMPLETED. On HOKUSAI, bwmpc232 ended 50 block D
CP2K label jobs of run 2026-11-16-4dae in under 1 s each (12-07/12-08); the
Slurm states looked fine and the loss was found only by counting label.out
files. Per job nothing looks wrong, so the check works on a set of jobs:
several ended jobs on one node, each with near-zero elapsed time.

Pure functions over `Job` objects whose `status.meta_data` has `nodes` and
`elapsed` (what the Slurm backends already return). get_job_statuses and
campaign_status call `flag_black_hole_nodes` on their results; nothing here
talks to the cluster.

Thresholds (documented defaults, overridable per facility in its facts file
under `job_checks`):

- `black_hole_max_elapsed_s` (default 5): an ended job counts as "short" when
  its elapsed time is at most this. sacct rounds to whole seconds and the
  bwmpc232 jobs read 00:00:00-00:00:01; any job that does real work on an HPC
  node (module loads, MPI start-up, reading its input) outlives 5 s, and the
  shortest real label job in the 4dae run took minutes.
- `black_hole_min_jobs` (default 3): a node is flagged when at least this many
  short ended jobs ran on it. One or two short jobs can be an honest quick
  failure; three on one node is a pattern worth a look.
"""
from __future__ import annotations

import re

from hpc_agent_core.models import Job, JobState

BLACK_HOLE_MAX_ELAPSED_S = 5.0
BLACK_HOLE_MIN_JOBS = 3

#: States a black-hole node produces: the job "ran" and ended. CANCELED is
#: left out (a job cancelled while pending has zero elapsed and no node).
_ENDED = (JobState.COMPLETED, JobState.FAILED)
#: sacct/squeue NodeList values that name no node.
_NO_NODE = {"", "none", "none assigned", "(null)", "n/a"}
_ELAPSED = re.compile(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$")


def elapsed_seconds(text) -> float | None:
    """Seconds in a scheduler elapsed string: [D-]HH:MM:SS, MM:SS(.fff) or
    plain seconds. None when it cannot be read."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip()
    try:
        return float(s)
    except ValueError:
        pass
    m = _ELAPSED.match(s)
    if not m:
        return None
    d, h, mi, sec = m.groups()
    return int(d or 0) * 86400 + int(h or 0) * 3600 + int(mi) * 60 + float(sec)


def thresholds(facility: str | None) -> tuple[float, int]:
    """(max_elapsed_s, min_jobs) for a facility: its facts' `job_checks`
    entries when set, else the documented defaults above."""
    max_s, min_n = BLACK_HOLE_MAX_ELAPSED_S, BLACK_HOLE_MIN_JOBS
    if facility:
        try:
            from hpc_agent_core import config
            jc = config.load_facts(facility).get("job_checks") or {}
            max_s = float(jc.get("black_hole_max_elapsed_s", max_s))
            min_n = int(jc.get("black_hole_min_jobs", min_n))
        except Exception:  # no facts file (private facility, test double): defaults
            pass
    return max_s, min_n


def _short_on_node(job: Job, max_s: float) -> str | None:
    st = job.status
    if st is None or st.state not in _ENDED:
        return None
    meta = st.meta_data or {}
    node = str(meta.get("nodes") or "").strip()
    if node.lower() in _NO_NODE:
        return None
    secs = elapsed_seconds(meta.get("elapsed"))
    if secs is None or secs > max_s:
        return None
    return node


def black_hole_nodes(jobs: list[Job], max_elapsed_s: float = BLACK_HOLE_MAX_ELAPSED_S,
                     min_jobs: int = BLACK_HOLE_MIN_JOBS, list_ids: int = 20) -> list[dict]:
    """Nodes on which at least `min_jobs` jobs ended (COMPLETED or FAILED)
    within `max_elapsed_s` seconds. One dict per node, most jobs first:
    {node, job_ids, states: {state: n}, ended_on_node, warning}. A multi-node
    job's node list counts as one key as Slurm prints it."""
    short: dict[str, list[Job]] = {}
    ended: dict[str, int] = {}
    for j in jobs:
        meta = (j.status.meta_data or {}) if j.status else {}
        if j.status and j.status.state in _ENDED:
            node = str(meta.get("nodes") or "").strip()
            if node.lower() not in _NO_NODE:
                ended[node] = ended.get(node, 0) + 1
        node = _short_on_node(j, max_elapsed_s)
        if node is not None:
            short.setdefault(node, []).append(j)
    flagged = {n: js for n, js in short.items() if len(js) >= min_jobs}
    out = []
    for node, js in sorted(flagged.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ids = [j.id for j in js]
        states: dict[str, int] = {}
        for j in js:
            states[j.status.state.value] = states.get(j.status.state.value, 0) + 1
        others = sum(len(v) for n, v in short.items() if n != node)
        shown = ", ".join(ids[:list_ids]) + (f" and {len(ids) - list_ids} more" if len(ids) > list_ids else "")
        warning = (f"suspect black-hole node {node}: {len(ids)} of {ended[node]} ended jobs on it "
                   f"took <= {max_elapsed_s:g} s ("
                   + ", ".join(f"{n} {s}" for s, n in sorted(states.items()))
                   + f"): {shown}. Check their outputs, not their state; resubmit them with "
                   f"--exclude={node} and report the node.")
        if others:
            warning += (f" {others} other job(s) also ended that fast on other nodes: if most jobs "
                        "end in seconds everywhere, suspect the input, not the node.")
        out.append({"node": node, "job_ids": ids, "states": states,
                    "ended_on_node": ended[node], "warning": warning})
    return out


def flag_black_hole_nodes(jobs: list[Job], facility: str | None = None) -> list[dict]:
    """Run black_hole_nodes with the facility's thresholds and mark each
    flagged job in place: `meta_data["suspect_node"]` names the node and
    `status.message` gets a short warning (the node, how many short jobs).
    Returns the findings (with each node's full warning and job list)."""
    max_s, min_n = thresholds(facility)
    found = black_hole_nodes(jobs, max_s, min_n)
    if not found:
        return found
    by_id = {j.id: j for j in jobs}
    for f in found:
        note = (f"suspect black-hole node {f['node']}: {len(f['job_ids'])} jobs on it ended in "
                f"<= {max_s:g} s; check this job's output (jobs with the same suspect_node are the set)")
        for jid in f["job_ids"]:
            st = by_id[jid].status
            st.meta_data = {**(st.meta_data or {}), "suspect_node": f["node"]}
            st.message = f"{st.message}; {note}" if st.message else note
    return found
