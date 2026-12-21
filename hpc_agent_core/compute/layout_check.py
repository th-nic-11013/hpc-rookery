"""OpenMP thread-layout check for submit_job (TG-AL31).

On 12-18 four MACE training jobs on HOKUSAI mpc ran 1 process x 112 OpenMP
threads with no binding and trained about 6x slower than the measured layout
(56 threads bound to one socket); all four timed out at 24 h. Nothing in the
submit path looked at the thread layout.

This module reads only the spec as sent (environment, pre_launch, launcher,
executable): it cannot see inside a script the executable runs. The rules and
thresholds come from the facility's facts, under ``job_checks.omp_layout``;
a facility without that entry is never checked:

    "omp_layout": {
      "partitions": ["mpc", "mpc_l"],   # queues the rules apply to
      "max_threads": 56,                # OMP_NUM_THREADS above this warns
      "unbound_max_threads": 14,        # more threads than this need binding
      "refuse": false                   # true turns the warnings into refusals
    }

Binding counts as present when the launcher, pre_launch or executable passes
``--cpu-bind=`` (anything but ``none``), or OMP_PROC_BIND (not ``false``) or
OMP_PLACES is set in the environment or in that text.
"""
from __future__ import annotations

import re

from hpc_agent_core import config
from hpc_agent_core.models import JobSpec

_OMP_SET = re.compile(r"\bOMP_NUM_THREADS\s*=\s*['\"]?(\d+)")
_CPU_BIND = re.compile(r"--cpu[-_]bind[= ]\s*['\"]?([\w,:]+)")
_PROC_BIND = re.compile(r"\bOMP_PROC_BIND\s*=\s*['\"]?(\w+)")
_PLACES = re.compile(r"\bOMP_PLACES\s*=")


def rules(facility: str) -> dict | None:
    """The facility's ``job_checks.omp_layout`` entry, or None."""
    try:
        r = (config.load_facts(facility).get("job_checks") or {}).get("omp_layout")
    except Exception:  # no facts file (private facility, test double): no rules
        return None
    return r if isinstance(r, dict) else None


def _threads(spec: JobSpec, text: str) -> int | None:
    v = (spec.environment or {}).get("OMP_NUM_THREADS")
    if v is not None and str(v).strip().isdigit():
        return int(v)
    found = _OMP_SET.findall(text)
    return int(found[-1]) if found else None


def _bound(spec: JobSpec, text: str) -> bool:
    env = spec.environment or {}
    if any(b.lower() != "none" for b in _CPU_BIND.findall(text)):
        return True
    pb = env.get("OMP_PROC_BIND")
    if pb is not None and str(pb).strip().lower() != "false":
        return True
    if any(b.lower() != "false" for b in _PROC_BIND.findall(text)):
        return True
    return "OMP_PLACES" in env or bool(_PLACES.search(text))


def warnings(facility: str, spec: JobSpec) -> list[str]:
    """The layout warnings for `spec` on `facility` (empty when none apply)."""
    r = rules(facility)
    queue = spec.attributes.queue_name
    if not r or queue not in (r.get("partitions") or []):
        return []
    text = "\n".join(s for s in (spec.pre_launch, spec.launcher, spec.executable, *spec.arguments) if s)
    n = _threads(spec, text)
    if n is None:
        return []
    out = []
    cap, free = r.get("max_threads"), r.get("unbound_max_threads")
    if cap is not None and n > int(cap):
        out.append(f"OMP_NUM_THREADS={n} is more than one socket's {cap} cores on {queue}: threads "
                   f"spread across sockets run much slower. Use at most {cap} threads per process "
                   f"(launch_plan gives the measured layout).")
    if free is not None and n > int(free) and not _bound(spec, text):
        out.append(f"{n} OpenMP threads on {queue} with no core binding (no srun --cpu-bind=cores, "
                   f"OMP_PROC_BIND or OMP_PLACES): unbound threads migrate and ran up to ~6x slower "
                   f"here. Bind them (launch_plan's job_spec does).")
    return out


def check(facility: str, spec: JobSpec) -> list[str]:
    """Return the warnings; raise ValueError with them when the facts say ``refuse``."""
    w = warnings(facility, spec)
    if w and (rules(facility) or {}).get("refuse"):
        raise ValueError(" ".join(w))
    return w
