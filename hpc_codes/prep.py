"""prep_plan and prep_install: suggest an install route, and run one signed plan.

What env.py does for pip packages, generalised to code installs: package
installs run from a signed plan; builds get a plan to read, not to run
(decision 2026-12-08: until each build route has run once). The route tables (this package's routes/ folder; one YAML per code)
are data: a route is picked by matching the machine_probe facts, never by
hard-coding a facility. Nothing is installed before the human says yes to
prep_install with this plan (D1: builds stay human-paced).

The signing is env.py's own (one key, G95), so a plan, once signed, cannot be
edited, and each plan is one use. prep_install is the sole way this package
writes anything. The signature stops a plan edited between prep_plan and
prep_install; it does not stop an agent with shell access, which can read the
key (accepted for single-user local machines).

Where a plan runs, it runs exactly where the plan says (the signed `target`):
"local" runs on this machine's shell; "login" runs on the facility's login
node through run_command(facility, ...) — never here; "job" is never run by
prep_install at all (submit it through S3 / submit_job). Nothing runs before
the plan's target is honoured.

This module never marks a plan used before the plan's signature verifies,
never accepts a plan it did not sign, never runs a cluster plan on the local
machine, never submits a job, and never touches an unrequested path.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from hpc_agent_core import config
from hpc_agent_core.middleware import run_command
from hpc_codes import env, schedulers

PREFIX = "g95p.v1"
USED_PATH = env.USED_PATH          # reuse env's used-plan file (one key, one side effect location)
PLAN_TTL_S = env.PLAN_TTL_S
RUN_TIMEOUT_S = 7200
ROOT = Path(__file__).resolve().parent
ROUTES_DIR = ROOT / "routes"
TARGETS = ("local", "login", "job")
#: decision 2026-12-08 (REVIEW.md D1): lift only when each build route has run once
NO_BUILDS = ("prep_install does not run builds yet (no build route has been run once): the user builds "
             "from this script and the code's build skill")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _routes(code: str) -> dict:
    """The route table of one code (routes/<code>.yaml). Preserved verbatim:
    the plan quotes the chosen route's script, and a route's `why` is the
    human's one-line rationale for why this method fits this machine."""
    path = ROUTES_DIR / f"{code}.yaml"
    if not path.exists():
        raise ValueError(f"no route table for code {code!r} (expected {path.name} in "
                         f"{ROUTES_DIR}); the table is data, so add it before prep_plan")
    with open(path) as f:
        table = yaml.safe_load(f)
    if not isinstance(table, dict) or not isinstance(table.get("routes"), list):
        raise ValueError(f"{path.name} is not a route table (need key 'routes': [route objects])")
    return table


def _match(route: dict, machine: dict) -> bool:
    """True when this route's `when` clause holds for these machine facts."""
    when = route.get("when") or {}
    tc = machine.get("toolchain") or {}
    cpu = machine.get("cpu") or {}
    for key, want in when.items():
        if key == "conda_ok":
            # the conda routes call `conda`: uv cannot stand in for it
            if bool(tc.get("conda", {}).get("path")) != bool(want):
                return False
        elif key == "arm64":
            if (machine.get("arch") == "aarch64") != bool(want):
                return False
        elif key == "x86_64":
            if (machine.get("arch") == "x86_64") != bool(want):
                return False
        elif key == "uv_path":
            if bool(tc.get("uv")) != bool(want):
                return False
        elif key == "nvcc_or_cuda":
            if not (tc.get("nvcc", {}).get("path") or machine.get("gpu_cuda")):
                return False
        elif key == "os":
            if want == "Darwin" and machine.get("os") != "Darwin":
                return False
            if want == "Linux" and machine.get("os") != "Linux":
                return False
        elif key == "brew":
            if bool(tc.get("brew")) != bool(want):
                return False
        elif key == "spack_path":
            if bool(tc.get("spack", {}).get("path")) != bool(want):
                return False
        elif key == "fc_path":
            if bool(tc.get("fc", {}).get("path")) != bool(want):
                return False
        elif key == "mpi_ok":
            if bool(tc.get("mpi", {}).get("path")) != bool(want):
                return False
        elif key == "disk_free_mb_min":
            if (machine.get("disk_free_mb") or 0) < want:
                return False
        elif key == "disk_free_mb_gib_min":
            if ((machine.get("disk_free_mb") or 0) // 1024) < want:
                return False
        elif key == "cpu_flags_all":
            have = cpu.get("flags") or [f for f, on in (cpu.get("interesting_flags") or {}).items() if on]
            if not all(f in have for f in want):
                return False
        # anything unknown in `when` is not a gap in the engine: it fails
        # the match, so a new key only ever narrows what a route claims.
    return True


def _facility_facts(facility: str) -> dict:
    """The facility's bundled facts; {} for a slug that is not a facility."""
    if facility not in {f.slug for f in config.list_facilities()}:
        return {}
    return config.load_facts(facility)


def _target(facility: str, work: str, machine: dict, requested: str | None) -> str:
    """Where a plan runs, from the facts. A facility fact
    `prep: {build_target, package_target}` wins; else a cluster builds in a
    job and installs packages on its login node; else the machine is reached
    like any facility ("login"). "local" is only ever the caller's request,
    and never for a cluster. A request is honoured or refused, not replaced."""
    facts = _facility_facts(facility)
    declared = (facts.get("prep") or {}).get(f"{work}_target")
    on_node = (machine.get("scheduler") or {}).get("on_node")
    cluster = on_node not in (None, "none/local", "local") or (
        any(facts.get(k) for k in ("scheduler", "schedulers", "default_scheduler"))
        and schedulers.dialect_of(facts=facts) != "none/local")
    for name in (requested, declared):
        if name is not None and name not in TARGETS:
            raise ValueError(f"unknown target {name!r} (expected one of {', '.join(TARGETS)})")
        if name == "local" and cluster:
            raise ValueError(f"target 'local' is this machine, but {facility} is a cluster: a plan made "
                             "from its facts must run there (login or job)")
    if declared and requested and requested != declared:
        raise ValueError(f"{facility}'s facts say {work} plans run on {declared!r}, not {requested!r}")
    if requested or declared:
        return requested or declared
    return "job" if cluster and work == "build" else "login"


def plan(facility: str, code: str, machine: dict, target: str | None = None,
         core_code: str | None = None) -> dict:
    """Choose an install route for `code` on these machine facts and write a
    signed plan. Read-only: nothing is installed. The plan is what the human
    sees before their one yes; its command is exactly what prep_install runs.

    machine: the `machine` dict from machine_probe / facility_probe.
    target: where the plan runs. "local" = this machine, "job" = a scheduler
    job (cores/time from the route), "login" = the facility's login node.
    Left out, it comes from the facts (_target).
    """
    table = _routes(code)
    match = next((r for r in table["routes"] if _match(r, machine)), None)
    if match is None:
        match = table.get("fallback") or {"route": "hand", "blocked": "no route matched the probe",
                                          "script": None, "why": "no known route for this machine"}
    target = _target(facility, match.get("work") or "build", machine, target)
    ver = table.get("version_hint") or code
    cores = match.get("cores") or 1
    script = match.get("script")
    if script is not None:
        # what the routes use is set here, inside the signed script the human
        # sees; anything else a site must give (CUDA_HOME) stops the run
        header = (f'set -eu\nJOBS={int(cores)}\nPREFIX="$HOME/software/{code}-{ver}"\n'
                  'INSTALL="$PREFIX"\n')
        script = header + script.replace("{version}", str(ver))
    what = match.get("route", "hand")
    work = match.get("work") or "build"
    if what == "hand":
        blocked = match.get("blocked") or ("no route matched: a human decides the route "
                                           "(D1: builds are the human's decision)")
    elif work != "package":
        blocked = NO_BUILDS
    else:
        blocked = None
    body = {
        "facility": facility,
        "kind": "prep",
        "code": code,
        "version": ver,
        "route": what,
        "route_id": match.get("id"),
        "work": work,
        "target": target,
        "why": match.get("why", ""),
        "script": script,
        "cores": cores,
        "time_s": match.get("time_s"),
        "disk_mb": match.get("disk_mb"),
        "download_mb": match.get("download_mb"),
        "made": _now(),
        "blocked": blocked,
    }
    if not blocked:
        body["signature"] = _sign(body)
    body["notice"] = _notice(body)
    body["signature"] = body.get("signature")
    return body


def _payload(body: dict) -> bytes:
    return env._payload(body)


def _sign(body: dict) -> str:
    import hmac
    import hashlib
    from hpc_agent_core import submit_guard
    clean = {k: v for k, v in body.items() if k not in ("signature", "notice")}
    return f"{PREFIX}." + hmac.new(submit_guard._key(), env._payload(clean), hashlib.sha256).hexdigest()


def _valid(body: dict) -> bool:
    import hmac
    sig = body.get("signature") if isinstance(body, dict) else None
    return isinstance(sig, str) and sig.startswith(PREFIX + ".") and hmac.compare_digest(_sign(body), sig)


def script_sha256(script: str) -> str:
    """What prep_install will run, hashed: every line of the plan's script,
    exactly as it is signed. The notice quotes this so the human's yes covers
    the text that runs, not a one-line summary of it."""
    return hashlib.sha256(script.encode()).hexdigest()


def _notice(body: dict) -> str:
    """The notice the human sees before their yes.

    Shows the whole script (every line, not just the first), its sha256 and
    the plan's target, so the human approves exactly what runs and where."""
    lines = [f"Install route for {body['code']} {body['version']} on {body['facility']}: "
             f"{body['route']} ({body.get('route_id') or 'fallback'})"]
    if body.get("why"):
        lines.append(f"Why: {body['why']}")
    if body.get("script"):
        lines.append(f"Where: {body['target']} ({body['cores']} cores, {body.get('time_s')} s, "
                     f"{body.get('disk_mb')} MB disk, {body.get('download_mb')} MB download)")
        lines.append(f"Script sha256: {script_sha256(body['script'])}")
        lines.append("Script (every line; this is what runs):")
        lines.append(body["script"].rstrip("\n"))
    if body.get("blocked"):
        lines.append(f"Blocked: {body['blocked']}")
    else:
        lines.append("Nothing is installed until a human says yes to prep_install with this plan.")
    return "\n".join(lines)


# ---- install ----------------------------------------------------------------
def _used() -> set:
    try:
        return set(env._used())
    except (FileNotFoundError, ValueError):
        return set()


def _mark_used(sig: str) -> None:
    env._mark_used(sig)


def install(facility: str, body: dict) -> dict:
    """Run one signed prep_plan's script, once (the human's yes must already
    have been given). Each plan is one use: a second attempt needs a new
    plan and a new yes. Edited, old, used or un-signed plans are refused.

    Where it runs is the plan's own signed `target`, never a hidden choice:
    "local" runs here, in a local bash; "login" runs on `facility`'s login
    node through run_command; "job" is refused — a job is submitted through
    S3 / submit_job, not from an install (prep_install never submits).

    Returns {ok, ran, ran_on, exit_code, seconds, output_tail, after}.
    """
    if not isinstance(body, dict):
        raise ValueError("plan must be the plan object prep_plan returned, unchanged")
    if body.get("kind") != "prep":
        raise ValueError("plan must come from prep_plan (kind 'prep'); env_check plans are for env_install")
    if body.get("blocked"):
        raise ValueError(f"prep_install refused: this plan is blocked ({body['blocked']}); "
                         "a human installs by hand")
    signed = {k: v for k, v in body.items() if k != "notice"}
    if not _valid(signed):
        raise ValueError("prep_install refused: the plan has no valid signature (edited, or not from "
                         "prep_plan). Run prep_plan again and pass its plan unchanged.")
    # the notice is what the human said yes to and is not itself signed: it
    # must be exactly the one the signed fields produce
    if body.get("notice") != _notice(signed):
        raise ValueError("prep_install refused: the plan's notice does not match the signed plan (edited "
                         "or missing), so the yes may not cover what would run. Run prep_plan again, "
                         "show its notice and ask again.")
    if signed.get("facility") != facility:
        raise ValueError(f"prep_install refused: the plan was made for facility {signed.get('facility')!r}, "
                         f"not {facility!r}")
    made = datetime.fromisoformat(signed["made"])
    if (datetime.now(timezone.utc) - made).total_seconds() > PLAN_TTL_S:
        raise ValueError("prep_install refused: the plan is older than 24 h; run prep_plan again")
    if signed["signature"] in _used():
        raise ValueError("prep_install refused: this plan was already used (one plan per install attempt, "
                         "each with its own yes); run prep_plan again for a new plan")
    if signed.get("work") != "package":
        raise ValueError(f"prep_install refused: it runs package installs only, and this plan is "
                         f"{signed.get('work') or 'unmarked'!s} work. {NO_BUILDS}")
    body_script = signed.get("script") or ""
    if not body_script:
        raise ValueError("prep_install refused: the plan has no command to run (route 'hand')")
    target = signed.get("target")
    if target == "job":
        raise ValueError("prep_install refused: this plan runs in a job (target 'job'); prep_install "
                         "never submits a job — submit it through S3 / submit_job, then let the job "
                         "run the script (the plan is signed for a job: cores, time and disk are its "
                         "request, not a local run)")
    if target not in ("local", "login"):
        raise ValueError(f"prep_install refused: the plan's target is {target!r} (expected "
                         "'local', 'login' or 'job'); run prep_plan again with the target you mean")
    if target == "login":
        # the facility must be configured first (unconfigured stops before
        # SSH, and before the plan is burned: a yes was never the whole issue)
        from hpc_agent_core import config
        config.require_facility_configuration(facility)
    _mark_used(signed["signature"])
    t0 = time.time()
    if target == "local":
        # this machine's own shell: the plan said "local", so it runs here.
        out = subprocess.run(["bash", "-lc", body_script], capture_output=True, text=True,
                             timeout=RUN_TIMEOUT_S)
        text = out.stdout + out.stderr
        exit_code = out.returncode
        ran_on = "local bash on this machine"
    else:
        # "login": the facility's login node, never the local shell.
        try:
            text = run_command(facility, f"( {body_script} ) </dev/null 2>&1", timeout=RUN_TIMEOUT_S)
            exit_code = 0
        except RuntimeError as e:
            text, exit_code = str(e), 1
        ran_on = f"{facility} login node (via run_command)"
    return {"ok": exit_code == 0, "ran": body_script, "ran_on": ran_on,
            "exit_code": exit_code, "seconds": round(time.time() - t0, 1),
            "output_tail": text.strip().splitlines()[-40:],
            "notes": ("the machine facts were taken from the prep_plan's own probe; "
                      "re-run machine_probe after the build if the route needs a follow-up check")}
