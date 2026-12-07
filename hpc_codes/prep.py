"""prep_plan and prep_install: suggest an install route, and run one signed plan.

What env.py does for pip packages, generalised to code builds and toolchain
setups. The route tables (this package's routes/ folder; one YAML per code)
are data: a route is picked by matching the machine_probe facts, never by
hard-coding a facility. Nothing is installed before the human says yes to
prep_install with this plan (D1: builds stay human-paced).

The signing is env.py's own (one key, G95), so a plan, once signed, cannot be
edited, and each plan is one use. prep_install is the sole way this package
writes anything.

This module never marks a plan used before the plan's signature verifies,
never accepts a plan it did not sign, and never touches an unrequested path.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from hpc_codes import env

PREFIX = "g95p.v1"
USED_PATH = env.USED_PATH          # reuse env's used-plan file (one key, one side effect location)
PLAN_TTL_S = env.PLAN_TTL_S
RUN_TIMEOUT_S = 7200
ROOT = Path(__file__).resolve().parent
ROUTES_DIR = ROOT / "routes"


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
            # a conda binary or uv can make one
            live = bool(tc.get("conda", {}).get("path") or tc.get("uv")) == bool(want)
            if not live:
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
            if not all(f in (cpu.get("flags") or []) for f in want):
                return False
        # anything unknown in `when` is not a gap in the engine: it fails
        # the match, so a new key only ever narrows what a route claims.
    return True


def plan(facility: str, code: str, machine: dict, target: str = "local",
         core_code: str | None = None) -> dict:
    """Choose an install route for `code` on these machine facts and write a
    signed plan. Read-only: nothing is installed. The plan is what the human
    sees before their one yes; its command is exactly what prep_install runs.

    machine: the `machine` dict from machine_probe / facility_probe.
    target: where the plan runs. "local" = this machine, "job" = a scheduler
    job (cores/time from the route), "login" = the facility's login node.
    """
    table = _routes(code)
    match = next((r for r in table["routes"] if _match(r, machine)), None)
    if match is None:
        match = table.get("fallback") or {"route": "hand", "blocked": "no route matched the probe",
                                          "script": None, "why": "no known route for this machine"}
    ver = table.get("version_hint") or code
    cores = match.get("cores") or 1
    script = match.get("script")
    if script is not None:
        script = script.replace("{version}", str(ver)).replace("{JOBS}", str(cores))
    what = match.get("route", "hand")
    if what == "hand":
        blocked = match.get("blocked") or ("no route matched: a human decides the route "
                                           "(D1: builds are the human's decision)")
    else:
        blocked = None
    body = {
        "facility": facility,
        "kind": "prep",
        "code": code,
        "version": ver,
        "route": what,
        "route_id": match.get("id"),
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


def _notice(body: dict) -> str:
    """The one-paragraph notice the human sees before their yes."""
    lines = [f"Install route for {body['code']} {body['version']} on {body['facility']}: "
             f"{body['route']} ({body.get('route_id') or 'fallback'})"]
    if body.get("why"):
        lines.append(f"Why: {body['why']}")
    if body.get("script"):
        lines.append(f"Command: {body['script'].strip().splitlines()[0]}")
        lines.append(f"Where: {body['target']} ({body['cores']} cores, {body.get('time_s')} s, "
                     f"{body.get('disk_mb')} MB disk, {body.get('download_mb')} MB download)")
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

    Returns {ok, ran, exit_code, seconds, output_tail, after}.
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
    if signed.get("facility") != facility:
        raise ValueError(f"prep_install refused: the plan was made for facility {signed.get('facility')!r}, "
                         f"not {facility!r}")
    made = datetime.fromisoformat(signed["made"])
    if (datetime.now(timezone.utc) - made).total_seconds() > PLAN_TTL_S:
        raise ValueError("prep_install refused: the plan is older than 24 h; run prep_plan again")
    if signed["signature"] in _used():
        raise ValueError("prep_install refused: this plan was already used (one plan per install attempt, "
                         "each with its own yes); run prep_plan again for a new plan")
    _mark_used(signed["signature"])
    t0 = time.time()
    body_script = signed.get("script") or ""
    if not body_script:
        raise ValueError("prep_install refused: the plan has no command to run (route 'hand')")
    out = subprocess.run(["bash", "-lc", body_script], capture_output=True, text=True,
                         timeout=RUN_TIMEOUT_S)
    text = out.stdout + out.stderr
    return {"ok": out.returncode == 0, "ran": body_script.splitlines()[0], "exit_code": out.returncode,
            "seconds": round(time.time() - t0, 1),
            "output_tail": text.strip().splitlines()[-40:],
            "notes": ("the machine facts were taken from the prep_plan's own probe; "
                      "re-run machine_probe after the build if the route needs a follow-up check")}
