"""The submit guard (G95): submit_job takes only a launch_plan job spec, within budget.

Off by default. A harness that runs an agent unattended turns it on in the
MCP server's environment (``HPC_SUBMIT_GUARD=1`` in the server entry), so
interactive work and hand-written specs (TMMC, GCMC, run.sh wrappers) are
unaffected. With it on:

- launch_plan signs its job_spec: ``job_spec["plan_signature"]`` names
  the plan's resources and attributes with an HMAC over them. The key lives
  in ``~/.hpc-agent/submit_guard.key`` (created on first use, mode 0600).
  The signature is a short reference, ``g95.r1.<24 hex>`` (L7-SIG: a model
  retyped the ~500-character self-contained form and dropped characters):
  the signed form it stands for is kept in ``~/.hpc-agent/submit_plans/``
  (mode 0600, pruned after PLAN_KEEP_DAYS), so it survives a server restart.
  The self-contained ``g95.v1.<payload>.<mac>`` form is still accepted.
- submit_job refuses a spec with no valid signature, or whose resources or
  attributes differ from the signed ones. The agent may add name,
  directory, executable (and the other script fields), attributes.duration,
  attributes.account, custom_attributes.signal and custom_attributes.dependency
  (``after|afterany|afterok|afternotok:<job id>[:<job id>...]``, Slurm only:
  kairo F2-1, a restart leg that waits for the previous leg); nothing else.
- submit_job refuses a job whose worst case ((walltime + the facility's
  overtime grace) x nodes x cores per node) is over the facility's
  core-hour budget, naming the numbers. The
  budget is ``submit_guard.budget_core_hours`` in ~/.hpc-agent/<slug>.json:
  a number, or a mapping from account to number with "*" for the rest.
  No budget configured means no budget check.
- submit_job(dry_run=True) runs the same checks and the script render and
  returns the verdict (every refusal, with the message a real submit would
  raise first) and the would-be script, submitting nothing (``dry_run``).

This guards against an agent inventing a job, not against someone who can
read the key file. An agent with shell access as the same user can read it
and sign anything: the guard does not stop that. The install plans
(env_check, prep_plan) use the same key, with the same limit; on a
single-user local machine that is accepted (decision 2026-12-08), and the
harness's permission prompts are what stop a shell. It moves kairo's submit guard (kairo/agent.py) and
worst-case budget (kairo/gates.py) into the tools, so every harness gets
the same rule and needs only name-level permission rules.

Read at call time, never at import, so the server always starts.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

from hpc_agent_core import config
from hpc_agent_core.compute import layout_check
from hpc_agent_core.models import JobAttributes, JobSpec, ResourceSpec

ENV = "HPC_SUBMIT_GUARD"
KEY_PATH = "~/.hpc-agent/submit_guard.key"
PREFIX = "g95.v1"
REF_PREFIX = "g95.r1"                       # L7-SIG: the short reference launch_plan hands out
PLAN_DIR = "~/.hpc-agent/submit_plans"      # <ref id>.json: {"signature": <the g95.v1 form>}
REF_ID = re.compile(r"^[0-9a-f]{24}$")      # the first 24 hex of the v1 form's HMAC (96 bits)
PLAN_KEEP_DAYS = 60

#: attributes the agent may set itself; every other attribute is the plan's.
FREE_ATTRIBUTES = {"duration", "account"}
#: custom_attributes keys the agent may add (rendered as scheduler flags, so
#: anything else could change the resources, e.g. {"nodes": "64"}).
FREE_CUSTOM = {"signal", "dependency"}
#: the only dependency form a spec may carry (rendered as #SBATCH --dependency=<value>): one kind, job ids
DEPENDENCY = re.compile(r"(after|afterany|afterok|afternotok):\d+(:\d+)*")

REFUSED = "submit_job refused by the submit guard (G95, HPC_SUBMIT_GUARD is on): "


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _key() -> bytes:
    path = Path(KEY_PATH).expanduser()
    try:
        key = path.read_bytes()
        if len(key) >= 32:
            return key
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    return key


def _normal(resources, attributes) -> dict:
    """The signed part of a spec: every resource field and every attribute
    the agent may not set, with defaults filled, so {} and a field at its
    default compare equal."""
    res = resources if isinstance(resources, ResourceSpec) else ResourceSpec.model_validate(resources or {})
    att = attributes if isinstance(attributes, JobAttributes) else JobAttributes.model_validate(attributes or {})
    a = att.model_dump(mode="json", exclude=FREE_ATTRIBUTES)
    a["custom_attributes"] = {k: v for k, v in a["custom_attributes"].items() if k not in FREE_CUSTOM}
    return {"resources": res.model_dump(mode="json"), "attributes": a}


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _mac(payload: bytes) -> str:
    return hmac.new(_key(), payload, hashlib.sha256).hexdigest()


def sign_full(facility: str, job_spec: dict) -> str:
    """The self-contained g95.v1 signature (payload and HMAC) for a job_spec on `facility`."""
    payload = _canon({"facility": facility, **_normal(job_spec.get("resources"), job_spec.get("attributes"))})
    return f"{PREFIX}.{base64.urlsafe_b64encode(payload).decode().rstrip('=')}.{_mac(payload)}"


def _plan_dir() -> Path:
    return Path(PLAN_DIR).expanduser()


def sign(facility: str, job_spec: dict) -> str:
    """The plan_signature for a launch_plan job_spec on `facility`: the short reference g95.r1.<id>, its signed
    form stored under PLAN_DIR (L7-SIG)."""
    full = sign_full(facility, job_spec)
    rid = full.rsplit(".", 1)[1][:24]
    d = _plan_dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = d / f"{rid}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"signature": full}, f)
    _prune(d)
    return f"{REF_PREFIX}.{rid}"


def _prune(d: Path) -> None:
    """Drop stored plans older than PLAN_KEEP_DAYS (best effort)."""
    cut = time.time() - PLAN_KEEP_DAYS * 86400
    try:
        for p in d.glob("*.json"):
            if p.stat().st_mtime < cut:
                p.unlink()
    except OSError:
        pass


def _resolve(signature: str) -> str | None:
    """The g95.v1 form a g95.r1 reference stands for (its stored file, whose HMAC must start with the id), or
    the signature itself when it is not a reference; None for a reference with no valid stored form."""
    sig = (signature or "").strip()
    if not sig.startswith(REF_PREFIX + "."):
        return sig
    rid = sig[len(REF_PREFIX) + 1:]
    if not REF_ID.match(rid):
        return None
    try:
        full = json.loads((_plan_dir() / f"{rid}.json").read_text()).get("signature")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(full, str) or not full.rsplit(".", 1)[-1].startswith(rid):
        return None
    return full


def _signed(signature: str) -> dict | None:
    """The payload a signature carries (a g95.r1 reference: its stored form's), or None when it is not one of
    ours."""
    signature = _resolve(signature)
    parts = (signature or "").strip().split(".")
    if len(parts) != 4 or ".".join(parts[:2]) != PREFIX:
        return None
    body, mac = parts[2], parts[3]
    try:
        payload = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
    except (ValueError, TypeError):
        return None
    if not hmac.compare_digest(_mac(payload), mac):
        return None
    try:
        return json.loads(payload)
    except ValueError:
        return None


def _diffs(got, want, where: str) -> list[str]:
    if isinstance(want, dict) and isinstance(got, dict):
        out = []
        for k in sorted(set(want) | set(got)):
            out += _diffs(got.get(k), want.get(k), f"{where}.{k}")
        return out
    return [] if got == want else [f"{where} is {json.dumps(got)}, the plan signed {json.dumps(want)}"]


def seconds(duration) -> int | None:
    """attributes.duration (int seconds, HH:MM:SS or D-HH:MM:SS) in seconds."""
    if isinstance(duration, int) and not isinstance(duration, bool):
        return duration
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", str(duration or "").strip())
    if not m:
        return None
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def _partition_cores(facility: str, queue: str) -> int | None:
    try:
        parts = config.load_facts(facility).get("partitions") or []
    except (OSError, ValueError):
        return None
    for p in parts if isinstance(parts, list) else []:
        if isinstance(p, dict) and p.get("name") == queue and p.get("cores_per_node"):
            return int(p["cores_per_node"])
    return None


def over_time_s(facility: str, queue: str | None) -> int:
    """How long the scheduler lets a job run past its time limit (Slurm
    OverTimeLimit), in seconds: the partition's ``over_time_limit_s`` in the
    facility's facts, else ``partition_defaults.over_time_limit_s``. 0 when
    the facts give none (Slurm's own default); a value that is not a
    non-negative number raises, so a bad fact never shrinks a worst case."""
    try:
        facts = config.load_facts(facility)
    except (OSError, ValueError):
        return 0
    v = None
    parts = facts.get("partitions") or []
    for p in parts if isinstance(parts, list) else []:
        if isinstance(p, dict) and p.get("name") == queue and "over_time_limit_s" in p:
            v = p["over_time_limit_s"]
    if v is None:
        v = (facts.get("partition_defaults") or {}).get("over_time_limit_s")
    if v is None:
        return 0
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError(f"over_time_limit_s {v!r} in {facility}'s facts must be a number of seconds >= 0")
    return int(v)


def worst_case(facility: str, spec: JobSpec) -> dict | None:
    """The most a job can cost: (walltime + the scheduler's overtime grace) x
    nodes x cores per node, in core-hours.

    The grace is ``over_time_s`` (HOKUSAI OverTimeLimit=30: a 03:00:00 job
    may run 03:30:00 and is billed for it, kairo F13-7). Cores per node:
    processes x cores per process (a GPU plan's cores per process are what a
    GPU is billed as); the partition's whole node when exclusive_node_use is
    set. None when the walltime cannot be read."""
    wall = seconds(spec.attributes.duration)
    if wall is None:
        return None
    over = over_time_s(facility, spec.attributes.queue_name)
    res = spec.resources
    nodes = res.node_count
    procs = res.process_count or res.processes_per_node * nodes
    cores = procs * (res.cpu_cores_per_process or 1) / nodes
    if res.exclusive_node_use:
        cores = max(cores, _partition_cores(facility, spec.attributes.queue_name) or 0)
    cores = int(cores) if float(cores).is_integer() else round(cores, 2)
    return {"walltime_s": wall, "over_time_s": over, "nodes": nodes, "cores_per_node": cores,
            "core_hours": round((wall + over) * nodes * cores / 3600, 2)}


def budget(facility: str, account: str | None) -> float | None:
    """The core-hour budget for one job on `facility` charged to `account`."""
    section = config.file_config(facility).get("submit_guard") or {}
    b = section.get("budget_core_hours") if isinstance(section, dict) else None
    if isinstance(b, dict):
        b = b.get(account or "", b.get("*"))
    if b is None:
        return None
    try:
        return float(b)
    except (TypeError, ValueError):
        raise ValueError(f"submit_guard.budget_core_hours in {config.config_path(facility)} must be a "
                         f"number or a mapping of account to number, not {b!r}")


def check_signature(facility: str, spec: JobSpec) -> None:
    """Raise unless `spec` carries a valid launch_plan signature for `facility`
    and its resources and attributes are the signed ones. Call before the
    facility's apply_defaults, on the spec as the agent sent it."""
    if not spec.plan_signature:
        raise ValueError(REFUSED + "the spec has no plan_signature, so it did not come from launch_plan. "
                         "Call launch_plan, merge its job_spec (plan_signature included) into the spec, "
                         "and add only name, directory, executable and attributes.duration. If the task "
                         "only asks to show, check or read, do not submit.")
    signed = _signed(spec.plan_signature)
    if signed is None:
        raise ValueError(REFUSED + "plan_signature is not valid (altered, from another key, or a reference "
                         "whose stored plan is gone). Use the job_spec launch_plan returns, unchanged, or call "
                         "launch_plan again.")
    if signed.get("facility") != facility:
        raise ValueError(REFUSED + f"plan_signature was made for facility {signed.get('facility')!r}, "
                         f"not {facility!r}. Call launch_plan for {facility!r}.")
    got = _normal(spec.resources, spec.attributes)
    diffs = _diffs(got, {k: signed.get(k) for k in got}, "spec")
    if diffs:
        raise ValueError(REFUSED + "the spec's resources or attributes are not the plan's: "
                         + "; ".join(diffs) + ". Use the launch_plan job_spec's resources and attributes "
                         "as given (add only attributes.duration, attributes.account, "
                         "custom_attributes.signal or custom_attributes.dependency), or call launch_plan again with what you need "
                         "(e.g. nodes=...).")


def check_budget(facility: str, spec: JobSpec) -> None:
    """Raise when the job's worst case is over the budget. Call after
    apply_defaults, so the account and queue are the ones billed."""
    b = budget(facility, spec.attributes.account)
    if b is None:
        return
    wc = worst_case(facility, spec)
    if wc is None:
        raise ValueError(REFUSED + f"attributes.duration {spec.attributes.duration!r} cannot be read, so "
                         f"the worst case cannot be checked against the {b:g} core-h budget.")
    if wc["core_hours"] > b:
        h, o = int(wc["walltime_s"]), int(wc["over_time_s"])
        grace = f" + {o // 60} min overtime grace" if o else ""
        raise ValueError(
            REFUSED + f"worst case {wc['core_hours']:g} core-h (({h // 3600:02d}:{h % 3600 // 60:02d}:"
            f"{h % 60:02d}{grace}) x {wc['nodes']} node(s) x {wc['cores_per_node']} cores) is over the budget of "
            f"{b:g} core-h for {facility}"
            + (f" account {spec.attributes.account}" if spec.attributes.account else "")
            + ". Shorten attributes.duration or use fewer nodes, or ask the user to raise "
            f"submit_guard.budget_core_hours in {config.config_path(facility)}.")


def check_batch_budget(facility: str, jobs: list[tuple[str | None, float]]) -> None:
    """Raise when the summed worst cases of several jobs, as (account, core_hours), are over the budget
    (submit_packs, TG-AL27a). One number for the budget covers all the jobs together; a mapping is
    summed per account. No budget configured: no check, as for one job."""
    section = config.file_config(facility).get("submit_guard") or {}
    per_account = isinstance(section, dict) and isinstance(section.get("budget_core_hours"), dict)
    totals: dict = {}
    for account, core_hours in jobs:
        key = account if per_account else None
        totals[key] = totals.get(key, 0) + core_hours
    for account, total in totals.items():
        b = budget(facility, account if per_account else (jobs[0][0]))
        if b is not None and round(total, 2) > b:
            raise ValueError(
                REFUSED + f"the worst cases of the batch's jobs (already submitted ones included) add up to "
                f"{total:g} core-h, over the budget of {b:g} core-h for {facility}"
                + (f" account {account}" if account else "")
                + ". Submit fewer or shorter jobs, or ask the user to raise "
                f"submit_guard.budget_core_hours in {config.config_path(facility)}.")


def check_dependency(spec: JobSpec, backend) -> None:
    """Raise unless custom_attributes.dependency (when given) is one Slurm dependency on job ids and the
    facility's scheduler is Slurm: another backend would drop it and start the job at once (kairo F2-1).
    Guard on or off: it is a scheduler flag rendered as it is."""
    dep = (spec.attributes.custom_attributes or {}).get("dependency")
    if dep is None:
        return
    if not isinstance(dep, str) or not DEPENDENCY.fullmatch(dep):
        raise ValueError(f"custom_attributes.dependency must be <kind>:<job id>[:<job id>...] with kind after, "
                         f"afterany, afterok or afternotok (e.g. afterany:10254546), not {dep!r}")
    from hpc_agent_core.compute.slurm import SlurmBackend
    if not isinstance(backend, SlurmBackend):
        raise ValueError(f"custom_attributes.dependency needs a Slurm facility; this one's scheduler "
                         f"({type(backend).__name__}) would start the job at once. Submit it after the job ends.")


def dry_run(facility: str, spec: JobSpec, backend) -> dict:
    """submit_job(dry_run=True): what a real submit_job would do with `spec`,
    without submitting. Runs the guard's signature check (on the spec as
    sent), the facility's defaults and validation, the budget check and the
    script render, in submit_job's order, and collects every refusal instead
    of stopping at the first; `refusals[0]` is the error a real submit would
    raise. With the guard off only the facility's validation can refuse; the
    worst case and budget are still reported, for information. The facility's
    thread-layout rules (layout_check) add "warnings", or a refusal when its
    facts say refuse."""
    guarded = enabled()
    refusals, warns, script, wc, b = [], [], None, None, None
    try:
        check_dependency(spec, backend)
    except ValueError as e:
        refusals.append(str(e))
    if guarded:
        try:
            check_signature(facility, spec)
        except ValueError as e:
            refusals.append(str(e))
    try:
        backend.apply_defaults(spec)
        backend.validate_spec(spec)
    except ValueError as e:
        refusals.append(str(e))
    else:
        wc = worst_case(facility, spec)
        try:
            b = budget(facility, spec.attributes.account)
            if guarded:
                check_budget(facility, spec)
        except ValueError as e:
            refusals.append(str(e))
        try:
            warns = layout_check.check(facility, spec)
        except ValueError as e:
            refusals.append(str(e))
        script = backend.render_script(spec)
    return {"dry_run": True, "submitted": False,
            "guard": "on" if guarded else "off",
            "verdict": "refuse" if refusals else "accept",
            "refusals": refusals, "warnings": warns,
            "worst_case": wc, "budget_core_hours": b,
            "account": spec.attributes.account, "queue_name": spec.attributes.queue_name,
            "script": script}
