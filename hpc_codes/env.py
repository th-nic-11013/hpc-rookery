"""env_check and env_install: the software a run needs, checked, and installed only on a signed plan.

No install is ever hidden (kairo-minimal-start-plan.md, 2026-11-30). env_check is
read-only: it reports which Python packages an interpreter has, and for the
missing ones it writes an install plan itself (what, where, how big, the exact
command, what it unlocks) and signs it with the submit guard's key (G95). The
model never writes a plan. env_install runs exactly one signed plan, once:

- the signature covers the whole plan, so an edited plan is refused;
- a plan is used once (its signature goes into ~/.hpc-agent/env_install_used.json
  before the command runs), so every install attempt needs a new plan and a new
  yes: one human yes per attempt (D1);
- a plan older than PLAN_TTL_S is refused;
- a cluster plan installs only into a build recorded in software_registry (its
  env_script is sourced first), never into a bare login-node Python.

Targets:
- "local": an interpreter on this machine, e.g. the one a sibling server
  (yagura_env, hyogo_env) reports as its own. Default: this server's.
- "cluster": the environment of a recorded build of `code` on `facility`.

Nothing here runs at import time; nothing is written to stdout.
"""
from __future__ import annotations

import hmac
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from hpc_agent_core import config, submit_guard
from hpc_agent_core.middleware import run_command
from hpc_codes import packs, probe

PREFIX = "g95i.v1"
USED_PATH = "~/.hpc-agent/env_install_used.json"
PLAN_TTL_S = 24 * 3600
CHECK_TIMEOUT_S = 60
INSTALL_TIMEOUT_S = 1800
INDEX_URL = "https://pypi.org/pypi/{dist}/json"
INDEX_TIMEOUT_S = 5
NO_INDEX_ENV = "HPC_ENV_NO_INDEX"        # set: don't ask the package index for sizes
ROOT = Path(__file__).resolve().parent.parent

#: a requirement: name, optional extras, optional comma-separated version clauses. Nothing else
#: (no URLs, paths, options or shell), so a spec can never become a flag or a command.
_CLAUSE = r"(?:==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]+"
SPEC_RE = re.compile(rf"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9,._-]+\])?\s*({_CLAUSE}(?:\s*,\s*{_CLAUSE})*)?$")

IMPORT_TIMEOUT_S = 20

#: run by the checked interpreter: its path, version, pip, each distribution's version (or null), and for each
#: installed one a real `import` of its package(s) in a child of that interpreter (a shared library that does not
#: load, e.g. libmetatensor_torch.so against the wrong torch, fails here and not in the version lookup)
CHECK_PY = (
    "import json,sys,subprocess,importlib.util as u\n"
    "import importlib.metadata as m\n"
    "o={'python':sys.executable,'version':'%d.%d.%d'%sys.version_info[:3],"
    "'pip':u.find_spec('pip') is not None,'packages':{},'imports':{}}\n"
    "def mods(d):\n"
    "    r=set()\n"
    "    for f in (m.distribution(d).files or []):\n"
    "        q=f.parts\n"
    "        if q[-1]=='__init__.py' and len(q)>1 and not q[0].endswith(('.dist-info','.data')): r.add('.'.join(q[:-1]))\n"
    "    r={x for x in r if not any(x.startswith(y+'.') for y in r)}\n"
    "    if not r:\n"
    "        t=m.distribution(d).read_text('top_level.txt') or ''\n"
    "        r={x.strip() for x in t.split() if x.strip() and not x.startswith('_')}\n"
    "    return sorted(r)\n"
    "def imp(d):\n"
    "    ms=mods(d)\n"
    "    if not ms: return {'ok':None,'error':'no importable module found in the distribution files'}\n"
    "    for x in ms:\n"
    f"        try: r=subprocess.run([sys.executable,'-c','import '+x],capture_output=True,text=True,timeout={IMPORT_TIMEOUT_S})\n"
    "        except subprocess.TimeoutExpired: return {'ok':False,'module':x,'error':'import timed out'}\n"
    "        if r.returncode: return {'ok':False,'module':x,'error':(r.stderr.strip().splitlines() or ['import failed'])[-1][:400]}\n"
    "    return {'ok':True,'module':','.join(ms)}\n"
    "for d in json.loads(sys.argv[1]):\n"
    "    try: o['packages'][d]=m.version(d)\n"
    "    except m.PackageNotFoundError: o['packages'][d]=None\n"
    "    if o['packages'][d] is not None:\n"
    "        try: o['imports'][d]=imp(d)\n"
    "        except Exception as e: o['imports'][d]={'ok':None,'error':'import test could not run: %s'%e}\n"
    "print('ENV_JSON='+json.dumps(o))\n"
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_specs(packages) -> list[dict]:
    """[{spec, dist, extras, clauses}] for a list of requirement strings; ValueError otherwise."""
    if isinstance(packages, str) or not isinstance(packages, list) or not packages:
        raise ValueError("packages must be a non-empty list of requirement strings, e.g. ['ase>=3.23,<4']")
    out = []
    for p in packages:
        m = SPEC_RE.match(p.strip()) if isinstance(p, str) else None
        if not m:
            raise ValueError(f"{p!r} is not a plain requirement (name[extras] and version clauses only, "
                             "e.g. 'ase>=3.23,<4'): no URLs, paths or options")
        out.append({"spec": re.sub(r"\s+", "", p.strip()), "dist": m.group(1),
                    "clauses": re.sub(r"\s+", "", m.group(3) or "")})
    return out


def satisfies(version: str | None, clauses: str) -> bool | None:
    """True/False when `packaging` can tell; None when it is not importable here (presence only)."""
    if version is None:
        return False
    if not clauses:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        return Version(version) in SpecifierSet(clauses)
    except ImportError:
        return None
    except Exception:  # an unparseable installed version: say it does not satisfy
        return False


def _env_json(text: str) -> dict:
    line = next((l for l in text.splitlines() if l.startswith("ENV_JSON=")), None)
    if line is None:
        raise RuntimeError(f"the interpreter check printed no result: {text.strip()[-400:]}")
    return json.loads(line[len("ENV_JSON="):])


def index_sizes(dists: list[str]) -> dict:
    """Top-level wheel sizes from the package index, best effort: {dist: {version, min_mb, max_mb}}
    or {dist: None} when unknown (offline, or HPC_ENV_NO_INDEX set). Dependencies are not counted."""
    out = {d: None for d in dists}
    if os.environ.get(NO_INDEX_ENV):
        return out
    try:
        import httpx
    except ImportError:
        return out
    for d in dists:
        try:
            r = httpx.get(INDEX_URL.format(dist=d), timeout=INDEX_TIMEOUT_S, follow_redirects=True)
            if r.status_code != 200:
                continue
            j = r.json()
            sizes = [f["size"] for f in j.get("urls") or [] if f.get("size")]
            if sizes:
                out[d] = {"version": (j.get("info") or {}).get("version"),
                          "min_mb": round(min(sizes) / 1e6, 1), "max_mb": round(max(sizes) / 1e6, 1)}
        except Exception:
            continue
    return out


def _size(missing: list[dict]) -> dict:
    sizes = index_sizes([s["dist"] for s in missing])
    known = [v for v in sizes.values() if v]
    if len(known) != len(sizes):
        return {"per_package": sizes, "top_level_mb": None,
                "note": "unknown for some packages (no index answer); dependencies not counted"}
    return {"per_package": sizes, "top_level_mb": [round(sum(v["min_mb"] for v in known), 1),
                                                   round(sum(v["max_mb"] for v in known), 1)],
            "note": "range over the latest release's wheels, top-level packages only; dependencies not counted"}


# ---- signing ---------------------------------------------------------------------------------------------
def _canonical(v):
    """A whole-number float as an int, everywhere in the plan. The plan travels back to env_install
    as an MCP tool argument, and that JSON round trip can write 0.0 as 0 (live verlet-e0-1,
    2026-12-04: fpsample's 0.0 MB sizes came back as 0 and an unchanged plan was refused as
    unsigned). Signing the canonical form makes both spellings the same plan."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: _canonical(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_canonical(x) for x in v]
    return v


def _payload(plan: dict) -> bytes:
    return json.dumps(_canonical({k: v for k, v in plan.items() if k != "signature"}), sort_keys=True,
                      separators=(",", ":")).encode()


def sign(plan: dict) -> str:
    return f"{PREFIX}.{hmac.new(submit_guard._key(), _payload(plan), hashlib.sha256).hexdigest()}"


def _valid(plan: dict) -> bool:
    sig = plan.get("signature") if isinstance(plan, dict) else None
    return isinstance(sig, str) and sig.startswith(PREFIX + ".") and hmac.compare_digest(sign(plan), sig)


def _used_path() -> Path:
    return Path(USED_PATH).expanduser()


def _used() -> set:
    try:
        return set(json.loads(_used_path().read_text()))
    except (FileNotFoundError, ValueError):
        return set()


def _mark_used(sig: str) -> None:
    p = _used_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(_used() | {sig})))


# ---- check -----------------------------------------------------------------------------------------------
def _check_local(python: str, dists: list[str]) -> dict:
    p = Path(python).expanduser()
    if not p.is_absolute():
        raise ValueError(f"python must be an absolute path on this machine, not {python!r} "
                         "(a sibling server's *_env tool reports its own)")
    if not (p.exists() and os.access(p, os.X_OK)):
        raise ValueError(f"{p} is not an executable interpreter on this machine")
    r = subprocess.run([str(p), "-c", CHECK_PY, json.dumps(dists)], capture_output=True, text=True,
                       timeout=CHECK_TIMEOUT_S)
    return _env_json(r.stdout + r.stderr)


def _cluster_body(env_script: str, dists: list[str]) -> str:
    return (f"source {env_script} >/dev/null 2>&1; "
            f"python -c {shlex.quote(CHECK_PY)} {shlex.quote(json.dumps(dists))} 2>&1; "
            "if command -v curl >/dev/null 2>&1; then "
            f'c=$(curl -sS -m {probe.INTERNET_TIMEOUT_S} -o /dev/null -w "%{{http_code}}" '
            f'{shlex.quote(probe.INTERNET_URL)} 2>/dev/null); echo "NET_CODE=${{c:-000}}"; '
            "else echo NET_CODE=nocurl; fi; true")


def check(facility: str, packages, target: str = "cluster", code: str | None = None,
          build_id: str | None = None, python: str | None = None, why: str | None = None) -> dict:
    specs = parse_specs(packages)
    dists = [s["dist"] for s in specs]
    out = {"facility": facility, "target": target, "server": {"python": sys.executable, "checkout": str(ROOT)}}
    if target == "local":
        python = python or sys.executable
        got = _check_local(python, dists)
        where = {"host": "this machine", "python": got["python"]}
        internet_ok = None
    elif target == "cluster":
        fac = config.require_facility_configuration(facility)
        if not code:
            raise ValueError("target 'cluster' needs code: packages go only into a recorded build's "
                             "environment (software_registry), never a bare login-node Python")
        if python:
            raise ValueError("python is for target 'local'; on the cluster the build's env_script picks it")
        build = packs.resolve_build(fac.slug, code, build_id)
        text = run_command(fac.slug, f"( {_cluster_body(build['env_script'], dists)} ) </dev/null 2>&1",
                           timeout=CHECK_TIMEOUT_S)
        got = _env_json(text)
        net = next((l.split("=", 1)[1].strip() for l in text.splitlines() if l.startswith("NET_CODE=")), "")
        internet_ok = bool(re.fullmatch(r"\d{3}", net)) and net != "000" and int(net) < 400
        where = {"host": f"{fac.slug} login node", "code": code, "build_id": build["build_id"],
                 "env_script": build["env_script"], "python": got["python"]}
    else:
        raise ValueError("target is 'local' or 'cluster'")
    rows, missing, broken = [], [], []
    for s in specs:
        v = got["packages"].get(s["dist"])
        sat = satisfies(v, s["clauses"])
        imp = (got.get("imports") or {}).get(s["dist"]) if v is not None else None
        row = {"spec": s["spec"], "dist": s["dist"], "version": v, "ok": sat is not False,
               **({"note": "version not compared (packaging not importable here)"} if sat is None else {})}
        if sat is not False and v is not None:
            if imp is None:
                row["import_ok"] = None
                row["import_error"] = "import not tested (the interpreter reported no import result)"
            else:
                row["import_ok"] = imp.get("ok")
                if imp.get("ok") is not True:
                    row["import_error"] = imp.get("error")
                if imp.get("ok") is False:
                    row["ok"] = False
                    broken.append(s["spec"])
        rows.append(row)
        if sat is False:
            missing.append(s)
    out.update({"where": where, "python_version": got.get("version"), "pip": got.get("pip"),
                "packages": rows, "ok": not missing and not broken, "missing": [s["spec"] for s in missing],
                "broken": broken, "plan": None})
    if missing:
        out["plan"] = _plan(facility, target, where, got, missing, internet_ok, why)
    return out


# Where uv's own installer puts it, tried when uv is not on this server's PATH (a kairo server's PATH is the
# machine's hpc_path, which may leave out ~/.local/bin: live-seva-min-1, 2026-11-30).
UV_HOME_SPOTS = ("~/.local/bin/uv", "~/.cargo/bin/uv")


def find_uv(python: str | None = None) -> tuple[str | None, str | None]:
    """(path to uv, how it was found) or (None, None). PATH first, then the target venv's own bin folder
    (uv installed into the venv, next to `python`), then UV_HOME_SPOTS. Never falls back to anything but uv."""
    uv = shutil.which("uv")
    if uv:
        return uv, "PATH"
    if python:
        own = Path(python).parent / "uv"
        if own.is_file() and os.access(own, os.X_OK):
            return str(own), "the target venv's own bin folder (not on the server PATH)"
    for spot in UV_HOME_SPOTS:
        p = Path(os.path.expanduser(spot))
        if p.is_file() and os.access(p, os.X_OK):
            return str(p), f"{spot} (not on the server PATH)"
    return None, None


def _plan(facility, target, where, got, missing, internet_ok, why) -> dict:
    specs = [s["spec"] for s in missing]
    blocked = None
    installer = None
    if target == "local":
        uv, found = find_uv(where["python"])
        if uv:
            argv = [uv, "pip", "install", "--python", where["python"], *specs]
            installer = {"name": "uv", "path": uv, "found": found}
        elif got.get("pip"):
            argv = [where["python"], "-m", "pip", "install", *specs]
            installer = {"name": "pip", "path": where["python"], "found": "the target interpreter"}
        else:
            searched = os.environ.get("PATH", "")
            argv, blocked = None, (
                f"no installer: uv is not on the server PATH ({searched}) nor in "
                f"the target venv's bin folder nor in {', '.join(UV_HOME_SPOTS)}, and {where['python']} has no pip. Fix: add uv's folder "
                "(e.g. ~/.local/bin) to hpc_path in the kairo machine's ~/.kairo/machine.json, "
                "relaunch, and run env_check again")
        command = shlex.join(argv) if argv else None
    else:
        argv = None
        command = f"source {where['env_script']} && python -m pip install {' '.join(shlex.quote(s) for s in specs)}"
        if not got.get("pip"):
            blocked = f"{where['build_id']}'s environment has no pip ({where['python']}): install by hand"
        elif internet_ok is False:
            blocked = (f"{facility}'s login node has no internet: install by hand through a wheelhouse "
                       "(download here, fs_upload, pip install --no-index --find-links)")
    plan = {"facility": facility, "target": target, "where": where, "packages": specs, "argv": argv,
            "command": command, "installer": installer, "size": _size(missing), "why": why or "",
            "made": now(), "blocked": blocked}
    if not blocked:
        plan["signature"] = sign(plan)
    plan["notice"] = notice(plan)
    plan["signature"] = plan.get("signature")
    return plan


def notice(plan: dict) -> str:
    """The plain-text notice the human sees (also in the kairo hook's ask)."""
    w = plan["where"]
    where = (f"{w['host']}, {w.get('build_id')} (source {w.get('env_script')}, {w.get('python')})"
             if plan["target"] == "cluster" else f"{w['host']}, {w['python']}")
    size = plan["size"]
    # :g so that a number coming back from the client as 12 instead of 12.0 reads the same (install()
    # compares this text)
    big = (f"{size['top_level_mb'][0]:g}-{size['top_level_mb'][1]:g} MB ({size['note']})" if size.get("top_level_mb")
           else "unknown: the package index gave no size (offline, or not asked); dependencies not counted")
    lines = [f"Missing software: {', '.join(plan['packages'])}",
             f"Where: {where}", f"How big: {big}",
             f"Command: {plan['command'] or '(none)'}"]
    inst = plan.get("installer") or {}
    if inst.get("found", "PATH") not in ("PATH", "the target interpreter"):
        lines.append(f"Installer: {inst['name']} found at {inst['found']}")
    if plan.get("why"):
        lines.append(f"Needed for: {plan['why']}")
    lines.append(f"Blocked: {plan['blocked']}" if plan.get("blocked")
                 else "Nothing is installed until a human says yes to env_install with this plan.")
    return "\n".join(lines)


# ---- install ---------------------------------------------------------------------------------------------
def _signed_part(plan: dict) -> dict:
    return {k: v for k, v in plan.items() if k != "notice"}


def install(facility: str, plan: dict) -> dict:
    if not isinstance(plan, dict):
        raise ValueError("plan must be the plan object env_check returned, unchanged")
    body = _signed_part(plan)
    if plan.get("blocked"):
        raise ValueError(f"env_install refused: this plan is blocked ({plan['blocked']}); a human installs by hand")
    if not _valid(body):
        raise ValueError("env_install refused: the plan has no valid signature (edited, or not from env_check). "
                         "Run env_check again and pass its plan unchanged.")
    # the notice is what the human said yes to and is not itself signed: it
    # must be exactly the one the signed fields produce
    if plan.get("notice") != notice(body):
        raise ValueError("env_install refused: the plan's notice does not match the signed plan (edited or "
                         "missing), so the yes may not cover what would run. Run env_check again, show its "
                         "notice and ask again.")
    if body.get("facility") != facility:
        raise ValueError(f"env_install refused: the plan was made for facility {body.get('facility')!r}, "
                         f"not {facility!r}")
    made = datetime.fromisoformat(body["made"])
    if (datetime.now(timezone.utc) - made).total_seconds() > PLAN_TTL_S:
        raise ValueError("env_install refused: the plan is older than 24 h; run env_check again")
    if body["signature"] in _used():
        raise ValueError("env_install refused: this plan was already used (one plan per install attempt, "
                         "each with its own yes); run env_check again for a new plan")
    _mark_used(body["signature"])
    t0 = time.time()
    if body["target"] == "local":
        r = subprocess.run(body["argv"], capture_output=True, text=True, timeout=INSTALL_TIMEOUT_S)
        exit_code, text = r.returncode, (r.stdout + r.stderr)
    else:
        try:
            text, exit_code = run_command(facility, f"( {body['command']} ) </dev/null 2>&1",
                                          timeout=INSTALL_TIMEOUT_S), 0
        except RuntimeError as e:
            text, exit_code = str(e), 1
    w = body["where"]
    after = check(facility, body["packages"], target=body["target"], code=w.get("code"),
                  build_id=w.get("build_id"), python=w["python"] if body["target"] == "local" else None)
    after.pop("plan", None)
    restart = None
    if body["target"] == "local" and os.path.realpath(w["python"]) != os.path.realpath(sys.executable):
        restart = ("a running server on that interpreter may need a restart before it imports the new "
                   "packages: re-check with its *_env tool; if it still says missing, restart it (a kairo "
                   "run: tools/kairo_claude.sh <run> resume)")
    return {"ok": exit_code == 0 and after["ok"], "ran": body["command"], "exit_code": exit_code,
            "seconds": round(time.time() - t0, 1), "output_tail": text.strip().splitlines()[-40:],
            "after": {k: after[k] for k in ("ok", "packages", "missing", "where")}, "restart": restart}
