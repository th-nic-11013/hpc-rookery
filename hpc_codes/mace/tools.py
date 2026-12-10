"""mace_check_build: the recorded MACE build and the pack's foundation models, checked on the login node.

Read-only, like cp2k_check_build: the env script sources, mace-torch imports at the recorded
version, and each model of the pack's model table (MACE_MODELS) is there with its recorded
sha256, its float32 copy and its replay data. kairo's S0 gate for a MACE run.
"""
import base64

from hpc_agent_core import config
from hpc_codes import packs, probe
from hpc_codes.cp2k.tools import _home_path, _run_with_exit


# L7-PIN (Spark, 2026-12-09): mace-torch 0.3.15 imported fine, but metatrain 2026.4.1 pins mace-torch <0.3.15, and
# the L2 exports failed (lr_params_factors) after a 13 h fine-tune. A pip-check over the venv's installed metadata
# (no pip needed: uv venvs have none; packaging is a dependency of torch's stack): every installed distribution's
# requirements, and those of each extra whose packages are all installed (metatrain[mace]), must hold.
# Read-only; prints DEPS_BAD=<what> per conflict, then DEPS=ok|bad (unchecked without packaging).
_DEPS_CHECK = """
import importlib.metadata as md
try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name as cn
except Exception:
    print("DEPS=unchecked"); raise SystemExit
dists = [d for d in md.distributions() if d.metadata["Name"]]
have = {cn(d.metadata["Name"]): d.version for d in dists}
bad = []
for d in dists:
    reqs = []
    for s in d.requires or []:
        try:
            reqs.append(Requirement(s))
        except Exception:
            pass
    base = [r for r in reqs if not r.marker or r.marker.evaluate({"extra": ""})]
    used = []
    for e in d.metadata.get_all("Provides-Extra") or []:
        er = [r for r in reqs if r not in base and r.marker and r.marker.evaluate({"extra": e})]
        if er and all(cn(r.name) in have for r in er):
            used += er
    for r in base + used:
        v = have.get(cn(r.name))
        if v is None:
            if r in base:
                bad.append(f"{d.metadata['Name']} {d.version} requires {r}, not installed")
        elif r.specifier and not r.specifier.contains(v, prereleases=True):
            bad.append(f"{d.metadata['Name']} {d.version} requires {r}, has {v}")
for b in sorted(set(bad)):
    print("DEPS_BAD=" + b)
print("DEPS=" + ("bad" if bad else "ok"))
"""


def _deps_line() -> str:
    """The shell line running _DEPS_CHECK with the sourced env's python (base64, so no shell quoting)."""
    b64 = base64.b64encode(_DEPS_CHECK.encode()).decode()
    return (f"python -c \"import base64; exec(base64.b64decode('{b64}').decode())\" 2>&1 "
            "| grep -E '^DEPS(_BAD)?=' || echo DEPS=failed")


def _f32_copy(model: str) -> str:
    """The float32 copy saved next to a model (model.float(); the fine-tune skill's convention)."""
    return model[:-len(".model")] + "-f32.model" if model.endswith(".model") else model + "-f32"


def check_build(facility: str, build_id: str | None = None, model: str | None = None) -> dict:
    vals = packs.pack_values(facility, "mace")
    config.require_facility_configuration(facility)
    build = packs.resolve_build(facility, "mace", build_id)
    table = vals.get("MACE_MODELS") or {}
    if model is not None and model not in table:
        raise ValueError(f"model {model!r} is not in {facility}'s MACE model table; known: "
                         f"{', '.join(sorted(table)) or 'none'}")
    names = [model] if model else sorted(table)
    env = _home_path(build["env_script"])
    lines = [f"[ -f {env} ] && echo ENV=ok || echo ENV=missing",
             f"source {env} >/dev/null 2>&1",
             'echo "PY=$(command -v python)"',
             "python -c \"import mace, torch; print('MACE=' + mace.__version__); "
             "print('TORCH=' + torch.__version__); print('CUDA=' + str(torch.version.cuda))\" 2>&1 "
             "| grep -E '^(MACE|TORCH|CUDA)=' || echo IMPORT=failed",
             _deps_line()]
    for i, name in enumerate(names):
        m = table[name]
        path = _home_path(m["model"])
        f32 = _home_path(_f32_copy(m["model"]))
        lines.append(f"[ -f {path} ] && echo M{i}_SHA=$(sha256sum {path} | cut -d' ' -f1) || echo M{i}_SHA=missing")
        lines.append(f"[ -f {f32} ] && echo M{i}_F32=ok || echo M{i}_F32=missing")
        rp = (m.get("replay") or {}).get("path")
        if rp:
            lines.append(f"[ -f {_home_path(rp)} ] && echo M{i}_REPLAY=$(wc -c < {_home_path(rp)} | tr -d ' ') "
                         f"|| echo M{i}_REPLAY=missing")
    # importing torch on a cold login node can take tens of seconds
    _, out = _run_with_exit(facility, "; ".join(lines), timeout=180)
    get = lambda key: next((l.split("=", 1)[1].strip() for l in out if l.startswith(key + "=")), "")
    version = get("MACE") or None
    problems = []
    if get("ENV") != "ok":
        problems.append(f"env script {build['env_script']} is missing")
    if not version:
        problems.append("mace-torch does not import after sourcing the env script")
    elif version != str(build.get("version")):
        problems.append(f"mace-torch {version} imports, the record says {build.get('version')}")
    conflicts = [l.split("=", 1)[1].strip() for l in out if l.startswith("DEPS_BAD=")]
    deps = get("DEPS")
    deps_ok = True if deps == "ok" else False if deps == "bad" or conflicts else None
    if deps_ok is False:
        problems.append("dependency conflicts in the venv (pip check): " + "; ".join(conflicts or [deps]))
    models = {}
    for i, name in enumerate(names):
        m = table[name]
        sha = get(f"M{i}_SHA")
        row = {"model": m["model"], "dtype": m.get("dtype"), "model_ok": sha not in ("", "missing"),
               "sha256_ok": (sha == m["sha256"]) if m.get("sha256") and sha not in ("", "missing") else None,
               "f32_copy": _f32_copy(m["model"]), "f32_copy_ok": get(f"M{i}_F32") == "ok"}
        if not row["model_ok"]:
            problems.append(f"{name}: model file {m['model']} is missing")
        elif row["sha256_ok"] is False:
            problems.append(f"{name}: {m['model']} has sha256 {sha[:12]}..., the table says {m['sha256'][:12]}...")
        rp = (m.get("replay") or {}).get("path")
        if rp:
            size = get(f"M{i}_REPLAY")
            want = (m.get("replay") or {}).get("bytes")
            row["replay"] = rp
            row["replay_ok"] = size.isdigit() and (want is None or int(size) == int(want))
            if not row["replay_ok"]:
                problems.append(f"{name}: replay data {rp} is " + ("missing" if not size.isdigit() else
                                f"{size} bytes, the table says {want}"))
        models[name] = row
    guard = probe.guard_fields(facility)
    return {"ok": not problems, "build_id": build["build_id"], "env_script_ok": get("ENV") == "ok",
            "python_path": get("PY") or None, "mace_version": version, "torch_version": get("TORCH") or None,
            "torch_cuda": get("CUDA") or None, "deps_ok": deps_ok, "dependency_conflicts": conflicts,
            "models": models, "problems": problems,
            # informational (not part of ok), as cp2k_check_build
            "guard_budget_present": guard["budget_present"],
            "guard_budget_core_hours": guard["budget_core_hours"]}
