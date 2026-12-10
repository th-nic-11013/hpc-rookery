"""The MACE code pack's tools."""
from hpc_codes.mace import tools as mace
from hpc_codes.mcp_tools import _tool


@_tool
def mace_check_build(facility: str, build_id: str | None = None, model: str | None = None) -> dict:
    """Check that the recorded MACE build and the pack's foundation models
    are ready on the cluster, before a fine-tune or an MLMD run: the env
    script exists and sources, mace-torch imports at the recorded version
    (with torch and its CUDA), the venv's installed packages agree with
    each other's requirements (a pip check, extras whose packages are all
    installed included: metatrain[mace] pins mace-torch), and each model of the facility's MACE model
    table is there with its recorded sha256, its float32 copy
    (<model>-f32.model, for float32 training) and its replay data (the
    recorded size). Read-only, no permission step needed.

    Returns {"ok" (build and every checked model fine; a missing float32
    copy is reported, not part of ok), "build_id", "env_script_ok",
    "python_path", "mace_version", "torch_version", "torch_cuda",
    "deps_ok" (null: not checked, packaging missing), "dependency_conflicts",
    "models": {name: {model, dtype, model_ok, sha256_ok, f32_copy,
    f32_copy_ok, replay, replay_ok}}, "problems", "guard_budget_present",
    "guard_budget_core_hours"}.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        build_id: a software_registry build_id; omit for the default build.
        model: one name of the model table (e.g. "mace-matpes-r2scan-0");
            omit to check them all.
    """
    return mace.check_build(facility, build_id, model)
