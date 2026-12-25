"""hpc_codes MCP tools: build tests (prose -> tools).

The build skills' cheapest tests are tools: one command on the login node
against a recorded build, returning pass/fail and the test level it earned.
Nothing here installs, builds, submits or records. Physics tests (H2O-32,
regtest, melt reference) are jobs and stay in the build skills.
"""
from hpc_codes import build_check
from hpc_codes.mcp_tools import _tool


@_tool
def cp2k_smoke_build(facility: str, build_id: str | None = None) -> dict:
    """Check that the recorded CP2K build starts (`cp2k.psmp --version`).
    It runs no calculation: a pass is level "version", not "smoke". Never
    runs H2O-32 or the regtest suite (those are jobs); never installs.

    Returns {"level": "version", "passed": bool, "detail", "binary",
    "warnings"}.

    Args:
        facility: Facility slug. See get_facilities().
        build_id: a software_registry build_id; omit for the default build.
    """
    return build_check.smoke(facility, "cp2k", build_id=build_id)


@_tool
def lammps_smoke_build(facility: str, build_id: str | None = None) -> dict:
    """Run a 256-atom Lennard-Jones melt (100 steps, one process) with the
    recorded LAMMPS build, in a scratch folder under $TMPDIR that it removes,
    after `lmp -h`: a pass also needs the facility's pair style
    (LAMMPS_PAIR_STYLE) in the binary: metatomic, or mliap with the KOKKOS,
    ML-IAP and PYTHON packages. When the binary's KOKKOS has only the CUDA
    backend the melt is skipped (no GPU on the login node): the level is then
    "version" and a warning says so. Does not load an ML potential. Never
    runs the melt reference benchmark; never submits; never installs anything.

    Returns {"level": "smoke" | "version", "passed": bool, "detail",
    "binary", "pair_style", "pair_style_ok", "warnings"}.

    Args:
        facility: Facility slug. See get_facilities().
        build_id: a software_registry build_id; omit for the default build.
    """
    return build_check.smoke(facility, "lammps", build_id=build_id)


@_tool
def mace_smoke_build(facility: str, build_id: str | None = None) -> dict:
    """Import torch and mace in the recorded build's environment. It loads
    and evaluates no model: a pass is level "import" (mace_check_build checks
    model files). Never fine-tunes or trains; never installs anything.

    Returns {"level": "import", "passed": bool, "detail", "binary",
    "warnings"}.

    Args:
        facility: Facility slug. See get_facilities().
        build_id: a software_registry build_id; omit for the default build.
    """
    return build_check.smoke(facility, "mace", build_id=build_id)
