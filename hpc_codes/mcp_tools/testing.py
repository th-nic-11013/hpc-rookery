"""hpc_codes MCP tools: build tests (prose -> tools).

The build skills' tests are tools now: one tiny input, run once against a
finished build's env, returning pass/fail counts. Mocked in checks (the
checks never hit SSH). Nothing here installs, builds or records; each never
runs more than the named smoke.
"""
from hpc_codes import build_check
from hpc_codes.mcp_tools import _tool


@_tool
def cp2k_smoke_build(facility: str, build_id: str | None = None) -> dict:
    """Run CP2K's tiny smoke test (H2O-32 single-point on 1 rank) on the
    recorded build and report pass/fail. Read-only apart from a scratch
    directory this tool creates under $TMPDIR and cleans up. Never runs
    the regtest suite (that is a job); never installs anything.

    Returns {"level": "smoke", "passed": bool, "detail", "energy_ry",
    "seconds"}.

    Args:
        facility: Facility slug. See get_facilities().
        build_id: a software_registry build_id; omit for the default build.
    """
    return build_check.smoke(facility, "cp2k", build_id=build_id)


@_tool
def lammps_smoke_build(facility: str, build_id: str | None = None) -> dict:
    """Run LAMMPS's tiny smoke test (a 2-atom Lennard-Jones run, a few
    hundred steps) on the recorded build and report pass/fail. Read-only
    apart from a scratch directory under $TMPDIR. Never runs the melt
    reference benchmark; never installs anything.

    Returns {"level": "smoke", "passed": bool, "detail", "seconds"}.

    Args:
        facility: Facility slug. See get_facilities().
        build_id: a software_registry build_id; omit for the default build.
    """
    return build_check.smoke(facility, "lammps", build_id=build_id)


@_tool
def mace_smoke_build(facility: str, build_id: str | None = None) -> dict:
    """Run MACE's tiny smoke test (import + one model evaluation on a single
    water molecule) on the recorded build and report pass/fail. Read-only
    apart from a scratch directory under $TMPDIR. Never fine-tunes or trains;
    never installs anything.

    Returns {"level": "import", "passed": bool, "detail", "seconds"}.

    Args:
        facility: Facility slug. See get_facilities().
        build_id: a software_registry build_id; omit for the default build.
    """
    return build_check.smoke(facility, "mace", build_id=build_id)
