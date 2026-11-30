"""hpc_codes MCP tools: raspa (RASPA3 Monte Carlo: GCMC, TMMC, placement).

hpc_codes/server.py loads every module in this folder. A new raspa tool goes here.
Inputs and output parsing are hyogo's (raspa_make_input, raspa_parse_output).
"""
from hpc_codes import build_check
from hpc_codes.mcp_tools import _tool


@_tool
def raspa_check_build(facility: str, build_id: str | None = None) -> dict:
    """Check that a recorded RASPA3 build still works on the cluster: its
    env script exists, <install_path>/bin/raspa3 is there with no shared
    library missing (ldd; the MKL shim for BLAS/LAPACK), RASPA_DIR (force
    fields and molecules) exists after sourcing the env script, and the
    installed RPM's version matches the record. Read-only, no permission
    step needed. kairo's E0 calls it for a run with code raspa.

    Returns {"ok", "build_id", "env_script_ok", "binary", "version",
    "raspa_dir", "raspa_dir_ok", "missing_libs", "warnings"}.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        build_id: a software_registry build_id (code raspa); omit for the
            default build.
    """
    return build_check.raspa_check_build(facility, build_id)
