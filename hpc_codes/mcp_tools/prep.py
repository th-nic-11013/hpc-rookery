"""hpc_codes MCP tools: prep.

prep_plan (read-only) picks an install route for a code on a machine from the
route table + the machine_probe facts and writes a signed plan.
prep_install runs exactly that plan, once, after the human's yes (D1), and
only for package installs: a build route's plan is blocked (not run yet).
Nothing is ever installed without that one yes; see hpc_codes/prep.py.
"""
from hpc_codes import prep
from hpc_codes.mcp_tools import _tool


@_tool
def prep_plan(facility: str, code: str, machine: dict, target: str | None = None) -> dict:
    """Suggest an install route for `code` on this machine and write a
    signed plan. Read-only: nothing is installed. The route comes from the
    code's route table (hpc_codes/routes/<code>.yaml) matched against the
    `machine` facts (from machine_probe or facility_probe). The plan is
    what you show the human before asking for their one yes; nothing else
    installs.

    Returns {"facility", "kind": "prep", "code", "version", "route",
        "route_id", "work" ("package" or "build"), "target", "why",
        "script" (the exact command),
        "cores", "time_s", "disk_mb", "download_mb", "made",
        "blocked" (why a human must do it, or null), "signature" (null when
        blocked), "notice" (the text to show the human)}.

    A build route's plan is always blocked and unsigned: show it, and leave
    the build to the user.

    Plan the install only on the human's yes: show the notice, then call
    prep_install with this plan object unchanged.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        code: code to install, e.g. "cp2k", "lammps", "mace".
        machine: the `machine` dict from machine_probe / facility_probe
            (arch, cpu, toolchain, gpus, scheduler, ...).
        target: "local" (this machine), "job" (inside a job), "login" (the
            facility's login node). Leave it out to take it from the facts:
            the facility's `prep` fact, else job for a build on a cluster,
            else login. "local" is refused for a cluster.
    """
    return prep.plan(facility, code, machine, target=target)


@_tool
def prep_install(facility: str, plan: dict) -> dict:
    """Run one signed prep_plan's script, once. Needs the human's yes first
    (a guarded tool: show the plan's notice and ask). Runs package installs
    only, never a build. The signature does not stop an agent with shell
    access, which can read the key. Refused when the plan
    or its notice was edited, is not from prep_plan, is blocked, is older than 24 h, or
    was used before: every install attempt is a new prep_plan plan and a new
    yes (D1).

    Returns {"ok" (the script's exit code), "ran", "exit_code", "seconds",
        "output_tail" (last 40 lines), "notes"}. The build's check and
    record are a separate step (build_check, records_from_build).

    Args:
        facility: Facility slug, the plan's facility.
        plan: the plan object prep_plan returned, unchanged.
    """
    return prep.install(facility, plan)
