"""hpc_codes MCP tools: env.

What software a run needs, checked (env_check, read-only) and installed only on
a signed plan with a human's yes (env_install). See hpc_codes/env.py.
"""
from hpc_codes import env
from hpc_codes.mcp_tools import _tool


@_tool
def env_check(facility: str, packages: list[str], target: str = "cluster", code: str | None = None,
              build_id: str | None = None, python: str | None = None, why: str | None = None) -> dict:
    """Check that Python packages are installed, read-only; for the missing
    ones, return a signed install plan and a plain notice for the human.
    Nothing is installed: env_install does that, only with this plan and the
    human's yes.

    - target "cluster": the environment of a build recorded in
      software_registry for `code` (its env_script is sourced on the login
      node; build_id picks a non-default build). Also checks the login node's
      internet: without it the plan is blocked (install by hand).
    - target "local": an interpreter on this machine: `python`, an absolute
      path (a sibling server's yagura_env / hyogo_env reports its own), else
      this server's own.

    Returns {"facility", "target", "server": {python, checkout} (this
    server's own interpreter and checkout), "where", "python_version", "pip",
    "packages": [{spec, dist, version, ok}], "ok", "missing", "plan"}. plan is
    null when nothing is missing, else {"packages", "where", "command" (the
    exact command), "argv" (local), "size" (top-level wheel MB from the
    package index, or unknown), "why", "made", "blocked" (why it can't be
    installed by a tool, or null), "signature" (null when blocked), "notice"
    (the text to show the human)}. Show the notice and ask before
    env_install; never install another way.

    Args:
        facility: Facility slug, e.g. "hokusai". See get_facilities().
        packages: requirement strings, e.g. ["ase>=3.23,<4", "spglib>=2.1"]
            (name, extras and version clauses only).
        target: "cluster" (default) or "local".
        code: for target "cluster": the code whose recorded build's
            environment gets the packages, e.g. "mace".
        build_id: a software_registry build_id; omit for the default build.
        python: for target "local": the interpreter's absolute path.
        why: what the packages unlock (tool names, stage), shown in the notice.
    """
    return env.check(facility, packages, target=target, code=code, build_id=build_id, python=python, why=why)


@_tool
def env_install(facility: str, plan: dict) -> dict:
    """Install the packages of one signed env_check plan, exactly its command,
    then check again. Needs the human's yes first (a guarded tool: show the
    plan's notice and ask). Refused when the plan or its notice was edited,
    is not from env_check, is blocked, is older than 24 h, or was used before: every
    install attempt is a new env_check plan and a new yes. A cluster plan
    installs only into a recorded build's environment. The signature does
    not stop an agent with shell access, which can read the key.

    Returns {"ok" (the command exited 0 and the re-check finds every
    package), "ran", "exit_code", "seconds", "output_tail" (last 40 lines),
    "after": {ok, packages, missing, where}, "restart" (for a local
    interpreter another server runs: how to make that server see the new
    packages, or null)}.

    Args:
        facility: Facility slug, the plan's facility.
        plan: the plan object env_check returned, unchanged.
    """
    return env.install(facility, plan)
