"""What several checks share. Everything else a check needs is in its own file.

ROOT is the repo root and TESTS the tests/ folder (the old checks' Path(__file__) roots).
"""
import contextlib
import os
import pathlib
import subprocess

from hpc_agent_core import config
from hpc_agent_core.models import JobAttributes, JobSpec, ResourceSpec

ROOT = pathlib.Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"

# the code-pack and docs tools the hpc server serves (hpc-codes-mcp and
# hpc-docs-mcp, their old standalone servers, are removed)
CODES_TOOLS = ['campaign_status', 'cp2k_bench_dryrun', 'cp2k_bench_input', 'cp2k_bench_parse', 'cp2k_bench_records',
               'cp2k_check_build', 'cp2k_check_input', 'cp2k_kinds', 'cp2k_record_from_run',
               'mace_check_build',
               'launch_plan', 'records_append', 'records_check', 'records_query',
               'records_summarise_timings', 'facility_probe', 'machine_probe', 'lammps_bench_records',
               'env_check', 'env_install', 'prep_plan', 'prep_install', 'records_from_build',
               'cp2k_smoke_build', 'lammps_smoke_build', 'mace_smoke_build']
DOCS_TOOLS = ['list_doc_sections', 'read_doc_section', 'search_docs']


@contextlib.contextmanager
def no_user_config(slug: str):
    """Point a facility's config at a path that doesn't exist.

    Without this, checks covering "the user hasn't configured X yet" only
    run on a machine that genuinely hasn't — so they silently pass on a
    developer's fully-configured laptop and on nobody's CI. Forcing the
    unconfigured state makes those paths deterministic everywhere.
    """
    var = f"{config.get_facility(slug).env_prefix}_CONFIG"
    previous = os.environ.get(var)
    os.environ[var] = "/nonexistent/conformance-forced-missing.json"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = previous


def public_facilities() -> list:
    """The registered facilities this checkout publishes: every one except
    those loaded from HPC_ROOKERY_FACILITY_PATH, which get no plugin,
    marketplace entry or table row (PORTING.md §4a). A check of the
    generated, published files enumerates these, not list_facilities()."""
    import hpc_mcp
    return [f for f in config.list_facilities() if f.slug not in hpc_mcp.EXTRA_FACILITIES]


def bare_spec() -> JobSpec:
    """A minimal spec with everything optional left blank — what
    apply_defaults() is supposed to complete."""
    return JobSpec(
        name="conformance",
        executable="echo ok",
        resources=ResourceSpec(node_count=1, processes_per_node=1),
        attributes=JobAttributes(duration=300),
    )


def run_defaults_validate_render(backend):
    """The exact sequence submit_job runs. Either it produces a usable
    script, or it raises a ValueError that tells the user what to set —
    never an AttributeError/TypeError from a half-completed spec."""
    spec = bare_spec()
    try:
        backend.apply_defaults(spec)
        backend.validate_spec(spec)
    except ValueError as e:
        msg = str(e)
        assert len(msg) > 40, f"error too terse to act on: {msg!r}"
        # Must tell the user what to do about it, not just what's wrong.
        assert any(w in msg.lower() for w in ("set ", "configure", "use ")), \
            f"error doesn't tell the user what to do: {msg!r}"
        return
    script = backend.render_script(spec)
    assert script.startswith("#!"), "rendered script has no shebang"
    assert "echo ok" in script, "rendered script lost the executable"


_GNUBIN = ("/opt/homebrew/opt/findutils/libexec/gnubin",
           "/usr/local/opt/findutils/libexec/gnubin")


def _gnu_env():
    """The environment for local_run_command: the clusters have GNU find
    (-regextype, -printf), macOS does not, so there Homebrew's findutils
    goes first on PATH when it is installed (the tools' commands stay GNU,
    as on the clusters)."""
    env = dict(os.environ)
    env["COPYFILE_DISABLE"] = "1"   # macOS tar: no ._ AppleDouble files in archives (GNU tar writes none)
    probe = subprocess.run(["find", "--version"], env=env, capture_output=True, text=True)
    if "GNU" in probe.stdout:
        return env
    for d in _GNUBIN:
        if os.path.exists(os.path.join(d, "find")):
            env["PATH"] = d + os.pathsep + env.get("PATH", "")
            return env
    return env   # no GNU find: checks whose command needs it fail (brew install findutils)


def local_run_command(facility, cmd, timeout=None):
    """middleware.run_command's contract, run in a local bash: the same
    payload (cd "$HOME" first), stdout back, RuntimeError on failure.
    Only read-only commands reach it (the cp2k_* tools)."""
    out = subprocess.run(["bash", "-c", 'cd "$HOME" && ' + cmd], env=_gnu_env(),
                         capture_output=True, text=True, timeout=120)
    if out.returncode:
        raise RuntimeError(out.stderr or out.stdout)
    return out.stdout


def linux_shims(where) -> str:
    """A folder of stand-ins for the GNU/Linux commands the cluster scripts call but macOS lacks
    (`timeout`, `lscpu`), for checks that run those scripts locally; on Linux the folder stays empty.
    Returns the folder, to put first on PATH. `timeout N cmd ...` runs cmd without a limit."""
    import pathlib, shutil
    d = pathlib.Path(where)
    d.mkdir(parents=True, exist_ok=True)
    stubs = {"timeout": ('#!/bin/bash\nwhile [ "${1#-}" != "$1" ]; do case $1 in -k|-s) shift 2;; *) shift;; esac; done\n'
                        'shift\nexec "$@"\n'), "lscpu": "#!/bin/bash\necho 'CPU(s): 8'\n"}
    for name, body in stubs.items():
        if shutil.which(name) is None:
            (d / name).write_text(body)
            (d / name).chmod(0o755)
    return str(d)
