"""Remote-execution layer: all cluster interaction funnels through here.

Built on remotemanager's Computer.cmd (a direct SSH exec, ~0.6s per call).
Three conventions are enforced in one place:

- Commands run under a login shell (the scheduler's own configuration is
  usually only visible through the login environment; a bare non-login
  shell often can't find it).
- The working directory is the user's home, so relative paths behave the
  way users expect.
- Commands and file contents travel base64-encoded, so arbitrary quoting
  survives the SSH layer intact.
- Non-zero exit codes raise RuntimeError so FastMCP surfaces a clean tool
  error; callers never need to parse error text from the return value.

Every function here takes an explicit `facility` (a config.Facility or its
slug) as its first argument — this one process serves every onboarded
facility, so there is no process-wide "the" cluster to talk to. Nothing in
this module touches config or SSH at import time — get_frontend() is built
lazily, on first use, inside a tool call. This is a deliberate invariant:
the MCP server must never fail to start because one facility's config is
missing or malformed; only an individual tool call that actually needs SSH
for that facility should fail, with a clear message pointing at the
configuring skill.

Extending this: a facility cannot edit this file. get_frontend()'s
Computer() construction (login-shell template, bash submitter, python3) is
a fixed default; if a facility genuinely needs different connection
parameters, set them via config.register_facility(computer_defaults=...) —
see config.COMPUTER_OPTION_NAMES for the full set.
"""
import base64
import contextlib
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from remotemanager import Computer

from hpc_agent_core import config
from hpc_agent_core.config import Facility

# Cap what a single call can pour into the MCP context.
OUTPUT_LIMIT_BYTES = 200_000

#: Hosts remotemanager's URL.is_local treats as local (no ssh at all, per
#: URL.ssh returning ""). Kept here too so doctor.py and facilities can
#: label output correctly without importing remotemanager directly.
LOCAL_HOSTS_PREFIX = "127."
LOCAL_HOST = "localhost"


def is_local_host(host: str) -> bool:
    """True if host resolves to a purely local connection (no SSH at all).

    Mirrors remotemanager.connection.url.URL.is_local's exact check
    (host == "localhost" or host.startswith("127.")) without importing
    URL directly — this is a plain string check, not a live connection
    property, so duplicating the two-line condition is simpler than
    constructing a Computer just to ask it.
    """
    return host == LOCAL_HOST or host.startswith(LOCAL_HOSTS_PREFIX)


def norm_path(path: str) -> str:
    """Normalize a leading home-directory shorthand to a relative path.

    run_command sets CWD to $HOME, so relative paths already resolve there.
    Scheduler directives are not shell-evaluated, while shell renderers may
    quote paths and suppress expansion.  Therefore accept the conventional
    home forms (``~``, ``$HOME``, and ``${HOME}``) and turn them into paths
    relative to that known working directory instead of emitting a literal
    dollar sign or tilde.
    """
    if path in ("~", "$HOME", "${HOME}"):
        return "."
    for prefix in ("~/", "$HOME/", "${HOME}/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    return path


def quote_path(path: str) -> str:
    """shlex.quote a remote path after normalizing a leading ~."""
    return shlex.quote(norm_path(path))


def get_frontend(facility: "Facility | str") -> Computer:
    """The Computer targeting `facility`'s login node (or the local host, if
    config.ssh_host(facility) is "localhost"/"127.*" — remotemanager's
    URL.is_local already routes that case to a bare local shell with no ssh
    subprocess at all; no transport-layer change is needed here for it).

    Deliberately NOT cached (it was, via @lru_cache, until this was found to
    be pure staleness risk for no benefit — Computer.cmd() already does a
    fresh SSH exec per call with no persistent connection state on the
    object, so caching only meant a config file edit wasn't picked up until
    the whole MCP server restarted). Reconstructing it is cheap: two config
    reads plus a plain constructor call, negligible next to the network
    round-trip callers make immediately after.

    Every remotemanager.Computer constructor option is supported here, not
    just the four (template/host/submitter/python) every facility happened
    to share so far — see config.COMPUTER_OPTION_NAMES and
    config.computer_kwargs(). A facility that needs something different
    (a non-bash shell, a longer timeout, a specific keyfile, ...) sets it
    via register_facility(computer_defaults=...); it does not need to touch
    this function.
    """
    fac = config.resolve(facility)
    modern_rsync = _prefer_modern_rsync()
    kwargs = config.computer_kwargs(fac)
    # A host that never answers used to hang ssh past the transport's ~30 s
    # wait, which then read as "the cluster was reached, the command is slow"
    # (2026-11-25). ConnectTimeout makes it fail inside the wait with ssh's
    # own exit 255, and run_command then probes for the reason.
    if "connecttimeout" not in str(kwargs.get("ssh_insert", "")).lower():
        kwargs["ssh_insert"] = f"{kwargs.get('ssh_insert', '')} -o ConnectTimeout={SSH_CONNECT_TIMEOUT_S}".strip()
    if modern_rsync:
        return Computer(host=config.ssh_host(fac), **kwargs)
    # No rsync >= 3 anywhere: remotemanager still builds (and version-checks)
    # an rsync transport inside every Computer, so without this every tool
    # failed, not just transfers. Build it with the check off; _make_transport
    # then hands file transfers to scp.
    # import_module: the package re-exports the class under the module's name
    import importlib
    rm_rsync = importlib.import_module("remotemanager.transport.rsync")
    saved, rm_rsync.RSYNC_MIN_VERSION = rm_rsync.RSYNC_MIN_VERSION, "0.0.0"
    try:
        return Computer(host=config.ssh_host(fac), **kwargs)
    finally:
        rm_rsync.RSYNC_MIN_VERSION = saved


#: remotemanager needs rsync >= 3.0 (it runs plain `rsync`, from PATH).
#: macOS's /usr/bin/rsync is 2.6.9, or Apple's openrsync, which reports
#: itself "2.6.9 compatible"; with /usr/bin ahead of Homebrew on the server's
#: PATH, every hpc tool failed (AL-14, 2026-11-20). These folders are
#: searched after PATH for a newer one.
RSYNC_MIN = (3, 0, 0)
RSYNC_EXTRA_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
_RSYNC_IN_USE: bool | None = None
#: The private folder whose only file is an `rsync` link (see _prefer_modern_rsync).
RSYNC_SHIM_DIR = Path(tempfile.gettempdir()) / f"hpc-rookery-rsync-{os.getuid()}"


def _rsync_version(path: str | None) -> tuple[int, int, int] | None:
    if not path:
        return None
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True,
                             timeout=10, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"rsync\s+version\s+v?(\d+)\.(\d+)\.(\d+)", out or "")
    return tuple(int(x) for x in m.groups()) if m else None


def local_rsync() -> dict:
    """The rsync PATH finds on this computer and the one file transfers use:
    {"on_path", "on_path_version", "use", "use_version"} (versions as
    "3.5.1"). "use" is PATH's own when it is >= 3.0, else the first newer one
    further down PATH or in RSYNC_EXTRA_DIRS, else None (transfers use scp)."""
    first = shutil.which("rsync")
    first_v = _rsync_version(first)
    use, use_v = (first, first_v) if first_v and first_v >= RSYNC_MIN else (None, None)
    if use is None:
        dirs = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d] + list(RSYNC_EXTRA_DIRS)
        for d in dict.fromkeys(dirs):
            cand = os.path.join(d, "rsync")
            if cand == first or not os.access(cand, os.X_OK):
                continue
            v = _rsync_version(cand)
            if v and v >= RSYNC_MIN:
                use, use_v = cand, v
                break
    fmt = lambda v: ".".join(map(str, v)) if v else None
    return {"on_path": first, "on_path_version": fmt(first_v), "use": use, "use_version": fmt(use_v)}


def _prefer_modern_rsync() -> bool:
    """Once per process: make `rsync` resolve to one >= 3.0 if this computer
    has one, by putting a private folder holding only an `rsync` link first
    on this process's PATH (not Homebrew's whole bin: a Homebrew ssh there
    would replace macOS's and reject options such as UseKeychain). True when
    a modern rsync is in use; False means transfers go by scp."""
    global _RSYNC_IN_USE
    if _RSYNC_IN_USE is None:
        r = local_rsync()
        _RSYNC_IN_USE = bool(r["use"])
        if r["use"] and r["use"] != r["on_path"]:
            shim = RSYNC_SHIM_DIR
            try:
                shim.mkdir(mode=0o700, exist_ok=True)
                link = shim / "rsync"
                if not (link.is_symlink() and os.readlink(link) == r["use"]):
                    tmp = shim / f".rsync-{os.getpid()}"
                    tmp.unlink(missing_ok=True)
                    tmp.symlink_to(r["use"])
                    tmp.replace(link)
                os.environ["PATH"] = f"{shim}{os.pathsep}{os.environ.get('PATH', '')}"
                print(f"hpc: rsync on PATH is {r['on_path']} ({r['on_path_version']}); "
                      f"using {r['use']} ({r['use_version']})", file=sys.stderr)
            except OSError as exc:
                print(f"hpc: could not prefer {r['use']}: {exc}; file transfers use scp",
                      file=sys.stderr)
                _RSYNC_IN_USE = False
        elif not r["use"]:
            print(f"hpc: no rsync >= 3.0 on this computer (PATH has {r['on_path']}, "
                  f"{r['on_path_version']}); file transfers use scp. `brew install rsync` "
                  "fixes it.", file=sys.stderr)
    return _RSYNC_IN_USE


#: Seconds ssh may take to connect before giving up (see get_frontend). 10
#: lines up with remotemanager's second poll (it checks at 5 s, then 10 s), so a
#: dead host fails in ~10 s plus a ~10 s probe, inside the ~30 s transport wait;
#: login nodes answer in ~1 s (HOKUSAI) to ~6 s (leapfrog over VPN).
SSH_CONNECT_TIMEOUT_S = 10

#: ssh's own words, by what they mean for the user. Checked against the
#: probe's stderr (_probe_ssh), which is ssh without -q, so the text is there.
_SSH_DOWN = ("operation timed out", "connection timed out", "no route to host",
             "network is unreachable", "connection refused", "connection closed by",
             "connection reset", "kex_exchange_identification", "host is down")
_SSH_NO_NAME = ("could not resolve hostname", "name or service not known",
                "nodename nor servname", "temporary failure in name resolution")
_SSH_SETTINGS = ("permission denied (", "host key verification failed",
                 "too many authentication failures", "no such identity", "bad configuration option",
                 "identity file")


def _ssh_failure_kind(text: str) -> str | None:
    """'down', 'no_name' or 'settings' from ssh's error text; None if unknown."""
    t = (text or "").lower()
    for kind, markers in (("settings", _SSH_SETTINGS), ("no_name", _SSH_NO_NAME), ("down", _SSH_DOWN)):
        if any(m in t for m in markers):
            return kind
    return None


def _probe_ssh(frontend) -> tuple[int, str] | None:
    """Connect once with the facility's own ssh line (its port, key and
    options) minus -q, run `true`, and return (exit code, ssh's stderr), so a
    failure can say why. Only called after a call has already failed. None
    when the line isn't a plain ssh (sshpass, a local host) or can't be run."""
    try:
        words = shlex.split(str(frontend.ssh))
    except (AttributeError, ValueError):
        return None
    if not words or Path(words[0]).name != "ssh":
        return None
    words = [w for w in words if w != "-q"]
    cmd = [words[0], "-o", "BatchMode=yes", "-o", f"ConnectTimeout={SSH_CONNECT_TIMEOUT_S}",
           *words[1:], "true"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=SSH_CONNECT_TIMEOUT_S + 10, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return 255, f"ssh: connection timed out (no answer within {SSH_CONNECT_TIMEOUT_S + 10} s)"
    except OSError:
        return None
    return r.returncode, (r.stderr or "").strip()


#: Substrings that mean "we never got a shell on the cluster", as opposed to
#: "a command ran there and failed".
#:
#: Deliberately narrow. An earlier, looser version matched a bare
#: "permission denied", which turned Slurm's own "Access/permission denied
#: for job 9041823" — a perfectly clear scheduler error — into a wall of SSH
#: setup directions. Every entry here must be text only ssh itself produces:
#: ssh's auth failure always carries the parenthesised method list
#: ("Permission denied (publickey)"), which a scheduler message doesn't.
#: The reliable signal is the exit code below; these are the backstop.
_UNREACHABLE_MARKERS = (
    "permission denied (",
    "could not resolve hostname",
    "name or service not known",
    "no route to host",
    "connection refused",
    "connection timed out",
    "host key verification failed",
    "network is unreachable",
    "ssh: ",
)


#: ssh(1) exits 255 for its own failures (bad host, refused key, DNS, ...),
#: reserving 0-254 for the remote command's own status. Checked in addition
#: to the text markers because remotemanager does not always surface ssh's
#: stderr — a wrong host can arrive here as exit 255 with empty output, and
#: matching on text alone then yields a bare "command exited with code 255"
#: with nothing for a new user to act on. A remote command can technically
#: exit 255 itself; that costs an over-helpful message, which is the right
#: side to err on.
_SSH_FAILURE_RETURNCODE = 255


def _looks_unreachable(detail: str, returncode: int | None = None) -> bool:
    if returncode == _SSH_FAILURE_RETURNCODE:
        return True
    text = (detail or "").lower()
    return any(marker in text for marker in _UNREACHABLE_MARKERS)


def _host_down_message(fac, detail: str) -> str:
    """The machine or the network to it is down; the settings are not the
    problem (2026-11-23: leapfrog, a campus-only address, read as "settings
    probably wrong" and the agent went to check the config)."""
    host = config.ssh_host(fac)
    return (f"Could not reach {fac.display_name} ({fac.slug!r}) at {host}: {detail}. "
            f"The machine or the network path to it is down: this is not a settings "
            f"problem, so don't change {config.config_path(fac)} or the SSH keys for it. "
            f"Check that the machine is up and that you are on the network it needs "
            f"(a campus-only or 10.x address needs that campus network or its VPN); "
            f"`ssh {host} true` in a terminal answers once it is back. Then retry. "
            f"Jobs already submitted there keep running on their own.")


def _no_name_message(fac, detail: str) -> str:
    host = config.ssh_host(fac)
    return (f"Could not reach {fac.display_name} ({fac.slug!r}): the name in {host!r} does not "
            f"resolve ({detail}). Either it is mistyped or an SSH alias missing from "
            f"~/.ssh/config (the host setting is in {config.config_path(fac)}), or this "
            f"computer is off the network or VPN whose DNS knows the name. If it worked "
            f"before from this computer, it is the network: check the VPN, don't edit the settings.")


_NOT_PROBED = object()


def _connection_failure(fac, frontend, detail: str, returncode: int | None,
                        probe=_NOT_PROBED) -> RuntimeError:
    """Why we couldn't run a command on `fac`: probe once for ssh's own words,
    then say down / name / settings. A probe that connects means the cluster
    answered and the command failed by itself, so its own text is returned."""
    if not config.config_path(fac).exists():
        return RuntimeError(_unreachable_message(fac, detail or f"ssh exited {returncode}"))
    if probe is _NOT_PROBED:
        probe = _probe_ssh(frontend)
    if probe is not None and probe[0] == 0:
        return RuntimeError(detail or f"command exited with code {returncode} "
                            "(the cluster answers ssh, so the command itself failed)")
    text = (probe[1] if probe else "") or detail or f"ssh exited {returncode}"
    kind = _ssh_failure_kind(text) or _ssh_failure_kind(detail)
    if kind == "down":
        return RuntimeError(_host_down_message(fac, text))
    if kind == "no_name":
        return RuntimeError(_no_name_message(fac, text))
    return RuntimeError(_unreachable_message(fac, text))


def _unreachable_message(fac, detail: str) -> str:
    """Setup directions for a facility we couldn't reach.

    A configured-but-broken facility gets the same actionable directions as
    a never-configured one, with its own error appended — the fix is the
    same (correct the host/key in the config file), and a bare SSH error
    tells a new user nothing about where the setting even lives.
    """
    configured = config.config_path(fac).exists()
    problem = (
        f"Facility {fac.slug!r} ({fac.display_name}) is configured at "
        f"{config.config_path(fac)}, but the connection failed — the settings "
        f"there are probably wrong or the key isn't registered yet."
        if configured else ""
    )
    return config.setup_instructions(fac, problem=problem, ssh_error=detail)


#: remotemanager's text when a command outlives its transport wait
#: (remotemanager/connection/cmd.py, _communicate). It kills the local SSH
#: client, not the remote command: without a terminal sshd sends no hangup,
#: so a command that writes files rather than output (tar, cp) runs to the
#: end on the cluster (G44: a 3400-file fs_compress finished its archive
#: after the call had already failed).
_TRANSPORT_TIMEOUT_TEXT = "could not communicate with process"


def _transport_wait_s(timeout, max_timeouts) -> float:
    """How long remotemanager waits before giving up on a command: it tries
    communicate(timeout) max_timeouts times and sleeps timeout x try between
    tries, so the default 5 s x 3 is 5+5+5+10+5 = 30 s, not 15."""
    t, m = float(timeout or 0), int(max_timeouts or 0)
    if t <= 0 or m <= 0:
        return float("inf")
    return t * m + t * m * (m - 1) / 2


def _slow_command_message(fac, wait_s: float) -> str:
    return (f"The command on {fac.display_name} ({fac.slug!r}) ran longer than the SSH "
            f"transport waits (about {wait_s:.0f} s), so the SSH client stopped waiting "
            f"for it. The cluster was reached; this is not a connection or settings "
            f"problem. The command itself may still be running there and finish on its "
            f"own (losing SSH does not stop a command that writes files, such as a tar "
            f"or cp), so do not re-run it yet: check whether it is still running with "
            f"`ps -u $USER -o pid,etime,args` (on the same login node, where several sit "
            f"behind one name), and once it is gone look at the files it writes. Submit "
            f"long work as a job (submit_job), or raise "
            f'"computer": {{"timeout": ...}} in {config.config_path(fac)}.')


#: A line the login shell's own startup files print (`bash -l` reads them on
#: every call): "/home/<u>/.bashrc: line 24: sq: command not found" on
#: HOKUSAI. It is not the command's error (kairo N3).
_LOGIN_NOISE_RE = re.compile(
    r"^(?:\S*/)?\.(?:bashrc|bash_profile|bash_login|profile)(?::\s*line \d+)?:\s")


def _without_login_noise(detail: str) -> str:
    """The command's own error first; the login shell's startup lines, once
    each, after it under a label (so they are still visible, never mistaken
    for the error)."""
    lines = detail.splitlines()
    noise = [ln for ln in lines if _LOGIN_NOISE_RE.match(ln.strip())]
    if not noise:
        return detail
    own = "\n".join(ln for ln in lines if not _LOGIN_NOISE_RE.match(ln.strip())).strip()
    seen = list(dict.fromkeys(ln.strip() for ln in noise))
    label = "[login shell noise, not the command's error: " + " | ".join(seen) + "]"
    return f"{own}\n{label}" if own else label


def run_command(facility: "Facility | str", cmd: str, timeout: float | None = None) -> str:
    """Run a shell command on `facility`'s login node; return stdout.

    Raises RuntimeError on non-zero exit so callers receive a clean MCP tool
    error rather than having to parse error text from the output. When the
    failure is "we never reached the cluster" rather than "a command failed
    there", the error carries this facility's full setup directions — see
    config.setup_instructions(). A command that outlives the transport's wait
    gets its own message instead (gap G4: it used to read as broken SSH).

    timeout: seconds this call may take, for commands known to be slow (a
    `cp2k --check`, an fs_compress). Without it, or when the facility's
    computer settings already wait longer, those settings apply
    (remotemanager's timeout x max_timeouts, about 30 s by default), so a
    user who raised them never gets a shorter wait from a tool.
    Output beyond OUTPUT_LIMIT_BYTES is truncated with a marker.
    """
    fac = config.resolve(facility)
    payload = 'cd "$HOME" && ' + cmd
    encoded = base64.b64encode(payload.encode()).decode()
    frontend = get_frontend(fac)
    wait = _transport_wait_s(getattr(frontend, "timeout", None),
                             getattr(frontend, "max_timeouts", None))
    kw = {}
    if timeout is not None and timeout > wait:
        wait = max(1, int(round(timeout)))
        kw = {"timeout": wait, "max_timeouts": 1}
    # remotemanager may print progress to stdout, which would corrupt the
    # MCP stdio transport — divert anything it emits.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            result = frontend.cmd(
                f"echo {encoded} | base64 -d | bash -l", raise_errors=False, **kw,
            )
        except Exception as exc:
            if _TRANSPORT_TIMEOUT_TEXT in str(exc):
                # "the cluster was reached" must be true before it is said
                probe = _probe_ssh(frontend)
                if probe is None or probe[0] == 0:
                    raise RuntimeError(_slow_command_message(fac, wait)) from exc
                raise _connection_failure(fac, frontend, probe[1], probe[0], probe) from exc
            raise _connection_failure(fac, frontend, str(exc), None) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if (_looks_unreachable(detail, result.returncode)
                or not config.config_path(fac).exists()):
            raise _connection_failure(fac, frontend, detail, result.returncode)
        raise RuntimeError(_without_login_noise(detail)
                           or f"command exited with code {result.returncode}")
    output = result.stdout or ""
    if len(output) > OUTPUT_LIMIT_BYTES:
        output = (output[:OUTPUT_LIMIT_BYTES]
                  + f"\n[output truncated at {OUTPUT_LIMIT_BYTES} bytes]")
    return output


#: Directories grep_files skips by default — VCS metadata and the usual
#: dependency/venv/build dirs, mirroring what a local Grep tool excludes.
_GREP_DEFAULT_EXCLUDES = [".git", ".svn", ".hg", "node_modules", "__pycache__",
                          ".venv", "venv", ".mypy_cache", ".pytest_cache"]

#: A glob pattern is embedded in the remote shell command unquoted (it must
#: undergo real glob expansion, so it can't be shlex.quote()'d like a normal
#: argument) — so it's validated against this allowlist first instead.
#: Deliberately excludes shell metacharacters (;|&`$(){}<> etc. beyond the
#: brace-expansion {,} pair) that would otherwise let a pattern smuggle in
#: a second command.
_GLOB_SAFE_RE = re.compile(r"^[A-Za-z0-9_./*?\[\]{},!+@-]+$")


def grep_files(facility: "Facility | str", pattern: str, path: str = ".", *,
                glob: str | None = None, case_insensitive: bool = False,
                max_results: int = 200) -> str:
    """Search file contents on `facility`'s cluster, recursively, for a
    regex — remote analogue of a local Grep tool. Returns grep-style
    "path:line:text" output, one match per line, capped at max_results
    (truncated with a marker if there are more).

    Binary files and common VCS/dependency directories are skipped by
    default (see _GREP_DEFAULT_EXCLUDES). `glob` filters which filenames
    are searched (e.g. "*.py"); `pattern` is a POSIX extended-ish regex,
    exactly what `grep -rn` accepts.

    `pattern` is passed through shlex.quote — unlike glob_files's pattern,
    it never needs to be interpreted by the shell itself, only by grep, so
    it can be safely quoted as an opaque argument with no character
    restriction.
    """
    exclude_flags = " ".join(f"--exclude-dir={shlex.quote(d)}" for d in _GREP_DEFAULT_EXCLUDES)
    include_flag = f"--include={shlex.quote(glob)}" if glob else ""
    ci_flag = "-i" if case_insensitive else ""
    cmd = (
        f"grep -rnI {exclude_flags} {include_flag} {ci_flag} "
        f"-- {shlex.quote(pattern)} {quote_path(path)}; "
        # grep exits 1 for "no matches" — a normal, non-error outcome here,
        # not something run_command should raise on. Exit 2+ is a real
        # error (bad regex, unreadable path, ...) and should still raise.
        "ec=$?; [ $ec -le 1 ] && exit 0; exit $ec"
    )
    output = run_command(facility, cmd)
    lines = output.splitlines()
    if len(lines) > max_results:
        lines = lines[:max_results] + [f"[truncated at {max_results} results]"]
    return "\n".join(lines)


def glob_files(facility: "Facility | str", pattern: str, path: str = ".") -> str:
    """Find files under `path` on `facility`'s cluster matching a shell glob
    pattern — remote analogue of a local Glob tool. Supports `**` for
    recursive matching (bash's globstar) and standard wildcards (`*`, `?`,
    `[...]`, `{...}`). Returns one path per line, relative to `path`,
    sorted; empty string if nothing matches (not an error).

    `pattern` must pass _GLOB_SAFE_RE — it's embedded in the remote shell
    command so the shell's own glob engine can expand it, which rules out
    shlex.quote() (that would suppress expansion entirely, matching the
    pattern as a literal filename instead). The allowlist keeps this to
    genuine glob syntax, rejecting anything that could smuggle in a second
    shell command.
    """
    if not _GLOB_SAFE_RE.match(pattern):
        raise ValueError(
            f"glob pattern {pattern!r} contains characters outside what's "
            "allowed for a glob (letters, digits, / . * ? [ ] { } , ! + @ -)"
        )
    cmd = (
        f"cd {quote_path(path)} && "
        f"shopt -s globstar nullglob && "
        f"for f in {pattern}; do printf '%s\\n' \"$f\"; done | sort"
    )
    return run_command(facility, cmd)


def write_remote_file(facility: "Facility | str", path: str, content: str | bytes) -> str:
    """Write a file on `facility`'s cluster, creating parent directories.

    Relative paths resolve against the home directory. Returns the absolute
    path of the written file; raises on failure.
    """
    path = norm_path(path)
    raw = content if isinstance(content, bytes) else content.encode()
    encoded = base64.b64encode(raw).decode()
    quoted = shlex.quote(path)
    output = run_command(
        facility,
        f'mkdir -p "$(dirname {quoted})" && '
        f"echo {encoded} | base64 -d > {quoted} && realpath {quoted}"
    )
    abs_path = output.strip().splitlines()[-1] if output.strip() else ""
    if not abs_path.startswith("/"):
        raise RuntimeError(f"Failed to write {path}: {output}")
    return abs_path


# ---------------------------------------------------------------------------
# File transfer (local ↔ remote)
# ---------------------------------------------------------------------------

def _make_transport(facility: "Facility | str"):
    """Return a fresh rsync transport for `facility`, falling back to scp if
    rsync < 3.0.

    remotemanager's rsync transport defaults to flags "auvh" (+ --checksum),
    where "u" is rsync's --update: skip the copy whenever the destination
    file's mtime is newer than the source's. fs_upload/fs_download are
    explicit, one-shot "make this path equal to that path" operations, not a
    two-way sync — if the agent (or a running job) has touched the remote
    file more recently than the local one, --update makes rsync silently
    skip the transfer instead of overwriting it, which is the opposite of
    what an explicit push/pull call means. Content-based staleness is still
    covered by --checksum (kept via the checksum=True default) and by the
    sha256 verification below; only the mtime-based skip is dropped.
    """
    from remotemanager.transport.rsync import rsync
    from remotemanager.transport.scp import scp as Scp
    c = get_frontend(facility)
    if not _prefer_modern_rsync():
        return Scp(url=c)
    try:
        return rsync(url=c, flags="avh")
    except RuntimeError:
        return Scp(url=c)


def _transfer(transport) -> None:
    """Run a queued rsync/scp transfer; raise only if a command failed.

    remotemanager's transfer raises on any stderr by default, and some login
    nodes print their banner on stderr for every SSH connection (HOKUSAI
    does), which made every upload and download fail although the copy
    worked. Judge by exit status instead, as run_command does; the callers'
    sha256 comparison still catches a transfer that went wrong silently.
    """
    with contextlib.redirect_stdout(sys.stderr):
        cmds = transport.transfer(raise_errors=False) or []
    for cmd in cmds:
        code = getattr(cmd, "returncode", 0)
        if code not in (0, None):
            detail = (getattr(cmd, "stderr", "") or getattr(cmd, "stdout", "") or "").strip()
            raise RuntimeError(f"{type(transport).__name__} transfer failed (exit {code}): "
                               f"{detail[-2000:] or 'no output'}")


def _sha256_local(path: Path) -> str:
    """SHA-256 of a local file, streamed in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(facility: "Facility | str", remote_path: str, local_dest: Path) -> dict:
    """Pull remote_path from `facility` to local_dest via rsync or scp;
    return transfer metadata."""
    local_dest = Path(local_dest)
    local_dest.parent.mkdir(parents=True, exist_ok=True)

    # fs_download moves one file. A folder used to reach sha256sum and fail
    # with "Is a directory" under the login shell's noise (kairo N3,
    # live-f14-place-1/2): say what to do instead, in the same one ssh call.
    q = quote_path(remote_path)
    probe = run_command(facility, f"if [ -d {q} ]; then echo IS_A_FOLDER; "
                                  f"else sha256sum {q}; fi")
    if "IS_A_FOLDER" in (probe or ""):
        folder = remote_path.rstrip("/")
        raise ValueError(
            f"remote_path {remote_path} is a folder on {facility}; fs_download moves one "
            "file. Either download the files you need one by one (fs_ls the folder, then "
            f"fs_download each {folder}/<name>), or pack the folder first: "
            f"fs_compress(paths=[\"{folder}\"], archive_path=\"{folder}.tar.gz\") and "
            "fs_download that archive.")
    remote_sha = probe.split()[0]

    remote_name = Path(remote_path).name
    transport = _make_transport(facility)
    transport.queue_for_pull(
        files=remote_name,
        remote=str(Path(remote_path).parent),
        local=str(local_dest.parent),
    )
    _transfer(transport)

    landed = local_dest.parent / remote_name
    if landed != local_dest:
        landed.rename(local_dest)

    local_sha = _sha256_local(local_dest)
    if remote_sha != local_sha:
        raise RuntimeError(
            f"Download of {remote_path} landed at {local_dest} but content "
            f"doesn't match (remote sha256 {remote_sha}, local sha256 "
            f"{local_sha}). The remote file may have changed between the "
            "checksum and the transfer."
        )
    return {
        "local_path": str(local_dest),
        "bytes": local_dest.stat().st_size,
        "sha256": local_sha,
        "verified": True,
        "transport": type(transport).__name__,
    }


def upload_file(facility: "Facility | str", local_path: Path, remote_path: str) -> dict:
    """Push local_path to remote_path on `facility` via rsync or scp; return
    transfer metadata."""
    local_path = Path(local_path)
    if not local_path.exists():
        raise FileNotFoundError(str(local_path))

    local_sha = _sha256_local(local_path)
    remote_path = norm_path(remote_path)

    # remote_path names the file itself. A folder there would take the file
    # inside it, and the checksum would then read a directory (L1 bench
    # 2026-11-25: remote_path="<run folder>" for a job script, 6 of 10 tries).
    folder = str(Path(remote_path).parent)
    probe = run_command(facility, f"mkdir -p {quote_path(folder)} && "
                                  f"if [ -d {quote_path(remote_path)} ]; then echo IS_A_FOLDER; fi")
    if "IS_A_FOLDER" in (probe or ""):
        raise ValueError(
            f"remote_path {remote_path} is a folder on {facility}; name the file itself: "
            f"remote_path={remote_path.rstrip('/')}/{local_path.name}. To send a whole "
            "folder's contents, pass the local folder as local_path.")

    transport = _make_transport(facility)
    transport.queue_for_push(
        files=local_path.name,
        local=str(local_path.parent),
        remote=folder,
    )
    _transfer(transport)

    landed = str(Path(folder) / local_path.name)
    if landed != remote_path:
        run_command(facility, f"mv {quote_path(landed)} {quote_path(remote_path)}")

    remote_sha = run_command(facility, f"sha256sum {quote_path(remote_path)}").split()[0]
    if remote_sha != local_sha:
        raise RuntimeError(
            f"Upload of {local_path} to {remote_path} completed but content "
            f"doesn't match (local sha256 {local_sha}, remote sha256 "
            f"{remote_sha}). The remote file may have been modified "
            "concurrently, or the transfer was silently skipped."
        )
    return {
        "remote_path": remote_path,
        "bytes": local_path.stat().st_size,
        "sha256": local_sha,
        "verified": True,
        "transport": type(transport).__name__,
    }


# ---------------------------------------------------------------------------
# Folder upload (gap G6)
# ---------------------------------------------------------------------------

#: Names never shipped in a folder upload: macOS metadata (AppleDouble `._*`
#: files that macOS tar adds, Finder's .DS_Store) and Python caches.
_UPLOAD_SKIP_NAMES = {".DS_Store", "__pycache__", ".ipynb_checkpoints"}


def _upload_skip(name: str) -> bool:
    return name in _UPLOAD_SKIP_NAMES or name.startswith("._")


def _folder_manifest(local_dir: Path) -> tuple[list[str], list[str], dict, list[str]]:
    """Walk local_dir: (dirs, files, {file: sha256}, skipped), paths relative
    and POSIX, sorted. Symlinks are skipped (a link's target may be outside
    the folder or absent on the cluster); so are the names above."""
    dirs, files, shas, skipped = [], [], {}, []
    for path in sorted(local_dir.rglob("*")):
        rel = path.relative_to(local_dir)
        if any(_upload_skip(part) for part in rel.parts):
            if _upload_skip(rel.parts[-1]):
                skipped.append(rel.as_posix())
            continue
        if path.is_symlink():
            skipped.append(rel.as_posix() + " (symlink)")
            continue
        name = rel.as_posix()
        if "\n" in name or "\\" in name:
            raise ValueError(f"cannot upload {name!r}: newline or backslash in a file name")
        if path.is_dir():
            dirs.append(name)
        elif path.is_file():
            files.append(name)
            shas[name] = _sha256_local(path)
        else:
            skipped.append(name + " (not a regular file)")
    return dirs, files, shas, skipped


def upload_dir(facility: "Facility | str", local_dir: Path, remote_dir: str) -> dict:
    """Push the *contents* of local_dir into remote_dir on `facility`.

    One tar.gz (written by Python's tarfile, so no macOS AppleDouble or
    xattr entries), sent with upload_file's sha256 check, extracted into
    remote_dir, then every file's sha256 is checked on the cluster against
    the local manifest (`sha256sum -c`). Existing files of the same name in
    remote_dir are overwritten; others are left alone. The tarball and the
    manifest are removed afterwards, whether or not the check passed.
    """
    import secrets
    import tarfile
    import tempfile

    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        raise NotADirectoryError(str(local_dir))
    dirs, files, shas, skipped = _folder_manifest(local_dir)
    if not files:
        raise ValueError(f"{local_dir} has no files to upload"
                         + (f" (skipped: {', '.join(skipped)})" if skipped else ""))
    remote_dir = norm_path(remote_dir).rstrip("/") or "."
    tag = secrets.token_hex(6)
    manifest = f".rookery-upload-{tag}.sha256"
    total = sum((local_dir / f).stat().st_size for f in files)

    with tempfile.TemporaryDirectory(prefix="rookery-upload-") as tmp:
        tar_path = Path(tmp) / f".rookery-upload-{tag}.tar.gz"
        man_path = Path(tmp) / manifest
        man_path.write_text("".join(f"{shas[f]}  {f}\n" for f in files))
        with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tar:
            for name in dirs + files:
                tar.add(local_dir / name, arcname=name, recursive=False)
            tar.add(man_path, arcname=manifest)
        sent = upload_file(facility, tar_path, f"{remote_dir}/{tar_path.name}")

    d, t, m = quote_path(remote_dir), shlex.quote(tar_path.name), shlex.quote(manifest)
    # hashing on the cluster reads every byte once more: allow ~50 MB/s
    out = run_command(
        facility,
        f"cd {d} && tar --no-same-owner -xzf {t} && sha256sum -c --quiet {m} 2>&1; "
        f"rc=$?; rm -f -- {t} {m}; echo ROOKERY_UPLOAD_EXIT=$rc",
        timeout=60 + total / 50e6)
    lines = out.rstrip("\n").splitlines()
    rc = lines[-1].split("=", 1)[1] if lines and lines[-1].startswith("ROOKERY_UPLOAD_EXIT=") else "?"
    if rc != "0":
        bad = [l for l in lines[:-1] if l.strip()]
        raise RuntimeError(f"Folder upload of {local_dir} to {remote_dir}: extraction or the "
                           f"per-file sha256 check failed (exit {rc}): "
                           f"{'; '.join(bad[:20]) or 'no output'}")
    return {
        "remote_path": sent["remote_path"].rsplit("/", 1)[0],
        "files": len(files),
        "dirs": len(dirs),
        "bytes": total,
        "verified": True,
        "skipped": skipped,
        "transport": sent["transport"],
    }
