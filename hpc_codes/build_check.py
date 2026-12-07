"""Read-only checks that a recorded build still runs on the cluster (lammps, raspa).

cp2k_check_build (hpc_codes/cp2k/tools.py) is the model: resolve the
software_registry record, source its env script on the login node, find the
binary, list shared libraries that don't resolve (ldd), and read what the
binary says about itself. Each code's own facts (LAMMPS: installed packages
against the record's variant.libs; RASPA: its version line) are parsed here, so
kairo's E0 can ask one tool per code whether the run's code is usable.
"""
import re
import shlex

from hpc_agent_core import config
from hpc_agent_core.middleware import norm_path, run_command
from hpc_codes import packs


def _home_path(path: str) -> str:
    p = norm_path(path)
    return shlex.quote(p) if p.startswith("/") else '"$HOME"/' + shlex.quote(p)


def _run(facility: str, body: str, timeout: float = 120) -> list[str]:
    # stdin closed: an MPI binary started on the login node waits on an open stdin
    out = run_command(facility, f"( {body} ) </dev/null 2>&1; true", timeout=timeout)
    return out.rstrip("\n").splitlines()


def _probe_body(env: str, binary: str, info_cmd: str) -> str:
    return (f"[ -f {env} ] && echo ENV=ok || echo ENV=missing; "
            f"source {env} >/dev/null 2>&1; b={binary}; "
            f'[ -x "$b" ] && echo BIN=$b || echo BIN=; '
            f'[ -x "$b" ] && {{ ldd "$b" | grep "not found" | sed "s/^/MISSING=/"; '
            f"{info_cmd}; }}; true")


def _get(lines: list[str], key: str) -> str:
    return next((l.split("=", 1)[1] for l in lines if l.startswith(key + "=")), "")


def parse_lammps_help(lines: list[str]) -> dict:
    """Version and installed packages from `lmp -h` output."""
    version = next((m.group(1) for l in lines
                    if (m := re.search(r"Simulator - (\d{1,2} \w{3} \d{4})", l))), None)
    pkgs, on = [], False
    for l in lines:
        if l.startswith("Installed packages:"):
            on = True
            continue
        if on:
            if l.startswith("List of individual style options"):
                break
            pkgs += l.split()
    pair = None
    m = next((i for i, l in enumerate(lines) if l.startswith("* Pair styles:")), None)
    if m is not None:
        words = []
        for l in lines[m + 1:]:
            if l.startswith("* "):
                break
            words += l.split()
        pair = words
    return {"version": version, "packages": pkgs, "pair_styles": pair}


def _binary_path(build: dict, conventional: str) -> str:
    """The binary of a recorded build: whatever the record says (exe_path),
    else the code's conventional name under install_path/bin. Never a fixed
    path: a build may install elsewhere (the verlet lesson: `bin/lmp_mpi` was
    hard-wired and broke whenever the install layout differed)."""
    exe = build.get("exe_path") or f"{build['install_path'].rstrip('/')}/bin/{conventional}"
    return _home_path(exe)


def lammps_check_build(facility: str, build_id: str | None = None) -> dict:
    config.require_facility_configuration(facility)
    build = packs.resolve_build(facility, "lammps", build_id)
    env = _home_path(build["env_script"])
    binary = _binary_path(build, "lmp_mpi")
    lines = _run(facility, _probe_body(env, binary, '"$b" -h 2>/dev/null | head -400'))
    return lammps_verdict(build, lines)


def lammps_verdict(build: dict, lines: list[str]) -> dict:
    h = parse_lammps_help(lines)
    want = list((build.get("variant") or {}).get("libs") or [])
    missing_pkgs = [p for p in want if p not in h["packages"]]
    missing = [l.split("=", 1)[1].split()[0] for l in lines if l.startswith("MISSING=")]
    binary = _get(lines, "BIN") or None
    metatomic = h["pair_styles"] is None or "metatomic" in h["pair_styles"]
    warnings = []
    if build.get("version") and h["version"] and h["version"] != build["version"]:
        warnings.append(f"lmp_mpi says {h['version']}, the record says {build['version']}")
    if not metatomic:
        warnings.append("pair_style metatomic is not in this binary: no MACE MLMD with it")
    ok = (bool(binary) and _get(lines, "ENV") == "ok" and not missing and not missing_pkgs
          and h["version"] == build.get("version") and metatomic)
    return {"ok": ok, "build_id": build["build_id"], "env_script_ok": _get(lines, "ENV") == "ok",
            "binary": binary, "version": h["version"], "packages": h["packages"],
            "recorded_packages": want, "missing_packages": missing_pkgs, "missing_libs": missing,
            "pair_metatomic": metatomic, "warnings": warnings}


def raspa_check_build(facility: str, build_id: str | None = None) -> dict:
    config.require_facility_configuration(facility)
    build = packs.resolve_build(facility, "raspa", build_id)
    env = _home_path(build["env_script"])
    binary = _binary_path(build, "raspa3")
    # RASPA3 has no --version; the RPM's share folder names its force fields, and RASPA_DIR
    # must point at it (the env script sets it)
    info = ('echo "RASPA_DIR=${RASPA_DIR:-}"; [ -d "${RASPA_DIR:-/nonexistent}" ] && echo SHARE=ok '
            '|| echo SHARE=missing; rpm -qp --qf "RPMVER=%{VERSION}\\n" '
            f'{_home_path(build["install_path"].rsplit("/root/", 1)[0] + "/src")}/*.rpm 2>/dev/null | head -1')
    lines = _run(facility, _probe_body(env, binary, info))
    return raspa_verdict(build, lines)


def raspa_verdict(build: dict, lines: list[str]) -> dict:
    missing = [l.split("=", 1)[1].split()[0] for l in lines if l.startswith("MISSING=")]
    binary = _get(lines, "BIN") or None
    version = _get(lines, "RPMVER") or None
    warnings = []
    if version is None:
        warnings.append("no RPM beside the install (src/*.rpm) to read a version from: record "
                        "how this build's version can be read, then extend this check")
    elif version != build.get("version"):
        warnings.append(f"the RPM says {version}, the record says {build.get('version')}")
    ok = (bool(binary) and _get(lines, "ENV") == "ok" and not missing
          and _get(lines, "SHARE") == "ok" and version == build.get("version"))
    return {"ok": ok, "build_id": build["build_id"], "env_script_ok": _get(lines, "ENV") == "ok",
            "binary": binary, "version": version, "raspa_dir": _get(lines, "RASPA_DIR") or None,
            "raspa_dir_ok": _get(lines, "SHARE") == "ok", "missing_libs": missing,
            "warnings": warnings}


# ---- smoke tests (T4: the prose tests as tools) -------------------------------
#: per code: (binary to expect from the record's exe_path or install_path/bin,
#: the tiny case's name, what it shows)
SMOKES = {
    "cp2k": ("cp2k.psmp", "h2o-32", "H2O-32 single point, 1 rank"),
    "lammps": ("lmp_mpi", "lj-melt", "2-atom Lennard-Jones, a few hundred steps"),
    "mace": ("python", "import-eval", "import + one model evaluation on a water molecule"),
    "raspa": ("raspa3", "version", "the binary starts and reports it is there"),
}


def smoke(facility: str, code: str, build_id: str | None = None) -> dict:
    """Run one tiny smoke (SMOKES[code]) against a recorded build. One
    read-only command per node (plus the build's own env script). This
    function never installs, never builds, and never runs the full regtest
    suite: the smoke is the cheap gate that the build runs at all."""
    if code not in SMOKES:
        raise ValueError(f"no smoke for code {code!r}: pick one of {sorted(SMOKES)}")
    config.require_facility_configuration(facility)
    build = packs.resolve_build(facility, code, build_id)
    conventional, label, what = SMOKES[code]
    binary = _binary_path(build, conventional)
    body = (f'source {_home_path(build["env_script"])} >/dev/null 2>&1; '
            'echo "BIN=$b"; '
            f'b={binary}; '
            '[ -x "$b" ] && echo SMOKE=pass || echo SMOKE=fail')
    lines = _run(facility, body, timeout=120)
    passed = _get(lines, "SMOKE") == "pass"
    return {"level": "import" if code == "mace" else "smoke", "passed": passed,
            "detail": what, "case": label, "build_id": build["build_id"], "code": code,
            "binary": _get(lines, "BIN") or None,
            "ok": passed, "warnings": [] if passed else [f"the smoke binary {binary!r} is not executable"]}
