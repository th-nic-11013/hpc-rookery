import os
import tempfile
from unittest.mock import patch
from checks._common import ROOT

LABEL = 'prep_plan takes the target from facility/machine facts; a cluster plan is never local'


def _machine(name: str) -> dict:
    from hpc_codes import machine_probe
    return machine_probe.parse((ROOT / "tests" / "fixtures" / "machine_probe" / f"{name}.scan")
                               .read_text().splitlines())


def _refused(match: str, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError as e:
        assert match in str(e), (match, str(e))
    else:
        raise AssertionError(f"not refused ({match})")


def prep_target_comes_from_the_facts():
    """A route says what the work is (build or package), never where it runs.
    A facility's `prep` fact wins (Seva: compute nodes cannot compile, so
    builds run on the login node); otherwise a cluster builds in a job and
    installs packages on the login node. "local" happens only when asked for
    and is refused for a cluster. A requested target is honoured or refused,
    never replaced."""
    from hpc_codes import prep, server

    hokusai, verlet, mac = _machine("hokusai-login"), _machine("verlet-2xP100"), _machine("mac-arm64")
    seva = _machine("seva-login")

    # Seva-style: a private facility whose facts say builds run on the login node
    facts = {"scheduler": "slurm", "prep": {"build_target": "login"}}
    with patch.object(prep, "_facility_facts", lambda facility: facts):
        # the plain scan has no compiler on PATH (conda-forge, a package route)
        assert server.prep_plan("seva", "cp2k", seva)["target"] == "login"
        # with the compiler and MPI modules loaded, the toolchain build
        seva = {**seva, "toolchain": {**seva["toolchain"], "fc": verlet["toolchain"]["fc"],
                                      "mpi": verlet["toolchain"]["mpi"]}, "disk_free_mb": 50000}
        p = server.prep_plan("seva", "cp2k", seva)
        assert p["route_id"] == "toolchain-script" and p["target"] == "login", p
        assert server.prep_plan("seva", "cp2k", seva, target="login")["target"] == "login"
        _refused("run on 'login'", server.prep_plan, "seva", "cp2k", seva, target="job")

    # a cluster package route runs on the login node, never here
    cluster = {**hokusai, "toolchain": {**hokusai["toolchain"], "uv": "/usr/bin/uv"}}
    p = server.prep_plan("hokusai", "mace", cluster)
    assert p["route"] == "uv" and p["target"] == "login", p
    _refused("cluster", server.prep_plan, "hokusai", "mace", cluster, target="local")
    # the facility's own facts make it a cluster even if the probe saw no scheduler
    _refused("cluster", server.prep_plan, "hokusai", "mace",
             {**cluster, "scheduler": {"on_node": "none/local"}}, target="local")

    seen = []

    def no_local(*args, **kwargs):
        raise AssertionError("a cluster package plan ran on this machine")

    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, {"HOME": tmp, "HPC_SUBMIT_GUARD": "1", "HOKUSAI_HOST": "localhost"}), \
                patch.object(prep, "run_command", lambda f, cmd, timeout=None: seen.append(f) or "ok\n"), \
                patch.object(prep.subprocess, "run", no_local):
            p = server.prep_plan("hokusai", "mace", cluster)
            assert server.prep_install("hokusai", p)["ok"] and seen == ["hokusai"], seen

    # no scheduler: still not local unless asked, and a request is honoured
    for code, machine in (("cp2k", verlet), ("cp2k", mac)):
        assert server.prep_plan("test", code, machine)["target"] == "login"
        for target in ("local", "login", "job"):
            assert server.prep_plan("test", code, machine, target=target)["target"] == target
    # a cluster build is a job unless the facts say otherwise
    assert server.prep_plan("hokusai", "cp2k", hokusai)["target"] == "job"
    _refused("expected", server.prep_plan, "test", "cp2k", verlet, target="cluster")

    # the shipped route tables say what the work is, not where it runs
    for code in ("cp2k", "lammps", "mace"):
        for route in prep._routes(code)["routes"]:
            assert route.get("work") in ("build", "package") and "where" not in route, (code, route["id"])
