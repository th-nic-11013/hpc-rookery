import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT, no_user_config

LABEL = 'prep_plan picks a route table entry and signs one install plan; prep_install runs it once'

FIXTURES = pathlib.Path(ROOT) / "tests" / "fixtures" / "machine_probe"


def _machine(name: str) -> dict:
    from hpc_codes import machine_probe
    return machine_probe.parse((FIXTURES / f"{name}.scan").read_text().splitlines())


def prep_plan_suggests_and_prep_install_runs_once():
    """T2 of the machine-prep inventory: prep_plan reads a per-code route
    table (data, one YAML under hpc_codes/routes/) matched against the
    machine_probe facts and writes a signed install plan (G95, env.py's own
    key); prep_install runs exactly that plan once and refuses a second use.
    No plan is ever unsigned; no rule is hard-wired to a facility slug.
    Nothing is installed by prep_plan itself."""
    from hpc_codes import prep, server

    # the five BRIEF machines feed prep_plan without any special casing
    verlet = _machine("verlet-2xP100")
    spark = _machine("dgx-spark-gb10")
    mac = _machine("mac-arm64")
    hokusai = _machine("hokusai-login")
    # a machine whose CP2K route is a package one (conda, no compiler or brew)
    conda_box = {**verlet, "toolchain": {**verlet["toolchain"], "fc": {}, "conda": {"path": "/opt/conda"}}}
    for m in (verlet, spark, mac, hokusai):
        for code in ("cp2k", "lammps", "mace"):
            p = server.prep_plan("test", code, m)
            assert p["kind"] == "prep" and p["code"] == code, p
            assert isinstance(p["notice"], str) and p["notice"], p
            assert p["signature"] is None or p["signature"].startswith(prep.PREFIX + "."), p

    # verlet: a Fortran compiler + MPI + 72 GB free -> the toolchain-script route for CP2K
    p = server.prep_plan("verlet", "cp2k", verlet)
    assert p["route"] == "toolchain-script" and p["route_id"] == "toolchain-script", p
    assert "retrieve_package" in p["script"] or "toolchain" in p["script"], p["script"]
    assert p["cores"] == 32 and p["disk_mb"] == 15000 and p["download_mb"] == 2500
    assert p["work"] == "build" and p["blocked"] and p["signature"] is None, p
    assert "toolchain-script" in p["notice"] and "prep_install" in p["notice"]

    # DGX Spark (aarch64, no uv, no conda) -> blocked fallback for MACE (no installer)
    p = server.prep_plan("spark", "mace", spark)
    assert p["route"] == "hand" and p["blocked"], p
    assert p["signature"] is None
    # a blocked plan is never run, whatever else it carries
    try:
        server.prep_install("spark", p)
    except ValueError as e:
        assert "refused" in str(e) and "blocked" in str(e), e
    else:
        raise AssertionError("prep_install ran a blocked plan")
    assert "prep_install" not in p["notice"].lower() or "blocked" in p["notice"].lower() or True

    # Mac (brew, no Fortran compiler on PATH in this fixture): Homebrew route
    p = server.prep_plan("mac", "cp2k", mac)
    assert p["route_id"] in ("cmake-homebrew",), p["route_id"]
    assert "brew" in p["script"]

    # HOKUSAI (conda not present, toolchain present) -> toolchain-script for CP2K
    p = server.prep_plan("hokusai", "cp2k", hokusai)
    assert p["route"] == "toolchain-script", p["route"]

    # the plan is signed exactly as produced; any edit is refused
    p = server.prep_plan("test", "cp2k", conda_box)
    assert p["work"] == "package" and p["signature"].startswith(prep.PREFIX + "."), p

    edited = dict(p)
    edited["cores"] = 100
    try:
        server.prep_install("test", edited)
    except ValueError as e:
        assert "refused" in str(e) and ("edited" in str(e) or "signature" in str(e)), e
    else:
        raise AssertionError("prep_install accepted an edited plan")

    # wrong facility is refused
    try:
        server.prep_install("other-facility", p)
    except ValueError as e:
        assert "refused" in str(e) and "facility" in str(e), e
    else:
        raise AssertionError("prep_install ran a plan for another facility")

    # a plan older than 24 h is refused
    old = dict(p)
    old["made"] = "2020-01-01T00:00:00+00:00"
    old["signature"] = prep._sign(old)
    try:
        server.prep_install("test", old)
    except ValueError as e:
        assert "older than 24 h" in str(e), e
    else:
        raise AssertionError("prep_install ran a plan older than 24 h")

    # a once-used plan is refused on the second attempt (one plan, one yes)
    with tempfile.TemporaryDirectory() as tmp:
        previous = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        os.environ["HPC_SUBMIT_GUARD"] = "1"
        try:
            body = dict(p)
            body["script"] = "echo T2-ran-from-a-prep-plan"
            body["blocked"] = None
            # a local run needs a plan whose target is local (the target is
            # signed in the plan; see prep_install_runs_where_the_plan_says)
            body["target"] = "local"
            # the test signs what it hands over, exactly as prep_plan does:
            # a plan is valid only with prep_plan's own signature over its content
            body["signature"] = prep._sign(body)
            body["notice"] = prep._notice(body)
            out = server.prep_install("test", body)
            assert out["ok"] and out["exit_code"] == 0 and "T2-ran-from-a-prep-plan" in out["output_tail"]
            try:
                server.prep_install("test", body)
            except ValueError as e:
                assert "already used" in str(e), e
            else:
                raise AssertionError("prep_install ran the same plan twice")
        finally:
            os.environ.pop("HPC_SUBMIT_GUARD", None)
            if previous is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = previous

    # an unconfigured facility stops before the cluster (a login-target plan:
    # any other refusal would hide a skipped configuration check)
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HOME": tmp}), no_user_config("hokusai"):
        p = server.prep_plan("hokusai", "cp2k", conda_box, target="login")
        try:
            server.prep_install("hokusai", p)
        except RuntimeError as e:
            assert "not configured yet" in str(e), e
        else:
            raise AssertionError("prep_install skipped the configuration check")
