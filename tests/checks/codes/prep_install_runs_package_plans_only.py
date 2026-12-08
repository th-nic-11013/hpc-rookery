import os
import tempfile
from unittest.mock import patch
from checks._common import ROOT

LABEL = 'prep_install runs package installs only; a build plan is shown, unsigned, and never run'


def prep_install_runs_package_plans_only():
    """Decision 2026-12-08: builds do not run through prep_install until each
    build route has run once. A build route still gets a plan that shows the
    whole script, but it is blocked and unsigned. prep_install also refuses a
    signed plan that is not package work (one made before the decision)."""
    from hpc_codes import machine_probe, prep, server

    def machine(name):
        return machine_probe.parse((ROOT / "tests" / "fixtures" / "machine_probe" / f"{name}.scan")
                                   .read_text().splitlines())

    def never(*args, **kwargs):
        raise AssertionError("a build plan reached an executor")

    seen = set()
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, {"HOME": tmp, "HPC_SUBMIT_GUARD": "1"}), \
            patch.object(prep.subprocess, "run", never), patch.object(prep, "run_command", never):
        spark = machine("dgx-spark-gb10")
        with_uv = {**spark, "toolchain": {**spark["toolchain"], "uv": "/home/u/.local/bin/uv"}}
        for m in [machine(n) for n in ("verlet-2xP100", "hokusai-login", "mac-arm64")] + [with_uv]:
            for code in ("cp2k", "lammps", "mace"):
                p = server.prep_plan("test", code, m)
                if not p["script"]:
                    continue
                work = next(r["work"] for r in prep._routes(code)["routes"] if r["id"] == p["route_id"])
                seen.add(work)
                assert p["work"] == work, p
                if work == "package":
                    assert not p["blocked"] and p["signature"] and "says yes to prep_install" in p["notice"], p
                    continue
                assert p["signature"] is None and "does not run builds" in p["blocked"], p
                assert p["script"].rstrip("\n") in p["notice"] and "says yes to prep_install" not in p["notice"]
                try:
                    server.prep_install("test", p)
                except ValueError as e:
                    assert "refused" in str(e) and "does not run builds" in str(e), e
                else:
                    raise AssertionError("prep_install ran a build plan")

                # signed all the same (before the decision, or without `work`): still refused
                for forged in ({**p, "blocked": None}, {k: v for k, v in {**p, "blocked": None}.items()
                                                        if k != "work"}):
                    forged["target"] = "local"
                    forged["signature"] = prep._sign(forged)
                    forged["notice"] = prep._notice(forged)
                    try:
                        server.prep_install("test", forged)
                    except ValueError as e:
                        assert "package installs only" in str(e), e
                    else:
                        raise AssertionError("prep_install ran a signed build plan")
                    assert forged["signature"] not in prep._used()
    assert seen == {"build", "package"}, seen
