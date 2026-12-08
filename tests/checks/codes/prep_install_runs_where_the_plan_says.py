import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT, no_user_config

LABEL = 'prep_install honours the plan target: local runs here, login runs via run_command, job is refused'

FIXTURES = pathlib.Path(ROOT) / "tests" / "fixtures" / "machine_probe"


def _machine(name: str) -> dict:
    from hpc_codes import machine_probe
    return machine_probe.parse((FIXTURES / f"{name}.scan").read_text().splitlines())


def prep_install_runs_where_the_plan_says():
    """T8a of the machine-prep review: a plan's target is signed and honoured.
    Before this, prep_install ran every script with a local `bash -lc`, so a
    plan made for a facility's login node or a job silently installed on the
    caller's machine. Now "local" runs here, "login" runs only through
    run_command(facility, ...) and "job" is refused with a pointer to S3 /
    submit_job (prep_install never submits a cluster job). A cluster plan
    never runs locally unchanged."""
    from hpc_codes import prep, server

    from checks._common import local_run_command

    verlet = _machine("verlet-2xP100")
    hokusai = _machine("hokusai-login")

    with tempfile.TemporaryDirectory() as tmp:
        previous = os.environ.get("HOME")
        os.environ["HOME"] = tmp
        os.environ["HPC_SUBMIT_GUARD"] = "1"
        try:
            def signed(script, target, facility="test"):
                body = dict(server.prep_plan(facility, "cp2k", verlet))
                body["script"] = script
                body["blocked"] = None
                body["work"] = "package"
                body["target"] = target
                body["signature"] = prep._sign(body)
                body["notice"] = prep._notice(body)
                return body

            # --- target local: this machine's shell, and only here ---------
            marker = pathlib.Path(tmp) / "local-ran"
            out = server.prep_install("test", signed(f"echo local-target-ran > {marker}", "local"))
            assert out["ok"] and out["exit_code"] == 0, out
            assert out["ran_on"] == "local bash on this machine", out
            assert "local-target-ran" in marker.read_text(), marker

            # --- target login: exactly run_command(facility,...), no local bash
            seen = {}
            def fake_run_command(facility, cmd, timeout=None):
                seen["facility"], seen["cmd"] = facility, cmd
                return "remote-login-ran\n"

            # HOKUSAI_HOST is the file-free config override: the check is about
            # where the script runs, not about ssh keys
            with patch.dict(os.environ, {"HOKUSAI_HOST": "localhost"}):
                with patch.object(prep, "run_command", fake_run_command):
                    out = server.prep_install("hokusai", signed("echo hello-from-login", "login",
                                                                facility="hokusai"))
            assert out["ok"] and out["exit_code"] == 0, out
            assert out["ran_on"] == "hokusai login node (via run_command)", out
            assert seen["facility"] == "hokusai", seen
            assert "hello-from-login" in seen["cmd"] and "bash -lc" not in seen["cmd"], seen

            # a login-target plan is refused before ssh when the facility is unconfigured
            plan = signed("echo nope", "login", facility="hokusai")
            with no_user_config("hokusai"), patch.object(prep, "run_command",
                                                         lambda *a, **kw: (_ for _ in ()).throw(
                                                             AssertionError("must not reach the cluster"))):
                try:
                    server.prep_install("hokusai", plan)
                except RuntimeError as e:
                    assert "not configured yet" in str(e), e
                else:
                    raise AssertionError("prep_install skipped the configuration check")

            # --- target job or unknown: refused before either executor, and
            # the plan is not used up --------------------------------------
            def never(*args, **kwargs):
                raise AssertionError("a rejected plan reached an executor")

            used_before = prep._used()
            for target, wants in (("job", ("refused", "submit_job", "S3")), ("cluster", ("refused", "target"))):
                rejected = signed("echo hi", target)
                with patch.object(prep, "run_command", never), patch.object(prep.subprocess, "run", never):
                    for _ in range(2):          # the second try is refused for the same reason, not "used"
                        try:
                            server.prep_install("test", rejected)
                        except ValueError as e:
                            assert all(w in str(e) for w in wants) and "already used" not in str(e), e
                        else:
                            raise AssertionError(f"prep_install ran a {target!r} plan")
                assert rejected["signature"] not in prep._used()
            assert prep._used() == used_before

            # a build on a cluster is a job plan, and a blocked one (builds are not run yet)
            job_plan = server.prep_plan("hokusai", "cp2k", hokusai)
            assert job_plan["target"] == "job" and job_plan["blocked"], job_plan
            try:
                server.prep_install("hokusai", job_plan)
            except ValueError as e:
                assert "does not run builds" in str(e), e
            else:
                raise AssertionError("a job route's plan ran from prep_install")
        finally:
            os.environ.pop("HPC_SUBMIT_GUARD", None)
            if previous is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = previous
