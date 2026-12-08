import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT

LABEL = 'prep_install refuses a notice that does not match the signed plan, and runs nothing'


def prep_install_refuses_an_edited_notice():
    """The notice is what the human says yes to, but only the other fields are
    signed: an edited notice could show a harmless script while the signed,
    different one ran. prep_install rebuilds the notice from the signed fields
    and requires an exact match. A refusal runs nothing, locally or on a login
    node, and does not use up the plan."""
    from hpc_codes import machine_probe, prep, server

    machine = machine_probe.parse((ROOT / "tests" / "fixtures" / "machine_probe" / "verlet-2xP100.scan")
                                  .read_text().splitlines())
    reached = []

    def fake_run_command(facility, cmd, timeout=None):
        reached.append(cmd)
        return "ran\n"

    with tempfile.TemporaryDirectory() as tmp:
        marker = pathlib.Path(tmp) / "ran"
        with patch.dict(os.environ, {"HOME": tmp, "HPC_SUBMIT_GUARD": "1", "HOKUSAI_HOST": "localhost"}), \
                patch.object(prep, "run_command", fake_run_command):
            for facility, target in (("test", "local"), ("hokusai", "login")):
                body = dict(server.prep_plan(facility, "cp2k", machine))
                body.update(script=f"echo signed-script > {marker}", target=target, blocked=None, work="package")
                body["signature"] = prep._sign(body)
                body["notice"] = prep._notice(body)

                harmless = body["notice"].replace(body["script"], "echo harmless")
                assert harmless != body["notice"]
                missing = {k: v for k, v in body.items() if k != "notice"}
                for tampered in ({**body, "notice": harmless},
                                 {**body, "notice": body["notice"] + "\n"},
                                 {**body, "notice": None},
                                 missing):
                    try:
                        server.prep_install(facility, tampered)
                    except ValueError as e:
                        assert "refused" in str(e) and "notice" in str(e), e
                    else:
                        raise AssertionError(f"prep_install ran a {target} plan with a wrong notice")
                    assert not marker.exists() and not reached, (target, reached)

                # the refusals did not use up the plan: unchanged, it still runs
                assert server.prep_install(facility, body)["ok"], target
                assert marker.exists() if target == "local" else len(reached) == 1, (target, reached)
                marker.unlink(missing_ok=True)
