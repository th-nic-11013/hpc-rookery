import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = 'env_install refuses a notice that does not match the signed plan, and installs nothing'


def env_install_refuses_an_edited_notice():
    """The notice is what the human says yes to, but only the other fields are
    signed: an edited notice could name one package while the signed command
    installed another. env_install rebuilds the notice from the signed fields
    and requires an exact match. A refusal runs nothing and does not use up
    the plan."""
    from hpc_codes import env, server

    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        ran = tmp / "uv-ran.txt"
        fake_uv = tmp / "uv"
        fake_uv.write_text(f'#!/bin/bash\necho "$@" >> {ran}\n')
        fake_uv.chmod(0o755)
        cfg = tmp / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}}))
        with patch.dict(os.environ, {"HOME": t, "HOKUSAI_CONFIG": str(cfg), "HPC_ENV_NO_INDEX": "1"}):
            with patch.object(env.shutil, "which", lambda name: str(fake_uv) if name == "uv" else None):
                plan = server.env_check("hokusai", ["nosuch-pkg-x7"], target="local")["plan"]
            assert plan["signature"], plan

            harmless = plan["notice"].replace("nosuch-pkg-x7", "ase")
            assert harmless != plan["notice"]
            missing = {k: v for k, v in plan.items() if k != "notice"}
            for tampered in ({**plan, "notice": harmless},
                             {**plan, "notice": plan["notice"] + "\n"},
                             {**plan, "notice": None},
                             missing):
                try:
                    server.env_install("hokusai", tampered)
                except ValueError as e:
                    assert "refused" in str(e) and "notice" in str(e), e
                else:
                    raise AssertionError("env_install ran a plan with a wrong notice")
                assert not ran.exists(), "a refused plan reached the installer"

            # a client may hand 12.0 back as 12: the notice reads the same
            sized = {**plan, "size": {"top_level_mb": [12.0, 30.0], "note": "n"}}
            assert env.notice(sized) == env.notice({**sized, "size": {"top_level_mb": [12, 30], "note": "n"}})

            # the refusals did not use up the plan: unchanged, it still runs
            assert server.env_install("hokusai", plan)["exit_code"] == 0
            assert "nosuch-pkg-x7" in ran.read_text()
