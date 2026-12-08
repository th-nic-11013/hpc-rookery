import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = "env_check takes uv from the target venv's own bin folder when uv is off the server PATH (R6-4)"


def _fake(path: pathlib.Path, body: str = "#!/bin/bash\necho fake\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def env_check_finds_the_target_venvs_own_uv():
    """R6-4 (2026-12-08): a local PyPI plan (packmol into the yagura venv) came
    back blocked with "uv is not on PATH and ... has no pip". A uv installed in
    the target venv's own bin folder is now taken (after PATH, before the home
    spots), recorded in the signed plan's installer, and named in the notice.
    No pip fallback: with no uv anywhere and no pip the plan stays blocked and
    the message says the venv's bin folder was searched."""
    from hpc_codes import env, server

    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        cfg = tmp / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}}))
        venv_py = tmp / "venv" / "bin" / "python"
        _fake(venv_py)
        no_pip = lambda py, d: {"python": str(venv_py), "version": "3.12.1", "pip": False,
                                "packages": {x: None for x in d}}
        environ = {k: v for k, v in os.environ.items() if k not in ("HOKUSAI_HOST",)}
        environ.update(HOME=t, HOKUSAI_CONFIG=str(cfg), HPC_RECORDS_USER_DIR=str(tmp / "records"),
                       HPC_ENV_NO_INDEX="1", PATH="/usr/bin:/bin")
        with patch.dict(os.environ, environ, clear=True), \
                patch.object(env.shutil, "which", lambda name: None), \
                patch.object(env, "_check_local", no_pip):
            def plan():
                return server.env_check("hokusai", ["packmol==100.4.0"], target="local",
                                        python=str(venv_py))["plan"]

            b = plan()
            assert b["blocked"] and b["signature"] is None and b["argv"] is None, b
            assert "target venv's bin folder" in b["blocked"], b["blocked"]

            own = venv_py.parent / "uv"
            _fake(own)
            # a ~/.local/bin/uv also exists: the venv's own uv still comes first
            _fake(tmp / ".local" / "bin" / "uv")
            p = plan()
            assert p["blocked"] is None and p["signature"], p
            assert p["argv"] == [str(own), "pip", "install", "--python", str(venv_py), "packmol==100.4.0"], p["argv"]
            assert p["installer"]["name"] == "uv" and p["installer"]["path"] == str(own), p["installer"]
            assert p["installer"]["found"].startswith("the target venv's own bin folder"), p["installer"]
            assert "Installer: uv found at the target venv's own bin folder" in p["notice"], p["notice"]
            assert env._valid({k: v for k, v in p.items() if k != "notice"}), "installer field not signed"
