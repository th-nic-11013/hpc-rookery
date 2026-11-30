import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = "env_check finds uv in ~/.local/bin or ~/.cargo/bin off the server PATH; a blocked plan names PATH and the fix"


def _fake_uv(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\necho fake uv\n")
    path.chmod(0o755)


def env_check_finds_uv_in_the_home_bin_folders():
    """live-seva-min-1 (2026-11-30): a kairo server's PATH is the machine's
    hpc_path, which left out ~/.local/bin, so a local plan came back blocked
    although uv was installed there. env_check now tries ~/.local/bin/uv, then
    ~/.cargo/bin/uv, records which one in plan["installer"], and signs the
    plan. With no uv anywhere and no pip it stays blocked and unsigned, and
    `blocked` names the PATH it searched and the hpc_path fix."""
    from hpc_codes import env, server

    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        cfg = tmp / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}}))
        no_pip = lambda py, d: {"python": "/opt/py/bin/python", "version": "3.12.1", "pip": False,
                                "packages": {x: None for x in d}}
        environ = {k: v for k, v in os.environ.items() if k not in ("HOKUSAI_HOST",)}
        environ.update(HOME=t, HOKUSAI_CONFIG=str(cfg), HPC_RECORDS_USER_DIR=str(tmp / "records"),
                       HPC_ENV_NO_INDEX="1", PATH="/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")
        with patch.dict(os.environ, environ, clear=True), \
                patch.object(env.shutil, "which", lambda name: None), \
                patch.object(env, "_check_local", no_pip):
            def plan():
                return server.env_check("hokusai", ["ase"], target="local", python="/opt/py/bin/python")["plan"]

            # nothing anywhere: blocked, unsigned, and the message says where it looked and what to do
            b = plan()
            assert b["signature"] is None and b["argv"] is None and b["installer"] is None, b
            for want in ("no installer", "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", "~/.local/bin/uv",
                         "~/.cargo/bin/uv", "hpc_path", "machine.json"):
                assert want in b["blocked"], (want, b["blocked"])
            assert "Blocked: " in b["notice"], b["notice"]

            # a non-executable file is not an installer
            cargo = tmp / ".cargo" / "bin" / "uv"
            cargo.parent.mkdir(parents=True)
            cargo.write_text("not a program\n")
            assert plan()["blocked"], "a non-executable ~/.cargo/bin/uv was taken"

            # ~/.cargo/bin/uv
            _fake_uv(cargo)
            c = plan()
            assert c["blocked"] is None and c["signature"].startswith("g95i.v1."), c
            assert c["argv"][0] == str(cargo), c["argv"]
            assert c["installer"] == {"name": "uv", "path": str(cargo),
                                      "found": "~/.cargo/bin/uv (not on the server PATH)"}, c["installer"]
            assert "Installer: uv found at ~/.cargo/bin/uv" in c["notice"], c["notice"]

            # ~/.local/bin/uv comes first
            local = tmp / ".local" / "bin" / "uv"
            _fake_uv(local)
            l = plan()
            assert l["argv"] == [str(local), "pip", "install", "--python", "/opt/py/bin/python", "ase"], l["argv"]
            assert l["installer"]["path"] == str(local) and l["installer"]["found"].startswith("~/.local/bin/uv"), l
            assert env._valid({k: v for k, v in l.items() if k != "notice"}), "the installer field is not signed"

        # uv on PATH is still taken first and recorded as such
        with patch.dict(os.environ, environ, clear=True), \
                patch.object(env.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None), \
                patch.object(env, "_check_local", no_pip):
            p = server.env_check("hokusai", ["ase"], target="local", python="/opt/py/bin/python")["plan"]
        assert p["installer"] == {"name": "uv", "path": "/usr/bin/uv", "found": "PATH"}, p["installer"]
        assert "Installer:" not in p["notice"], p["notice"]
