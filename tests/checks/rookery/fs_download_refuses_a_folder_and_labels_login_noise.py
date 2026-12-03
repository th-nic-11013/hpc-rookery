import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from checks._common import local_run_command

LABEL = 'fs_download refuses a folder with the next step; login shell noise is labelled, not the error'


def fs_download_refuses_a_folder_and_labels_login_noise():
    """kairo N3 (live-f14-place-1, live-f14-place-2): a worker called
    fs_download on a RASPA run's output/ folder. It failed with
    'sha256sum: ...: Is a directory' under two copies of HOKUSAI's
    '.bashrc: line 24: sq: command not found'. Now a folder is refused before
    any transfer, naming fs_compress + fs_download of the archive or the
    files one by one; a file still downloads and is checksum-verified; and
    run_command's error puts the command's own error first with the login
    shell's lines under a label."""
    from hpc_mcp import hpc_server
    from hpc_agent_core import middleware

    assert "A folder is refused" in hpc_server.fs_download.__doc__

    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(middleware, "run_command", local_run_command), \
            patch.dict(os.environ, {"HOKUSAI_HOST": "localhost"}):
        run = Path(tmp) / "place-W-N08"
        (run / "output").mkdir(parents=True)
        (run / "output" / "output_298_0.s0.txt").write_text("cycles\n")
        try:
            hpc_server.fs_download("hokusai", str(run / "output"), str(Path(tmp) / "dl" / "output"))
        except ValueError as e:
            msg = str(e)
        else:
            raise AssertionError("a folder was downloaded")
        assert "is a folder" in msg and "fs_compress" in msg and "one by one" in msg, msg
        assert f'archive_path="{run / "output"}.tar.gz"' in msg, msg
        assert "Is a directory" not in msg and not (Path(tmp) / "dl" / "output").exists(), msg

        # the file route still works and is verified
        sent = []

        def no_transfer(transport):
            sent.append(transport)
            src = run / "output" / "output_298_0.s0.txt"
            (Path(tmp) / "dl" / src.name).write_bytes(src.read_bytes())

        with patch.object(middleware, "_transfer", no_transfer):
            got = hpc_server.fs_download("hokusai", str(run / "output" / "output_298_0.s0.txt"),
                                         str(Path(tmp) / "dl" / "output_298_0.s0.txt"))
        assert got["verified"] and got["bytes"] == 7 and sent, got

    # run_command: the command's own error first, the login noise labelled once
    noise = "/home/u/.bashrc: line 24: sq: command not found"
    err = f"{noise}\n{noise}\nsha256sum: agent/x: No such file or directory"
    out = middleware._without_login_noise(err)
    first, label = out.splitlines()
    assert first == "sha256sum: agent/x: No such file or directory", out
    assert label.startswith("[login shell noise") and label.count("sq: command not found") == 1, out
    assert middleware._without_login_noise("plain failure") == "plain failure"
    assert middleware._without_login_noise(noise).startswith("[login shell noise")

    frontend = SimpleNamespace(timeout=10, max_timeouts=3,
                               cmd=lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr=err))
    with patch.object(middleware, "get_frontend", lambda fac: frontend), \
            patch.object(middleware, "_looks_unreachable", lambda d, c: False), \
            patch.object(middleware.config, "config_path", lambda fac: Path(__file__)):
        try:
            middleware.run_command("hokusai", "sha256sum agent/x")
        except RuntimeError as e:
            assert str(e).startswith("sha256sum: agent/x: No such file"), e
            assert "[login shell noise" in str(e), e
        else:
            raise AssertionError("a failed command returned")
