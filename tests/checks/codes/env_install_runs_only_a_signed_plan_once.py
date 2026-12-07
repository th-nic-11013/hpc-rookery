import json
import os
import pathlib
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from checks._common import local_run_command

LABEL = 'env_check writes a signed install plan for missing packages; env_install runs only that plan, once'


def _refused(fn, *args, match: str):
    try:
        fn(*args)
    except ValueError as e:
        assert match in str(e), (match, str(e))
    else:
        raise AssertionError(f"not refused ({match})")


def env_install_runs_only_a_signed_plan_once():
    """No hidden installs (kairo-minimal-start-plan.md). env_check is
    read-only and, for missing packages, writes the plan itself: where, the
    exact command, size (index lookups are off here), a notice, and a G95-key
    signature. env_install refuses an edited, unsigned, blocked, stale,
    reused or other-facility plan, and runs a good one exactly once. A local
    plan runs a fake uv here (nothing is installed); a cluster plan installs
    only into a recorded build's environment, over a stubbed SSH layer, and
    is blocked without pip or internet. Requirement strings that could be
    options, URLs or shell are refused."""
    from hpc_codes import env, server

    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        cfg = tmp / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}}))
        environ = {k: v for k, v in os.environ.items() if k not in ("HOKUSAI_HOST",)}
        environ.update(HOME=t, HOKUSAI_CONFIG=str(cfg), HPC_RECORDS_USER_DIR=str(tmp / "records"),
                       HPC_ENV_NO_INDEX="1")
        with patch.dict(os.environ, environ, clear=True):
            # ---- specs: plain requirements only
            for bad in (["ase; rm -rf ~"], ["--index-url=http://x", "ase"], ["git+https://x/ase"],
                        ["./ase"], "ase", []):
                _refused(server.env_check, "hokusai", bad, "local", match="requirement")

            # ---- local: this interpreter; a present package passes, a missing one gets a plan
            fake_uv = tmp / "bin" / "uv"
            fake_uv.parent.mkdir()
            ran = tmp / "uv-ran.txt"
            fake_uv.write_text(f'#!/bin/bash\necho "$@" >> {ran}\necho "fake uv: nothing installed"\n')
            fake_uv.chmod(0o755)
            with patch.object(env.shutil, "which", lambda name: str(fake_uv) if name == "uv" else None):
                ok = server.env_check("hokusai", ["pyyaml>=5"], target="local")
                assert ok["ok"] and ok["plan"] is None and ok["missing"] == [], ok
                assert ok["where"]["python"] and ok["server"]["python"] == sys.executable, ok
                res = server.env_check("hokusai", ["pyyaml", "nosuch-pkg-e0>=1.0"], target="local",
                                       why="yagura cif_inspect, structure_to_extxyz (S1)")
            assert not res["ok"] and res["missing"] == ["nosuch-pkg-e0>=1.0"], res
            plan = res["plan"]
            assert plan["argv"] == [str(fake_uv), "pip", "install", "--python", res["where"]["python"],
                                    "nosuch-pkg-e0>=1.0"], plan["argv"]
            assert plan["signature"].startswith("g95i.v1.") and plan["blocked"] is None, plan
            assert plan["size"]["top_level_mb"] is None and "unknown" in plan["size"]["note"], plan["size"]
            for want in ("Missing software: nosuch-pkg-e0>=1.0", "Command: ", "Needed for: yagura cif_inspect",
                         "Nothing is installed until a human says yes"):
                assert want in plan["notice"], (want, plan["notice"])
            assert not ran.exists(), "env_check ran the installer"

            # refused: edited, unsigned, another facility, stale
            _refused(server.env_install, "hokusai", {**plan, "packages": ["evil"]}, match="no valid signature")
            _refused(server.env_install, "hokusai", {**plan, "argv": ["/bin/sh", "-c", "true"]},
                     match="no valid signature")
            _refused(server.env_install, "hokusai", {**plan, "signature": None}, match="no valid signature")
            _refused(server.env_install, "rikyu", plan, match="made for facility 'hokusai'")
            old = {k: v for k, v in plan.items() if k not in ("signature", "notice")}
            old["made"] = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")
            old["signature"] = env.sign(old)
            old["notice"] = env.notice(old)
            _refused(server.env_install, "hokusai", old, match="older than 24 h")

            # the good plan runs exactly its argv, once; the re-check still finds it missing (fake uv)
            out = server.env_install("hokusai", plan)
            assert ran.read_text().split() == ["pip", "install", "--python", res["where"]["python"],
                                               "nosuch-pkg-e0>=1.0"], ran.read_text()
            assert out["exit_code"] == 0 and out["ok"] is False, out
            assert out["after"]["missing"] == ["nosuch-pkg-e0>=1.0"], out["after"]
            assert out["restart"] is None, out         # this server's own interpreter
            _refused(server.env_install, "hokusai", plan, match="already used")
            used = json.loads((tmp / ".hpc-agent" / "env_install_used.json").read_text())
            assert used == [plan["signature"]], used

            # no uv and no pip: blocked, unsigned, refused
            with patch.object(env.shutil, "which", lambda name: None), \
                    patch.object(env, "_check_local", lambda py, d: {
                        "python": "/opt/py/bin/python", "version": "3.12.1", "pip": False,
                        "packages": {x: None for x in d}}):
                b = server.env_check("hokusai", ["ase"], target="local", python="/opt/py/bin/python")
            assert b["plan"]["blocked"].startswith("no installer") and b["plan"]["signature"] is None, b["plan"]
            _refused(server.env_install, "hokusai", b["plan"], match="blocked")
            _refused(server.env_check, "hokusai", ["ase"], "local", None, None, "python3", match="absolute")

            # ---- cluster: only a recorded build's environment
            _refused(server.env_check, "hokusai", ["fpsample"], "cluster", match="needs code")
            build = {"build_id": "mace-0.3.14-fake", "facility": "hokusai", "code": "mace",
                     "version": "0.3.14", "variant": {"exe": "other", "target": "gpu"},
                     "toolchain": "fake", "install_path": "~/software/mlip/2026.10",
                     "env_script": "~/software/mlip/2026.10/mlip_env.sh",
                     "test_status": {"level": "none", "result": "pass"}, "default": True, "date": "2026-11-30"}
            server.records_append("hokusai", "software_registry", build)
            sent = []

            def reply(pip=True, net="200", have=None):
                def run(facility, cmd, timeout=None):
                    sent.append(cmd)
                    o = {"python": "/home/u/software/mlip/2026.10/venv/bin/python", "version": "3.12.4",
                         "pip": pip, "packages": {"fpsample": have, "ase": "3.26.0"}}
                    return f"ENV_JSON={json.dumps(o)}\nNET_CODE={net}\n"
                return run

            with patch.object(env, "run_command", reply()):
                c = server.env_check("hokusai", ["ase>=3.23", "fpsample"], code="mace", why="replay FPS")
            assert len(sent) == 1 and "source ~/software/mlip/2026.10/mlip_env.sh" in sent[0], sent
            for bad in ("pip install", "rm ", "mkdir", ">>"):
                assert bad not in sent[0], (bad, sent[0])
            assert c["missing"] == ["fpsample"] and c["where"]["build_id"] == "mace-0.3.14-fake", c
            p = c["plan"]
            assert p["command"] == "source ~/software/mlip/2026.10/mlip_env.sh && python -m pip install fpsample", p
            assert p["argv"] is None and p["signature"] and "hokusai login node, mace-0.3.14-fake" in p["notice"], p
            sent.clear()
            with patch.object(env, "run_command", reply(have="1.0.2")):
                out = server.env_install("hokusai", p)
            assert sent[0] == f"( {p['command']} ) </dev/null 2>&1" and len(sent) == 2, sent
            assert out["ok"] and out["after"]["missing"] == [] and out["restart"] is None, out
            for kw, why in (({"net": "000"}, "no internet"), ({"pip": False}, "has no pip")):
                with patch.object(env, "run_command", reply(**kw)):
                    blk = server.env_check("hokusai", ["fpsample"], code="mace")["plan"]
                assert why in blk["blocked"] and blk["signature"] is None, blk

            # the check command itself runs in a bash (a local stand-in for the login node)
            shim = tmp / "shim"
            shim.mkdir()
            (shim / "python").symlink_to(sys.executable)
            (shim / "curl").write_text("#!/bin/bash\nprintf 000\nexit 6\n")
            (shim / "curl").chmod(0o755)
            envsh = tmp / "env.sh"
            envsh.write_text(f"export PATH={shim}:$PATH\n")
            server.records_append("hokusai", "software_registry",
                                  {**build, "build_id": "mace-local-shim", "default": False,
                                   "env_script": str(envsh)})
            with patch.object(env, "run_command", local_run_command):
                real = server.env_check("hokusai", ["pyyaml", "nosuch-pkg-e0"], code="mace",
                                        build_id="mace-local-shim")
            assert [r["ok"] for r in real["packages"]] == [True, False], real["packages"]
            assert "no internet" in (real["plan"]["blocked"] or "") or "no pip" in (real["plan"]["blocked"] or ""), \
                real["plan"]
