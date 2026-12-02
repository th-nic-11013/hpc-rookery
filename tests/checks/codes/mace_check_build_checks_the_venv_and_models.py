import hashlib
import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import local_run_command

LABEL = 'mace_check_build checks the venv and the foundation models on the login node'


def mace_check_build_checks_the_venv_and_models():
    """kairo's S0 gate for a MACE run (live-mace-1): the real shell command against a fake build
    (env script, python printing the versions, sha256sum) and a fake model table in a temporary
    folder. ok needs the env script, mace-torch at the recorded version, every model with its
    sha256 and its replay data at the recorded size; a missing float32 copy is only reported."""
    from hpc_codes import server
    from hpc_codes.mace import tools
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(tools, "_run_with_exit", _local_run_with_exit), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOKUSAI_HOST": "localhost"}):
        tmp = pathlib.Path(tmp)
        bin_dir = tmp / "venv" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "python").write_text(
            '#!/bin/bash\n[ -n "$FAKE_NO_MACE" ] && { echo "ModuleNotFoundError: mace"; exit 1; }\n'
            'echo "MACE=${FAKE_MACE:-0.3.14}"; echo TORCH=2.14.1+cu132; echo CUDA=13.2\n')
        (bin_dir / "sha256sum").write_text(
            '#!/bin/bash\npython3 -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],\'rb\').read()).hexdigest(), sys.argv[1])" "$1"\n')
        for f in bin_dir.iterdir():
            f.chmod(0o755)
        env = tmp / "venv" / "env.sh"
        env.write_text(f'export PATH={bin_dir}:$PATH\n')
        models = tmp / "models"
        models.mkdir()
        (models / "m.model").write_bytes(b"model bytes")
        (models / "m-f32.model").write_bytes(b"f32")
        (models / "replay.extxyz").write_bytes(b"x" * 100)
        table = {"m": {"model": str(models / "m.model"), "dtype": "float64",
                       "sha256": hashlib.sha256(b"model bytes").hexdigest(),
                       "replay": {"path": str(models / "replay.extxyz"), "bytes": 100}},
                 "mp": {"model": str(models / "mp.model"), "dtype": "float64", "sha256": "0" * 64}}
        values = {"MACE_MODELS": table}
        server.records_append("hokusai", "software_registry", {
            "build_id": "mace-0.3.14-fake", "facility": "hokusai", "code": "mace", "version": "0.3.14",
            "variant": {"exe": "other", "target": "gpu"}, "toolchain": "fake",
            "install_path": str(tmp / "venv"), "env_script": str(env), "data_dir": str(models),
            "test_status": {"level": "smoke", "result": "pass"}, "default": True, "date": "2026-11-30"})
        with patch.object(tools.packs, "pack_values", lambda f, code: values):
            r = server.mace_check_build("hokusai", "mace-0.3.14-fake", model="m")
            assert r["ok"] and r["mace_version"] == "0.3.14" and r["torch_cuda"] == "13.2", r
            row = r["models"]["m"]
            assert row["sha256_ok"] and row["f32_copy_ok"] and row["replay_ok"], row
            # all models: mp's file is missing
            r = server.mace_check_build("hokusai", "mace-0.3.14-fake")
            assert not r["ok"] and r["models"]["mp"]["model_ok"] is False, r
            assert any("mp: model file" in p for p in r["problems"]), r["problems"]
            # a changed model, a short replay file, a missing f32 copy (reported only)
            (models / "m.model").write_bytes(b"other bytes")
            (models / "replay.extxyz").write_bytes(b"x" * 10)
            (models / "m-f32.model").unlink()
            r = server.mace_check_build("hokusai", "mace-0.3.14-fake", model="m")
            row = r["models"]["m"]
            assert not r["ok"] and row["sha256_ok"] is False and row["replay_ok"] is False, r
            assert row["f32_copy_ok"] is False and len(r["problems"]) == 2, r["problems"]
            (models / "m.model").write_bytes(b"model bytes")
            (models / "replay.extxyz").write_bytes(b"x" * 100)
            # another mace-torch version, then none at all
            with patch.dict(os.environ, {"FAKE_MACE": "0.3.16"}):
                r = server.mace_check_build("hokusai", "mace-0.3.14-fake", model="m")
            assert not r["ok"] and "0.3.16 imports" in r["problems"][0], r["problems"]
            with patch.dict(os.environ, {"FAKE_NO_MACE": "1"}):
                r = server.mace_check_build("hokusai", "mace-0.3.14-fake", model="m")
            assert not r["ok"] and r["mace_version"] is None, r
            try:
                server.mace_check_build("hokusai", "mace-0.3.14-fake", model="nope")
            except ValueError as e:
                assert "known: m, mp" in str(e), e
            else:
                raise AssertionError("an unknown model was checked")
        # HOKUSAI's real pack: the table is read, the build resolves
        assert "mace-matpes-r2scan-0" in tools.packs.pack_values("hokusai", "mace")["MACE_MODELS"]


def _local_run_with_exit(facility, body, timeout=None):
    out = local_run_command(facility, f"( {body} ) </dev/null 2>&1; echo HPC_CODES_EXIT=$?")
    lines = out.rstrip("\n").splitlines()
    return int(lines[-1].split("=", 1)[1]), lines[:-1]
