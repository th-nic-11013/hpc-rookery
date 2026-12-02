import os
import tempfile
from unittest.mock import patch
from checks._common import no_user_config

LABEL = 'launch_plan picks a GPU partition of the pack (partition="gpu_i") and signs it'


def launch_plan_picks_a_gpu_partition():
    """kairo live-mace-1 (M3): HOKUSAI's short-test GPU partition gpu_i (bwgpu4, 24 h) was unreachable:
    the signed queue_name came only from MACE_PARTITION ("gpu"), and the submit guard refuses any other.
    partition= picks among MACE_PARTITIONS; the plan names the partition's wall-time limit; anything
    else, and partition= on a CPU plan or a CPU pack, is refused. The default plan is unchanged."""
    from hpc_codes import packs, server
    from hpc_codes.cp2k import tools

    def must_not_run(*_):
        raise AssertionError("launch_plan reached run_command")
    env = {k: v for k, v in os.environ.items() if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT")}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp}), \
            patch.object(tools, "run_command", must_not_run):
        server.records_append("hokusai", "software_registry", {
            "facility": "hokusai", "toolchain": "gcc", "install_path": "software/mlip/2026.10",
            "env_script": "~/software/mlip/2026.10/mlip_env.sh",
            "test_status": {"level": "none", "result": "pass"}, "default": True, "date": "2026-10-15",
            "build_id": "mace-0.3.14-venv-gpu-uv", "code": "mace", "version": "0.3.14",
            "variant": {"exe": "other", "target": "gpu"}})
        sysm = {"atoms": 92, "label": "Zr-formate"}

        default = server.launch_plan("hokusai", "mace", "train", sysm, gpus=1)
        assert default["job_spec"]["attributes"] == {"queue_name": "gpu"}, default["job_spec"]
        assert any("partition gpu: at most 72:00:00" in w for w in default["warnings"]), default["warnings"]

        short = server.launch_plan("hokusai", "mace", "train", sysm, gpus=1, partition="gpu_i")
        js = short["job_spec"]
        assert js["attributes"] == {"queue_name": "gpu_i"}, js
        assert js["resources"] == default["job_spec"]["resources"], js["resources"]   # same 1-GPU layout
        assert any("partition gpu_i: at most 24:00:00" in w for w in short["warnings"]), short["warnings"]
        assert short["estimate"] is None

        for call, text in (
                (lambda: server.launch_plan("hokusai", "mace", "train", sysm, partition="mpc"), "not one of"),
                (lambda: server.launch_plan("hokusai", "mace", "train", sysm, device="cpu", partition="gpu_i"),
                 "GPU pack's GPU partitions"),
                (lambda: server.launch_plan("hokusai", "cp2k", "single_point", {"atoms": 384},
                                            partition="gpu_i"), "GPU pack's GPU partitions")):
            try:
                call()
            except ValueError as e:
                assert text in str(e), f"{text!r} not in: {e}"
            else:
                raise AssertionError(f"launch_plan did not refuse ({text})")

        # a pack with no MACE_PARTITIONS takes only its own MACE_PARTITION
        vals = {k: v for k, v in packs.pack_values("hokusai", "mace").items() if k != "MACE_PARTITIONS"}
        with patch.object(packs, "pack_values", lambda *_: vals):
            assert server.launch_plan("hokusai", "mace", "train", sysm,
                                      partition="gpu")["job_spec"]["attributes"]["queue_name"] == "gpu"
            try:
                server.launch_plan("hokusai", "mace", "train", sysm, partition="gpu_i")
            except ValueError as e:
                assert "(gpu;" in str(e), e
            else:
                raise AssertionError("gpu_i was planned without MACE_PARTITIONS")
