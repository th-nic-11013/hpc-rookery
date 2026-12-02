import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = 'launch_plan signs a GPU pack\'s memory per run type (leapfrog LF-3)'


def launch_plan_signs_gpu_memory_per_run_type():
    """leapfrog's lfq shares a GPU by memory (custom_attributes.gpu_mem_mib,
    default 12500 MiB). The plan signed {}, and the guard lets the agent add
    only custom_attributes.signal, so a scoring job could not ask for 3 GB and
    waited behind training (kairo LF-3). A GPU pack's <CODE>_GPU_MEM_MIB now
    puts the memory for the run type into the signed plan: the guard takes it
    as planned and refuses any other value. Without the value nothing changes.
    The pack values are hokusai's plus the table, patched here: no private
    facility is read."""
    from hpc_agent_core import submit_guard
    from hpc_agent_core.models import JobSpec
    from hpc_codes import launch, packs, server

    real = packs.pack_values

    def with_table(facility, code):
        vals = dict(real(facility, code))
        if code == "mace":
            vals["MACE_GPU_MEM_MIB"] = {"train": 12500, "single_point": 3000}
        return vals

    env = {k: v for k, v in os.environ.items()
           if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT", "HPC_SUBMIT_GUARD")}
    with tempfile.TemporaryDirectory() as tmp:
        env.update(HOME=tmp, HPC_RECORDS_USER_DIR=str(pathlib.Path(tmp) / "records"), HPC_SUBMIT_GUARD="1")
        with patch.dict(os.environ, env, clear=True):
            server.records_append("hokusai", "software_registry", {
                "build_id": "mace-0.3.14-venv-gpu-uv", "facility": "hokusai", "code": "mace",
                "version": "0.3.14", "variant": {"exe": "other", "target": "gpu"}, "toolchain": "gcc",
                "install_path": "software/mlip/2026.10", "env_script": "~/software/mlip/2026.10/mlip_env.sh",
                "test_status": {"level": "none", "result": "pass"}, "default": True, "date": "2026-10-15"})
            uio = {"atoms": 456}

            # no table: the plan is as before (the facility's default applies at submit)
            plain = server.launch_plan("hokusai", "mace", "train", uio)
            assert "custom_attributes" not in plain["job_spec"]["attributes"], plain["job_spec"]

            with patch.object(launch.packs, "pack_values", with_table):
                score = server.launch_plan("hokusai", "mace", "single_point", uio)
                train = server.launch_plan("hokusai", "mace", "train", uio)
                try:
                    server.launch_plan("hokusai", "mace", "md_step", uio)
                except ValueError as e:
                    assert "MACE_GPU_MEM_MIB" in str(e) and "md_step" in str(e), e
                else:
                    raise AssertionError("a run type the table does not name was planned")
            assert score["job_spec"]["attributes"]["custom_attributes"] == {"gpu_mem_mib": "3000"}, score
            assert train["job_spec"]["attributes"]["custom_attributes"] == {"gpu_mem_mib": "12500"}, train
            assert "3000 MiB of GPU memory" in score["basis"]["why"], score["basis"]

            def spec(plan, mem=None, drop=False):
                js = {k: v for k, v in plan["job_spec"].items()}
                att = dict(js["attributes"], duration="00:15:00")
                if drop:
                    att.pop("custom_attributes")
                elif mem is not None:
                    att["custom_attributes"] = {"gpu_mem_mib": mem}
                return JobSpec.model_validate({**js, "attributes": att, "name": "t",
                                               "executable": "python predict.py", "directory": "~/agent/work/t"})

            submit_guard.check_signature("hokusai", spec(score))          # as planned: taken
            for bad in (spec(score, mem="12500"), spec(score, mem="1000"), spec(score, drop=True),
                        spec(plain, mem="3000")):
                try:
                    submit_guard.check_signature("hokusai", bad)
                except ValueError as e:
                    assert "gpu_mem_mib" in str(e), e
                else:
                    raise AssertionError(f"guard took {bad.attributes.custom_attributes}")
