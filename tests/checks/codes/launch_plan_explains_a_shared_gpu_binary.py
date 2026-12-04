import os
import tempfile
from unittest.mock import patch
from checks._common import no_user_config

LABEL = "launch_plan says when a GPU build runs the CPU build's program, and flags a pack path off the record"

CPU_D3 = "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc"
GPU_D3 = "lammps-4jul2026-metatomic-d3-mpi-gpu-gcc"
D3_EXE = "~/software/mlip/2026.10/lammps-cpu-d3/bin/lmp_mpi"


def launch_plan_explains_a_shared_gpu_binary():
    """kairo N5 (live-f4-mlmd-1, 2026-12-02): the GPU plan named the GPU build but its
    executable was lammps-cpu-d3/bin/lmp_mpi, and the session told the human it was a
    launch_plan bug. The software_registry record says it is right: the GPU build is the
    same lmp_mpi (it links the CUDA libtorch) and the input puts the model on the GPU.
    The plan now says so (shares_executable_with, executable_note naming the GPU input),
    and a pack path outside the record's install_path is a warning."""
    from hpc_codes import server

    env = {k: v for k, v in os.environ.items()
           if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT", "HPC_SUBMIT_GUARD")}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOME": tmp}):
        uio = {"label": "UiO-66-conv", "atoms": 456}
        base = {"facility": "hokusai", "code": "lammps", "version": "4 Jul 2026", "toolchain": "gcc",
                "env_script": "~/software/mlip/2026.10/mlip_env.sh",
                "install_path": "~/software/mlip/2026.10/lammps-cpu-d3",
                "test_status": {"level": "none", "result": "pass"}}
        libs = ["EXTRA-PAIR", "ML-METATOMIC"]
        server.records_append("hokusai", "software_registry", [
            {**base, "build_id": CPU_D3, "variant": {"exe": "other", "target": "cpu", "libs": libs},
             "default": True, "date": "2026-11-07"},
            {**base, "build_id": GPU_D3, "variant": {"exe": "other", "target": "gpu", "libs": libs},
             "default": False, "date": "2026-11-29"}])

        g = server.launch_plan("hokusai", "lammps", "md_step", uio, device="gpu",
                               method={"dispersion": "D3(BJ)"})
        b = g["build"]
        assert b["build_id"] == GPU_D3 and b["executable"] == D3_EXE, b
        assert b["shares_executable_with"] == [CPU_D3], b
        assert "same program" in b["executable_note"] and "device cuda" in b["executable_note"], b
        assert not any("install_path" in w for w in g["warnings"]), g["warnings"]

        # the CPU plan names the GPU id as the sharer, without the GPU input
        c = server.launch_plan("hokusai", "lammps", "md_step", uio, device="cpu", build_id=CPU_D3)
        assert c["build"]["shares_executable_with"] == [GPU_D3], c["build"]
        assert "device cuda" not in c["build"]["executable_note"], c["build"]

        # a record whose install_path is not where the pack's map points: a warning
        server.records_append("hokusai", "software_registry", [
            {**base, "build_id": "lammps-4jul2026-metatomic-mpi-cpu-gcc",
             "install_path": "~/software/mlip/2026.10/lammps-elsewhere",
             "variant": {"exe": "other", "target": "cpu"}, "default": False, "date": "2026-11-07"}])
        o = server.launch_plan("hokusai", "lammps", "md_step", uio, device="cpu",
                               build_id="lammps-4jul2026-metatomic-mpi-cpu-gcc")
        assert "shares_executable_with" not in o["build"], o["build"]
        assert any("outside the build's software_registry install_path" in w for w in o["warnings"]), \
            o["warnings"]
