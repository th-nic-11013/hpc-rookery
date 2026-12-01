import os
import tempfile
from unittest.mock import patch
from checks._common import no_user_config

LABEL = 'launch_plan names the build binary and takes device="cpu" with a layout'

MODEL = "uio66-r3-mh-f32 (Default head), metatomic export mace-uio66-r3-m0-f32.pt"
CPU_D3 = "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc"


def launch_plan_names_the_build_binary():
    """kairo live-mlmd-1 (2026-11-30), gaps 4 and 9. The D3 CPU build has only
    bin/lmp_mpi, but the plan named no binary and the job script guessed `lmp`;
    the plan now gives build.executable from the pack's LAMMPS_EXE for the
    planned build (CPU and GPU). And launch_plan(device="cpu", layout="1x56")
    was refused as if device meant a GPU; on a CPU pack device="cpu" is the
    default spelled out, so it takes a layout, while device="gpu" still does not."""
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
        server.records_append("hokusai", "software_registry", [
            {**base, "build_id": CPU_D3, "variant": {"exe": "other", "target": "cpu"},
             "default": True, "date": "2026-11-07"},
            {**base, "build_id": "lammps-4jul2026-metatomic-d3-mpi-gpu-gcc",
             "variant": {"exe": "other", "target": "gpu"}, "default": False, "date": "2026-11-29"}])
        server.records_append("hokusai", "benchmarks", [{
            "id": f"probe-lammps-uio66conv-cpu-1x{t}", "facility": "hokusai", "partition": "mpc",
            "node_type": "MPC (bwmpc), 112 cores", "code": "lammps", "version": "4 Jul 2026",
            "build_id": CPU_D3,
            "system": {"label": "UiO-66-conv", "atoms": 456, "periodic": "xyz", "kpoints": "none",
                       "elements": {"Zr": 24, "O": 128, "C": 192, "H": 112}},
            "method": {"model": MODEL, "precision": "f32", "interface": "LAMMPS pair_style metatomic",
                       "device": "cpu"},
            "run_type": "md_step", "nodes": 1, "ranks_per_node": 1, "threads_per_rank": t,
            "job_id": None, "date": "2026-11-30", "valid": True,
            "metric": {"name": "s_per_step", "value": v}} for t, v in ((28, 0.240574), (56, 0.209356))])

        # gap 9: the S2 call as the planner made it
        p = server.launch_plan("hokusai", "lammps", "md_step", uio, steps=20000, device="cpu",
                               build_id=CPU_D3, nodes=1, layout="1x56")
        assert p["layout"] == {"nodes": 1, "ranks_per_node": 1, "threads_per_rank": 56}, p["layout"]
        assert p["basis"]["match"] == "exact", p["basis"]
        # gap 4: the binary of the planned build, never a guessed name
        assert p["build"]["executable"] == "~/software/mlip/2026.10/lammps-cpu-d3/bin/lmp_mpi", p["build"]
        g = server.launch_plan("hokusai", "lammps", "md_step", uio, device="gpu")
        assert g["build"]["executable"].endswith("/bin/lmp_mpi"), g["build"]

        try:
            server.launch_plan("hokusai", "lammps", "md_step", uio, device="gpu", nodes=1, layout="1x28")
        except ValueError as exc:
            assert 'device="gpu"' in str(exc), str(exc)
        else:
            raise AssertionError("a GPU plan took layout=")
