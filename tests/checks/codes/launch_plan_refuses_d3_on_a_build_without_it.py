import os
import tempfile
from unittest.mock import patch
from checks._common import no_user_config

LABEL = 'launch_plan refuses a D3 method on a LAMMPS build without EXTRA-PAIR'

MODEL = "uio66-r3-mh-f32 (Default head), metatomic export mace-uio66-r3-m0-f32.pt"


def launch_plan_refuses_d3_on_a_build_without_it():
    """kairo F4-5 (live-f4-mlmd-1, leg 2's S2): launch_plan with method.dispersion "D3(BJ)" and no build_id
    took HOKUSAI's default LAMMPS build, which has no pair_style dispersion/d3 (no EXTRA-PAIR), so the job it
    signed would stop at the input. Such a plan is refused, naming the builds that have EXTRA-PAIR; with one of
    them, or without dispersion, the plan is as before. A build with no recorded libs is not judged."""
    from hpc_codes import server

    env = {k: v for k, v in os.environ.items()
           if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT", "HPC_SUBMIT_GUARD")}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOME": tmp}):
        base = {"facility": "hokusai", "code": "lammps", "version": "4 Jul 2026", "toolchain": "gcc",
                "env_script": "~/software/mlip/2026.10/mlip_env.sh",
                "test_status": {"level": "none", "result": "pass"}, "date": "2026-11-30"}
        libs = ["KSPACE", "ML-METATOMIC", "OPENMP", "PLUMED"]
        server.records_append("hokusai", "software_registry", [
            {**base, "build_id": "lammps-4jul2026-metatomic-mpi-cpu-gcc", "default": True,
             "install_path": "~/software/mlip/2026.10/lammps-cpu",
             "variant": {"exe": "other", "target": "cpu", "libs": libs}},
            {**base, "build_id": "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc", "default": False,
             "install_path": "~/software/mlip/2026.10/lammps-cpu-d3",
             "variant": {"exe": "other", "target": "cpu", "libs": ["EXTRA-PAIR"] + libs}}])
        uio = {"label": "UiO-66-conv", "atoms": 456}
        d3 = {"model": MODEL, "dispersion": "D3(BJ)"}

        try:
            server.launch_plan("hokusai", "lammps", "md_step", uio, d3, steps=1000)
        except ValueError as e:
            msg = str(e)
            assert "EXTRA-PAIR" in msg and "lammps-4jul2026-metatomic-mpi-cpu-gcc has none" in msg, msg
            assert "pass build_id (lammps-4jul2026-metatomic-d3-mpi-cpu-gcc)" in msg, msg
        else:
            raise AssertionError("a D3 method on the build without EXTRA-PAIR was planned")

        ok = server.launch_plan("hokusai", "lammps", "md_step", uio, d3, steps=1000,
                                build_id="lammps-4jul2026-metatomic-d3-mpi-cpu-gcc")
        assert ok["build"]["build_id"] == "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc", ok["build"]
        plain = server.launch_plan("hokusai", "lammps", "md_step", uio, {"model": MODEL}, steps=1000)
        assert plain["build"]["build_id"] == "lammps-4jul2026-metatomic-mpi-cpu-gcc", plain["build"]
        none = server.launch_plan("hokusai", "lammps", "md_step", uio, {"model": MODEL, "dispersion": "none"},
                                  steps=1000)
        assert none["build"]["build_id"] == "lammps-4jul2026-metatomic-mpi-cpu-gcc", none["build"]
