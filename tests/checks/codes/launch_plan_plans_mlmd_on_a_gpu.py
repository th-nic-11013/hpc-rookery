import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import no_user_config

LABEL = 'launch_plan plans MLMD on a GPU and says when the GPU is worth the wait'

MODEL = "uio66-r3-mh-f32 (Default head), metatomic export mace-uio66-r3-m0-f32.pt"


def launch_plan_plans_mlmd_on_a_gpu():
    """MLMD benchmark gap 2 (2026-11-29/30): launch_plan sized CPU MLMD from the
    records but refused device="gpu" for the lammps pack, so the GPU-vs-CPU
    answer (7.4x per step against the fastest pinned CPU layout; the GPU run
    finishes first while its extra queue wait stays under ~85 % of the CPU wall
    time, note 2026-11-30-83f9) was worked out by hand. With HOKUSAI's
    LAMMPS_GPU, device="gpu" plans one GPU from the GPU records, and a plan with
    timings on both devices carries device_choice with those numbers. A CPU
    layout on part of a node warns that its timing assumed a quiet node and
    names the fastest layout; the default (cheapest) is unchanged. Records are
    the benchmark's values, written to a temporary user folder."""
    from hpc_agent_core import submit_guard
    from hpc_agent_core.models import JobSpec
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
            {**base, "build_id": "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc",
             "variant": {"exe": "other", "target": "cpu"}, "default": True, "date": "2026-11-07"},
            {**base, "build_id": "lammps-4jul2026-metatomic-d3-mpi-gpu-gcc",
             "variant": {"exe": "other", "target": "gpu"}, "default": False, "date": "2026-11-29"}])

        def bench(dev, R, T, value, tag):
            gpu = dev == "gpu"
            return {"id": f"probe-lammps-uio66conv-{dev}-{tag}", "facility": "hokusai",
                    "partition": "gpu_i" if gpu else "mpc",
                    "node_type": "GPU (bwgpu4), 1 H100" if gpu else "MPC (bwmpc), 112 cores",
                    "code": "lammps", "version": "4 Jul 2026",
                    "build_id": f"lammps-4jul2026-metatomic-d3-mpi-{dev}-gcc",
                    "system": {"label": "UiO-66-conv", "atoms": 456,
                               "elements": {"Zr": 24, "O": 128, "C": 192, "H": 112},
                               "periodic": "xyz", "kpoints": "none"},
                    "method": {"model": MODEL, "precision": "f32",
                               "interface": "LAMMPS pair_style metatomic", "device": dev},
                    "run_type": "md_step", "nodes": 1, "ranks_per_node": R, "threads_per_rank": T,
                    **({"gpus": 1} if gpu else {}),
                    "job_id": None, "date": "2026-11-30", "valid": True,
                    "metric": {"name": "s_per_step", "value": value}}

        # nothing on a GPU yet: one GPU and its 28 cores, no estimate
        bare = server.launch_plan("hokusai", "lammps", "md_step", uio, device="gpu")
        assert bare["layout"] == {"nodes": 1, "ranks_per_node": 1, "threads_per_rank": 28,
                                  "gpus": 1, "device": "gpu"}, bare["layout"]
        assert bare["estimate"] is None and bare["basis"]["match"] == "none", bare["basis"]
        assert "device_choice" not in bare, bare

        # the benchmark's stage-2 timings (job.out Loop time / steps)
        server.records_append("hokusai", "benchmarks", [
            bench("cpu", 1, 28, 0.240574, "1x28"), bench("cpu", 1, 56, 0.209356, "1x56"),
            bench("gpu", 1, 28, 0.02825855, "nvt"), bench("gpu", 1, 28, 0.0290494, "npt")])

        g = server.launch_plan("hokusai", "lammps", "md_step", uio, device="gpu", steps=100000)
        assert g["basis"]["match"] == "exact" and g["basis"]["record_ids"] == ["probe-lammps-uio66conv-gpu-nvt"]
        assert g["build"]["build_id"] == "lammps-4jul2026-metatomic-d3-mpi-gpu-gcc", g["build"]
        res = g["job_spec"]["resources"]
        assert res == {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 28, "gpus": 1}, res
        assert g["job_spec"]["attributes"] == {"queue_name": "gpu_i"}, g["job_spec"]
        assert "--cpus-per-task=28" in g["job_spec"]["launcher"], g["job_spec"]
        assert g["estimate"]["total_wall_s"] == 2825.9 and g["estimate"]["suggested_duration"], g["estimate"]
        # a GPU plan is compared with the fastest CPU layout: the benchmark's 7.4x and ~85 %
        dc = g["device_choice"]
        assert dc["cpu"]["layout"] == "1x56" and dc["gpu"]["layout"] == "1x28 + 1 GPU", dc
        assert dc["speedup_gpu"] == 7.41 and dc["break_even_wait_fraction"] == 0.865, dc
        assert dc["gpu_saves_wall_s"] == round(20935.6 - 2825.9, 1), dc
        assert 'device=\"cpu\"' in dc["how"], dc

        # a short CPU leg (4000 steps, 16 min) shares the node at the cheapest layout and warns
        c = server.launch_plan("hokusai", "lammps", "md_step", uio, steps=4000)
        assert c["layout"] == {"nodes": 1, "ranks_per_node": 1, "threads_per_rank": 28}, c["layout"]
        assert "gpus" not in c["job_spec"]["resources"], c["job_spec"]
        assert "exclusive_node_use" not in c["job_spec"]["resources"], c["job_spec"]
        assert c["device_choice"]["cpu"]["layout"] == "1x28" and c["device_choice"]["speedup_gpu"] == 8.51
        quiet = [w for w in c["warnings"] if "assumes the rest of the node is quiet" in w]
        assert quiet and "1x56, 0.209 s/step" in quiet[0], c["warnings"]
        # a long one (100000 steps) asks for the node alone at the fastest layout (kairo live-mlmd-1)
        c = server.launch_plan("hokusai", "lammps", "md_step", uio, steps=100000)
        assert c["layout"] == {"nodes": 1, "ranks_per_node": 1, "threads_per_rank": 56}, c["layout"]
        assert c["job_spec"]["resources"]["exclusive_node_use"] is True, c["job_spec"]
        assert c["device_choice"]["cpu"]["layout"] == "1x56" and c["device_choice"]["speedup_gpu"] == 7.41
        t = server.launch_plan("hokusai", "lammps", "md_step", uio, optimize="time")
        assert t["layout"]["threads_per_rank"] == 56 and t["device_choice"]["speedup_gpu"] == 7.41
        assert "device_choice" in t and t["device_choice"].get("gpu_saves_wall_s") is None, t["device_choice"]

        for kw, why in (({"device": "gpu", "gpus": 2}, "one GPU per run"),
                        ({"device": "gpu", "nodes": 2}, "one GPU on one node"),
                        ({"gpus": 1}, 'or pass device="gpu"')):
            try:
                server.launch_plan("hokusai", "lammps", "md_step", uio, **kw)
            except ValueError as exc:
                assert why in str(exc), (why, str(exc))
            else:
                raise AssertionError(f"accepted {kw}")
        try:
            server.launch_plan("hokusai", "cp2k", "aimd_step", uio, device="gpu")
        except ValueError as exc:
            assert "CPU pack" in str(exc), str(exc)
        else:
            raise AssertionError("cp2k planned a GPU run")

        # the guard signs the GPU spec, gpus included, and accepts it unchanged
        with patch.dict(os.environ, {"HPC_SUBMIT_GUARD": "1"}):
            g = server.launch_plan("hokusai", "lammps", "md_step", uio, device="gpu", steps=1000)
            spec = {**g["job_spec"], "name": "t", "executable": "lmp_mpi -in in.lmp",
                    "directory": "~/agent/work/t",
                    "attributes": {**g["job_spec"]["attributes"], "duration": "00:10:00"}}
            submit_guard.check_signature("hokusai", JobSpec.model_validate(spec))
            spec["resources"] = {**spec["resources"], "gpus": 2}
            try:
                submit_guard.check_signature("hokusai", JobSpec.model_validate(spec))
            except ValueError as exc:
                assert "not the plan's" in str(exc), str(exc)
            else:
                raise AssertionError("the guard took a changed GPU count")
        assert pathlib.Path(tmp, ".hpc-agent", "submit_guard.key").exists()
