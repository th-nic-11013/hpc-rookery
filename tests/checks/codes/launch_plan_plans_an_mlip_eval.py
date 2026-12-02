import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = 'launch_plan run_type="eval" times an MLIP scoring job from the single_point records, signed'

BUILD = {"facility": "hokusai", "toolchain": "gcc", "install_path": "software/mlip/2026.10",
         "env_script": "~/software/mlip/2026.10/mlip_env.sh", "test_status": {"level": "none", "result": "pass"},
         "default": True, "date": "2026-10-15", "build_id": "mace-0.3.14-venv-gpu-uv", "code": "mace",
         "version": "0.3.14", "variant": {"exe": "other", "target": "gpu"}}
UIO = {"label": "UiO-66-conv", "atoms": 456, "elements": {"Zr": 24, "O": 128, "C": 192, "H": 112},
       "periodic": "xyz", "kpoints": "none"}


def record(**kw):
    """kairo live-wf-eval-1's eval (job 10254546): 2 models x 15 frames on mpc, 56 threads, the node alone;
    92 s in all, 8.17 + 5.47 s of predictions (predict.py's wall_s)."""
    return {"id": "hokusai-mace-2026-12-02-uio66conv-eval-cpu-1x56", "facility": "hokusai", "code": "mace",
            "version": "0.3.14", "build_id": "mace-0.3.14-venv-gpu-uv", "system": UIO,
            "method": {"model": "uio66-r3-mh-f32 (Default head)", "precision": "f32",
                       "interface": "pack predict.py (ASE MACECalculator)", "device": "cpu"},
            "run_type": "single_point", "nodes": 1, "ranks_per_node": 1, "threads_per_rank": 56,
            "partition": "mpc", "node_type": "MPC (bwmpc), 112 cores", "metric": {"name": "wall_s", "value": 0.4547},
            "extra": {"first_step_s": 78.36, "calls_timed": 30, "core_hours": 2.86},
            "date": "2026-12-02", "valid": True, "job_id": None, **kw}


def launch_plan_plans_an_mlip_eval():
    """kairo F10-6: launch_plan had no run type for scoring a model on labelled frames, so S0 planned the
    eval as single_point with 30 steps and got no estimate (worst case 28 core-h for 2.86 used). eval keeps
    the plan's layout and signed spec (MACE_CPU on mpc here) and times it from the MLIP single_point
    records at that partition and thread count: start-up (first_step_s) + steps x wall_s per call."""
    from hpc_codes import server

    with tempfile.TemporaryDirectory() as tmp:
        home = pathlib.Path(tmp)
        cfg = home / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}, "defaults": {"account": "rb000000"},
                                   "submit_guard": {"budget_core_hours": {"*": 100}}}))
        env = {k: v for k, v in os.environ.items()
               if k not in ("HOKUSAI_HOST", "HPC_SUBMIT_GUARD", "HPC_RECORDS_ROOT")}
        env.update(HOME=tmp, HOKUSAI_CONFIG=str(cfg), HPC_RECORDS_USER_DIR=str(home / "records"),
                   HPC_SUBMIT_GUARD="1")
        with patch.dict(os.environ, env, clear=True):
            server.records_append("hokusai", "software_registry", BUILD)
            uio = {"atoms": 456, "label": "UiO-66-conv"}

            # nothing recorded at mpc/56 threads: the plan, signed, no estimate, a warning that says so
            bare = server.launch_plan("hokusai", "mace", "eval", uio, device="cpu", steps=30)
            train = server.launch_plan("hokusai", "mace", "train", uio, device="cpu")
            assert bare["job_spec"] == train["job_spec"] and "plan_signature" in bare["job_spec"], bare["job_spec"]
            assert bare["estimate"] is None, bare["estimate"]
            assert "no MLIP single_point timing is recorded cpu in mpc at 56 threads" in bare["warnings"][0], bare
            assert "billed as 112 cores" in bare["warnings"][0], bare["warnings"]
            assert not any("2-epoch" in w for w in bare["warnings"]), bare["warnings"]

            # a gpu_i record at 28 threads is another layout: still no estimate
            server.records_append("hokusai", "benchmarks", record(
                id="hokusai-mace-gpu-i-28", partition="gpu_i", threads_per_rank=28))
            assert server.launch_plan("hokusai", "mace", "eval", uio, device="cpu", steps=30)["estimate"] is None

            server.records_append("hokusai", "benchmarks", record())
            p = server.launch_plan("hokusai", "mace", "eval", uio, device="cpu", steps=30)
            est, basis = p["estimate"], p["basis"]
            assert basis["match"] == "exact" and basis["record_ids"] == [record()["id"]], basis
            assert "MACE_CPU" in basis["why"] and "billed 112 cores" in basis["why"], basis["why"]
            assert abs(est["total_wall_s"] - 92.0) < 0.1, est             # 78.36 + 30 x 0.4547
            assert abs(est["total_core_hours"] - 2.86) < 0.01, est        # the job's actual 2.86
            assert est["suggested_duration"] == "00:15:00" and est["rough"] is False, est
            assert p["job_spec"] == train["job_spec"], "eval changed the signed spec"

            # another system: the nearest atom count, wall_s scaled by atoms, rough
            big = server.launch_plan("hokusai", "mace", "eval", {"atoms": 912, "label": "UiO-66-x"},
                                     device="cpu", steps=10)
            assert big["basis"]["match"] == "similar" and big["estimate"]["rough"], big["basis"]
            assert abs(big["estimate"]["total_wall_s"] - (78.36 + 10 * 0.4547 * 2)) < 0.1, big["estimate"]
            nosteps = server.launch_plan("hokusai", "mace", "eval", uio, device="cpu")
            assert nosteps["estimate"]["total_wall_s"] is None and "pass steps" in nosteps["warnings"][0], nosteps

            try:
                server.launch_plan("hokusai", "cp2k", "eval", uio, nodes=1)
            except ValueError as e:
                assert 'run_type="eval"' in str(e) and "not one" in str(e), e
            else:
                raise AssertionError("launch_plan planned an eval on a CPU pack")
