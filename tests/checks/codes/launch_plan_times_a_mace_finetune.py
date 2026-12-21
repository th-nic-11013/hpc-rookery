import json
import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT

LABEL = 'launch_plan run_type="train" times a MACE fine-tune from train records, scaled by atoms per epoch (L7-5)'

BUILD = {"facility": "hokusai", "toolchain": "gcc", "install_path": "software/mlip/2026.10",
         "env_script": "~/software/mlip/2026.10/mlip_env.sh", "test_status": {"level": "none", "result": "pass"},
         "default": True, "date": "2026-10-15", "build_id": "mace-0.3.14-venv-gpu-uv", "code": "mace",
         "version": "0.3.14", "variant": {"exe": "other", "target": "gpu"}}
PRIM = {"label": "UiO-66-mix", "atoms": 456, "elements": {"Zr": 24, "O": 128, "C": 192, "H": 112},
        "periodic": "xyz", "kpoints": "none"}
#: atoms per epoch, counted in the real train.extxyz files (densho uio66-active-learning, uio66-water):
#: round 2 = P1 + P3 + R2 frames 107,160; round 3 = round 4's set without W1 134,976; round 5 275,886.
#: Replay (pt_head): ~52 atoms a MatPES frame, 1,002 frames in rounds 2-3 (~52.2k), 1,113 in round 5 (~58k,
#: the round-5 plan's "with replay ~334k").
R2, R3, R5 = 107160 + 52200, 134976 + 52200, 275886 + 58000


def record(**kw):
    """Round-2 settings (f32, batch 2, multihead replay) on HOKUSAI. CPU: job 9965821 (Bx), 1 x 56 threads
    bound, mpc node alone, 217 s/epoch (notes/benchmarks/mace-cpu-benchmark.md). Round 3 then ran 264-278
    s/epoch on the same layout (round3-finetune/README.md)."""
    return {"id": "hokusai-mace-2026-11-25-uio66mix-train-r2-cpu-1n-1x56", "facility": "hokusai",
            "code": "mace", "version": "0.3.14", "build_id": "mace-0.3.14-venv-gpu-uv", "system": PRIM,
            "method": {"model": "uio66-r2-mh-f32", "precision": "f32", "interface": "mace run_train",
                       "device": "cpu"},
            "run_type": "train", "nodes": 1, "ranks_per_node": 1, "threads_per_rank": 56, "partition": "mpc",
            "node_type": "MPC (bwmpc), 112 cores", "metric": {"name": "s_per_epoch", "value": 217.0},
            "extra": {"epochs": 3, "train_frames": 255, "train_atoms": R2},
            "date": "2026-11-25", "valid": True, "job_id": None, **kw}


def launch_plan_times_a_mace_finetune():
    """L7-5: launch_plan(code="mace", run_type="train") had no timing basis, so every fine-tune got a fixed
    walltime (the L7 Spark loop trains 4 seeds x 30 epochs under a 10 h cap). It now times the run from
    the train records mlip_record_from_run writes, on the plan's own device, partition (GPU model), GPUs
    and threads: s_per_epoch x (train_atoms asked / recorded) x epochs; a record without train_atoms or
    of runs sharing a node is not used; over <CODE>_MAX_WALL_S, epochs_per_job says what fits."""
    from hpc_codes import packs, server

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
            r3 = {"atoms": 456, "label": "UiO-66-mix", "train_atoms": R3}

            # nothing recorded: the signed CPU plan, no estimate, the warning names the 2-epoch way
            bare = server.launch_plan("hokusai", "mace", "train", r3, device="cpu", steps=100)
            assert bare["estimate"] is None and "plan_signature" in bare["job_spec"], bare
            assert "no train timing is recorded cpu in mpc at 56 threads" in bare["warnings"][0], bare["warnings"]
            assert "train_atoms=" in bare["warnings"][0], bare["warnings"]

            # records that cannot scale (no train_atoms) or ran two to a node: not used, and said so
            server.records_append("hokusai", "benchmarks", record(
                id="hokusai-mace-noatoms", extra={"epochs": 3, "train_frames": 255}))
            server.records_append("hokusai", "benchmarks", record(
                id="hokusai-mace-pair", metric={"name": "s_per_epoch", "value": 299.0},
                extra={"epochs": 100, "train_atoms": 200000, "concurrent_runs": 2}))
            p = server.launch_plan("hokusai", "mace", "train", r3, device="cpu", steps=100)
            assert p["estimate"] is None and "2 train record(s) here lack" in p["warnings"][0], p["warnings"]

            # the real round-2 timing predicts round 3 within 10 % of what it ran (264-278 s/epoch)
            server.records_append("hokusai", "benchmarks", record())
            p = server.launch_plan("hokusai", "mace", "train", r3, device="cpu", steps=100)
            est, basis = p["estimate"], p["basis"]
            assert basis["match"] == "exact" and basis["record_ids"] == [record()["id"]], basis
            assert basis["run_type"] == "train" and basis["train_atoms"] == R2, basis
            assert "MACE_CPU" in basis["why"] and "billed 112 cores" in basis["why"], basis["why"]
            assert abs(est["value"] - 271) / 271 < 0.10 and est["value"] < 264, est     # 254.9: ~6 % low
            assert abs(est["total_wall_s"] - 100 * est["value"]) < 1, est
            assert est["suggested_duration"] == "11:00:00" and not est["rough"], est
            assert p["job_spec"] == bare["job_spec"], "the estimate changed the signed spec"
            # "finetune" is the same run type
            assert server.launch_plan("hokusai", "mace", "finetune", r3, device="cpu",
                                      steps=100)["estimate"] == est

            # round 5 (1.8x the atoms): rough, linear; no epochs: no total and a warning
            r5 = {"atoms": 456, "label": "UiO-66-mix", "train_atoms": R5}
            p5 = server.launch_plan("hokusai", "mace", "train", r5, device="cpu", steps=100)
            assert p5["basis"]["match"] == "similar" and p5["estimate"]["rough"], p5["basis"]
            assert abs(p5["estimate"]["value"] - 217.0 * R5 / R2) < 0.01, p5["estimate"]
            assert p5["warnings"][0].startswith("train: the timing is rough"), p5["warnings"]
            no_ep = server.launch_plan("hokusai", "mace", "train", r5, device="cpu")
            assert no_ep["estimate"]["total_wall_s"] is None and "pass steps" in no_ep["warnings"][0], no_ep
            no_ta = server.launch_plan("hokusai", "mace", "train", {"atoms": 456}, device="cpu", steps=100)
            assert no_ta["estimate"] is None and "system.train_atoms" in no_ta["warnings"][0], no_ta
            for bad in (0, 1.5, True):
                try:
                    server.launch_plan("hokusai", "mace", "train", {"atoms": 456, "train_atoms": bad}, device="cpu")
                    raise AssertionError(f"train_atoms {bad!r} accepted")
                except ValueError as e:
                    assert "train_atoms" in str(e), e

            # per device: the CPU record does not time a GPU plan; an H100 record (gpu, 1 GPU, 28 threads:
            # round-2 settings 47.1 s/epoch) does, and not a 2-GPU or gpu_i plan
            server.records_append("hokusai", "benchmarks", record(
                id="hokusai-mace-2026-11-25-uio66mix-train-r2-gpu-1n-1x28g1", partition="gpu",
                threads_per_rank=28, gpus=1, node_type="GPU (bwgpu), 4x H100 80GB, 112 cores",
                metric={"name": "s_per_epoch", "value": 47.1},
                method={**record()["method"], "device": "gpu"}))
            g = server.launch_plan("hokusai", "mace", "train", r5, gpus=1, steps=100)
            assert g["basis"]["record_ids"] == ["hokusai-mace-2026-11-25-uio66mix-train-r2-gpu-1n-1x28g1"], g
            assert "H100" in g["basis"]["why"] and abs(g["estimate"]["value"] - 47.1 * R5 / R2) < 0.01, g
            assert g["estimate"]["total_core_hours"] == round(g["estimate"]["total_wall_s"] * 28 / 3600, 2)
            assert server.launch_plan("hokusai", "mace", "train", r5, gpus=2, steps=100)["estimate"] is None
            assert server.launch_plan("hokusai", "mace", "train", r5, gpus=1, partition="gpu_i",
                                      steps=100)["estimate"] is None

            # a job limit (the Spark's 10 h): round 5 on CPU needs 12.6 h, so about 51 epochs fit
            real = packs.pack_values
            with patch.object(packs, "pack_values",
                              lambda f, c: {**real(f, c), "MACE_MAX_WALL_S": 36000} if c == "mace" else real(f, c)):
                cap = server.launch_plan("hokusai", "mace", "train", r5, device="cpu", steps=100)
            ce = cap["estimate"]
            assert ce["suggested_duration"] == "10:00:00" and ce["epochs_per_job"] == 51, ce
            assert "pass the 10 h job limit" in cap["warnings"][0] and "51 epochs" in cap["warnings"][0], cap
            # TG-AL31: with no MACE_MAX_WALL_S the partition's own limit caps it (mpc 24 h); round 6 planned
            # 200 epochs in one 24 h mpc job and all four timed out
            long = server.launch_plan("hokusai", "mace", "train", r5, device="cpu", steps=300)
            le = long["estimate"]
            assert le["suggested_duration"] == "24:00:00" and le["epochs_per_job"] < 300, le
            assert "pass the 24 h job limit (partition mpc)" in long["warnings"][0], long["warnings"]

            # eval is unchanged by the train path
            assert server.launch_plan("hokusai", "mace", "eval", {"atoms": 456}, device="cpu",
                                      steps=30)["estimate"] is None

            # mlip_record_from_run keeps train_atoms (the real round-1 s2 parse); without it, a warning
            parse = json.loads((ROOT / "tests" / "fixtures" / "mlip_parsed" / "mace-train-r1-s2.json").read_text())
            meth = {"model": "uio66-r1-mh-f32-s2", "precision": "f32", "interface": "mace run_train"}
            r = server.mlip_record_from_run("hokusai", parse, "gpu", PRIM, meth, gpus=1, threads=28,
                                            node_type="GPU test", date="2026-11-18", dry_run=True,
                                            train_atoms=47424 + 52200)
            assert r["record"]["extra"]["train_atoms"] == 99624 and not r["warnings"], r
            r = server.mlip_record_from_run("hokusai", parse, "gpu", PRIM, meth, gpus=1, threads=28,
                                            node_type="GPU test", date="2026-11-18", dry_run=True)
            assert "train_atoms" not in r["record"]["extra"] and "no train_atoms" in r["warnings"][0], r
            try:
                server.mlip_record_from_run("hokusai", parse, "gpu", PRIM, meth, gpus=1, threads=28,
                                            node_type="GPU test", dry_run=True, train_atoms=0)
                raise AssertionError("train_atoms 0 accepted")
            except ValueError as e:
                assert "atoms per epoch" in str(e), e
