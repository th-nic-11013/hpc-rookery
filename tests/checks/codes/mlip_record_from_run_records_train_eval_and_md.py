import os
import tempfile
from unittest.mock import patch
from checks._common import ROOT

LABEL = 'mlip_record_from_run records a MACE training, a scoring job and an MLMD run (VL-1)'


def mlip_record_from_run_records_train_eval_and_md():
    """VL-1 (kairo verlet nano round 1): no tool recorded MACE or LAMMPS job
    timings. Real parses (tests/fixtures/mlip_parsed/README.md) become one
    benchmarks record each: train s_per_epoch, eval wall_s per frame, MLMD
    s_per_step with ns_per_day; a job is recorded once; refusals append nothing."""
    import json
    from hpc_codes import records, server
    fx = ROOT / "tests" / "fixtures" / "mlip_parsed"
    train = json.loads((fx / "mace-train-r1-s2.json").read_text())
    md = json.loads((fx / "lammps-md-r2-e1-600.json").read_text())
    pred = str(fx / "r1m0-valid.predictions.json")
    prim = {"label": "UiO-66-prim", "elements": {"Zr": 6, "O": 32, "C": 48, "H": 28}, "periodic": "xyz"}
    conv = {"label": "UiO-66-conv", "elements": {"Zr": 24, "O": 128, "C": 192, "H": 112}, "periodic": "xyz"}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp}):
        env = {k: v for k, v in os.environ.items() if k != "HPC_RECORDS_ROOT"}
        with patch.dict(os.environ, env, clear=True):
            for code, version in (("mace", "0.3.14"), ("lammps", "4Jul2026")):
                server.records_append("hokusai", "software_registry", {
                    "build_id": f"{code}-fake", "facility": "hokusai", "code": code,
                    "version": version, "variant": {"exe": "other", "target": "gpu"},
                    "toolchain": "fake", "install_path": tmp, "env_script": tmp + "/env.sh",
                    "test_status": {"level": "none", "result": "pass"}, "default": True,
                    "date": "2026-11-04"})
            count = lambda: len(records.query("hokusai", "benchmarks", {}))

            r = server.mlip_record_from_run(
                "hokusai", train, "gpu", {**prim, "atoms": 114},
                {"model": "uio66-r1-mh-f32-s2", "precision": "f32", "interface": "mace run_train"},
                gpus=1, threads=28, node_type="GPU test", job_id="9800001", date="2026-11-18")
            rec = r["record"]
            assert r["appended"] and r["valid"] and r["kind"] == "train", r
            assert r["id"] == "hokusai-mace-2026-11-18-uio66prim-train-uio66r1mhf32s2-gpu-1n-1x28g1", r["id"]
            assert rec["run_type"] == "train" and rec["metric"] == {"name": "s_per_epoch", "value": 147.6}
            assert rec["extra"] == {"epochs": 100, "train_frames": 104}, rec["extra"]
            assert rec["partition"] == "gpu" and rec["gpus"] == 1 and rec["method"]["device"] == "gpu"
            assert rec["job_id"] is None and r["provenance"]["job_ids"] == ["9800001"]
            # recorded once: the same job again is refused
            try:
                server.mlip_record_from_run("hokusai", train, "gpu", {**prim, "atoms": 114},
                                            {"model": "x"}, gpus=1, threads=28, node_type="GPU test",
                                            job_id="9800001", date="2026-11-18")
                raise AssertionError("a job recorded twice")
            except records.RecordsError as e:
                assert "already recorded" in str(e), e

            r = server.mlip_record_from_run(
                "hokusai", pred, "gpu", prim,
                {"model": "uio66-r1-mh-f32 (Default head)", "precision": "f64",
                 "interface": "ASE MACECalculator"}, gpus=1, threads=28, node_type="GPU test",
                date="2026-11-18", dry_run=True)
            rec = r["record"]
            assert r["kind"] == "eval" and not r["appended"] and r["valid"], r
            assert rec["run_type"] == "single_point" and rec["system"]["atoms"] == 456
            assert rec["metric"] == {"name": "wall_s", "value": round(20.27 / 12, 4)}, rec["metric"]
            # the predictions say cuda: a CPU record of them is refused
            try:
                server.mlip_record_from_run("hokusai", pred, "cpu", prim, {"model": "x"}, threads=56,
                                            node_type="CPU test", dry_run=True)
                raise AssertionError("device mismatch accepted")
            except ValueError as e:
                assert "device cuda" in str(e), e

            r = server.mlip_record_from_run(
                "hokusai", md, "cpu", conv,
                {"model": "uio66-r2 (Default head)", "precision": "f32",
                 "interface": "LAMMPS pair_style metatomic"}, node_type="MPC test", date="2026-11-20")
            rec = r["record"]
            assert r["kind"] == "md" and r["appended"] and r["valid"], r
            assert r["id"] == "hokusai-lammps-2026-11-20-uio66conv-mdstep-uio66r2-cpu-1n-1x56", r["id"]
            assert rec["partition"] == "mpc" and rec["system"]["atoms"] == 456 and "gpus" not in rec
            assert abs(rec["metric"]["value"] - 0.3315) < 1e-4 and rec["extra"]["ns_per_day"] == 0.13

            # refusals: not a parse result; gpu without gpus; a different atom count
            n = count()
            for args, msg in (((("hokusai", {"x": 1}, "gpu")), "not a result"),
                              ((("hokusai", train, "gpu", prim, {"model": "x"})), "pass gpus"),
                              ((("hokusai", md, "cpu", {**conv, "atoms": 100}, {"model": "x"})), "atoms")):
                try:
                    server.mlip_record_from_run(*args, node_type="t")
                    raise AssertionError(f"accepted: {msg}")
                except ValueError as e:
                    assert msg in str(e), (msg, e)
            assert count() == n
            assert not records.check("hokusai")["errors"], records.check("hokusai")["errors"]
