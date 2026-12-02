import os
import tempfile
from unittest.mock import patch

LABEL = 'benchmarks record an MLIP call on a GPU (gpus, gpu_mem_mib, calls_timed)'


def benchmarks_record_mlip_gpu_fields():
    """MLMD benchmark gap 3 (G37, rest): the stage-1 GPU timing of one MACE
    energy+forces call kept its GPU count, GPU memory, graph-build time and
    calls timed in `notes`. They are fields now: top-level gpus, extra
    gpu_mem_mib, calls_timed, and first_step_s for the first (graph-building)
    call. gpus and gpu_mem_mib need method.device gpu; calls_timed needs an
    MLIP single_point."""
    from hpc_codes import records
    call = {"id": "hokusai-mace-2026-11-29-uio66conv-ef-r3mhf32-f32-gpu-1x28-probe",
            "facility": "hokusai", "partition": "gpu_i", "node_type": "GPU test",
            "code": "mace", "version": "0.3.14", "build_id": "mace-x",
            "build_external": True, "build_desc": "test",
            "system": {"label": "UiO-66-conv", "atoms": 456,
                       "elements": {"Zr": 24, "O": 128, "C": 192, "H": 112},
                       "periodic": "xyz", "kpoints": "none"},
            "method": {"model": "uio66-r3-mh-f32", "precision": "f32",
                       "interface": "ASE MACECalculator", "device": "gpu"},
            "run_type": "single_point", "nodes": 1, "ranks_per_node": 1, "threads_per_rank": 28,
            "gpus": 1,
            "metric": {"name": "wall_s", "value": 0.031},
            "extra": {"first_step_s": 4.2, "calls_timed": 20, "gpu_mem_mib": 3100},
            "date": "2026-11-29", "valid": True}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp}):
        assert not records.errors("hokusai", "benchmarks", call), \
            records.errors("hokusai", "benchmarks", call)
        cpu = {**call, "method": {**call["method"], "device": "cpu"}}
        errs = records.errors("hokusai", "benchmarks", cpu)
        assert any("gpus 1 needs method.device gpu" in e for e in errs), errs
        assert any("gpu_mem_mib on a run whose method.device is not gpu" in e for e in errs), errs
        cpu_ok = {**cpu, "extra": {"calls_timed": 20}}
        del cpu_ok["gpus"]
        assert not records.errors("hokusai", "benchmarks", cpu_ok), \
            records.errors("hokusai", "benchmarks", cpu_ok)
        zero = {**call, "gpus": 0}
        assert any("at least 1 GPU" in e for e in records.errors("hokusai", "benchmarks", zero))
        md = {**call, "run_type": "md_step", "metric": {"name": "s_per_step", "value": 0.028}}
        errs = records.errors("hokusai", "benchmarks", md)
        assert any("calls_timed is for an MLIP single_point" in e for e in errs), errs
        md_ok = {**md, "extra": {"gpu_mem_mib": 5200}}
        assert not records.errors("hokusai", "benchmarks", md_ok), \
            records.errors("hokusai", "benchmarks", md_ok)
        bad = {**call, "gpus": "one"}
        assert records.errors("hokusai", "benchmarks", bad), "gpus must be an int"
