import gzip
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
from checks._common import ROOT, linux_shims, local_run_command

LABEL = 'cp2k_bench_input times a label batch as single_point; launch_plan then matches it (kairo SP-1b)'

STUB = """#!/bin/bash
# stub launcher: copies a finished r2SCAN single point
cp "{ref}" cp2k.out
"""


def cp2k_bench_input_times_a_label_batch():
    """kairo SP-1b: an L1 label run (r2SCAN single point, 1000/60 Ry) could
    never get a matching record, since cp2k_bench_input wrote only an NVE
    AIMD input. Given a cp2k_make_label_batch folder (a real one-frame
    batch of round 1), it writes that frame's own label.inp with subsys.inc
    inlined and returns the records' system and method blocks; the
    rendered bench_job.sh times it in each layout once (first layout the
    smoke stage, the rest the scan); cp2k_bench_records records both stages
    as single_point; launch_plan(..., "single_point", {r2SCAN, 1000 Ry})
    then has an exact match. An edited input, a restart guess and the
    label-only arguments on an xyz are refused."""
    from hpc_codes import launch, server
    from hpc_codes.cp2k import tools
    real_pack_values = tools.pack_values
    batch_fx = ROOT / "tests" / "fixtures" / "cp2k_label_batch"
    ref_gz = ROOT / "tests" / "fixtures" / "cp2k_outputs" / "r2scan-sp.out.gz"
    values = {**tools.pack_values("hokusai"), "CP2K_PYTHON": sys.executable}
    layouts = ["16x7", "8x14", "28x4", "56x2"]
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(tools, "run_command", local_run_command), \
            patch.object(tools, "pack_values", lambda f, code="cp2k": (
                values if f == "hokusai" else real_pack_values(f, code))), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOKUSAI_HOST": "localhost",
                                    "HPC_SUBMIT_GUARD": ""}):
        tmp = pathlib.Path(tmp)
        batch = tmp / "r1-r2scan"
        shutil.copytree(batch_fx, batch)
        ref = tmp / "label.out"
        ref.write_bytes(gzip.decompress(ref_gz.read_bytes()))
        server.records_append("hokusai", "software_registry", {
            "build_id": "cp2k-2026.2-fake", "facility": "hokusai", "code": "cp2k", "version": "2026.2",
            "variant": {"exe": "psmp", "target": "cpu"}, "toolchain": "fake", "install_path": str(tmp),
            "env_script": "~/software/cp2k/cp2k_env.sh",
            "test_status": {"level": "none", "result": "pass"}, "default": True, "date": "2026-11-04"})

        out = tmp / "bench"
        r = server.cp2k_bench_input("hokusai", str(batch), "UiO66-label", str(out), scripts=True,
                                    layouts=layouts, run_timeout_s=600)
        inp = out / "inputs" / "UiO66-label.inp"
        assert r["inputs"] == [str(inp)] and r["frame"] == "f0000", r
        text = inp.read_text()
        assert "@INCLUDE" not in text and "&COORD" in text and "MGGA_X_R2SCAN" in text, text[:400]
        assert "RUN_TYPE    ENERGY_FORCE" in text, text[:600]
        assert r["method"] == {"functional": "r2SCAN", "basis": "DZVP-MOLOPT-SCAN-GTH",
                               "cutoff_ry": 1000.0, "rel_cutoff_ry": 60.0, "hybrid": False,
                               "scf": "OT DIIS + FULL_ALL, ENERGY_GAP 0.05, atomic guess, EPS_SCF 1e-06"}, r["method"]
        assert r["system"] == {"label": "UiO66-label", "atoms": 456, "periodic": "xyz", "kpoints": "gamma",
                               "elements": {"C": 192, "H": 112, "O": 128, "Zr": 24},
                               "electrons": 1936}, r["system"]
        env = r["submit_fields"]["environment"]
        assert env["SMOKE_INPUT"] == env["SCAN_INPUT"] == "UiO66-label.inp", env
        assert env["SMOKE_LAYOUTS"] == "16x7" and env["SCAN_LAYOUTS"] == "8x14 28x4 56x2", env
        assert env["SMOKE_TIMEOUT"] == env["SCAN_TIMEOUT"] == "600" and env["VALIDATE_INPUT"] == "none", env
        # 4 x (600 + 90) + 120 s, rounded up to the minute
        assert env["BENCH_LIMIT_S"] == "2880" and r["submit_fields"]["duration"] == "00:48:00", r["submit_fields"]

        # the job as it runs: the plan's environment, then the label fields on top
        plan = launch.plan("hokusai", "cp2k", "benchmark", {"atoms": 456, "label": "UiO66-label"})
        fake = tmp / "build"
        fake.mkdir()
        (fake / "srun").write_text(STUB.format(ref=ref))
        (fake / "cp2k.psmp").write_text("#!/bin/bash\nexit 1\n")
        for f in fake.iterdir():
            f.chmod(0o755)
        (fake / "env.sh").write_text(f"export PATH={fake}:$PATH\n")
        shims = linux_shims(tmp / "shims")
        full = {"PATH": f"{shims}:{os.environ['PATH']}", "HOME": str(tmp), "SLURM_JOB_ID": "4343",
                **plan["job_spec"]["environment"], **env, "CP2K_ENV": str(fake / "env.sh")}
        run = subprocess.run(["bash", "bench_job.sh"], cwd=out, env=full, capture_output=True, text=True,
                             timeout=300)
        log = run.stdout + run.stderr
        assert run.returncode == 0 and "all stages passed" in log, log[-3000:]
        stages = [out / "runs" / "4343" / s for s in ("stage1", "stage2")]
        done = sorted(p.name for s in stages for p in s.iterdir() if p.is_dir())
        assert done == sorted(f"UiO66-label_{l}_r1" for l in layouts), done

        rec = server.cp2k_bench_records("hokusai", r["system"], r["method"], r["record_with"]["run_type"],
                                        stage_dirs=[str(s) for s in stages],
                                        input_name=r["record_with"]["input_name"], date="2026-12-08")
        base = "hokusai-cp2k-2026-12-08-uio66label-singlepoint-1n-"
        assert sorted(rec["valid"]) == sorted(base + l for l in layouts), rec
        assert not rec["check_errors"], rec["check_errors"]
        assert all(x["metric"]["name"] == "wall_s" for x in rec["records"]), rec["records"][0]["metric"]

        p = launch.plan("hokusai", "cp2k", "single_point", {"label": "UiO66-label", "atoms": 456},
                        {"functional": "r2SCAN", "cutoff_ry": 1000})
        assert p["basis"]["match"] == "exact", p["basis"]
        assert p["basis"]["record_ids"][0].startswith(base), p["basis"]
        # the AIMD method still does not match it: the record is the label method's
        p = launch.plan("hokusai", "cp2k", "single_point", {"label": "UiO66-label", "atoms": 456},
                        {"functional": "revPBE"})
        assert p["basis"]["match"] != "exact", p["basis"]

        # an input edited after the batch was written is refused
        edited = tmp / "edited"
        shutil.copytree(batch_fx, edited)
        f = edited / "f0000" / "label.inp"
        f.write_text(f.read_text().replace("CUTOFF        1000", "CUTOFF        400"))
        for bad, kw, why in [(edited, {}, "input_sha256"),
                             (ROOT / "tests" / "fixtures" / "structures" / "clean.xyz",
                              {"layouts": ["8x14"]}, "label batch")]:
            try:
                server.cp2k_bench_input("hokusai", str(bad), "x", str(tmp / "x"), **kw)
            except ValueError as e:
                assert why in str(e), e
            else:
                raise AssertionError(f"{bad} with {kw} was not refused")
        # a restart guess reads a .wfn the benchmark folder does not hold
        restart = tmp / "restart"
        shutil.copytree(batch_fx, restart)
        f = restart / "f0000" / "label.inp"
        f.write_text(f.read_text().replace("SCF_GUESS ATOMIC", "SCF_GUESS RESTART"))
        m = json.loads((restart / "batch.json").read_text())
        m["input_sha256"] = hashlib.sha256(f.read_text().encode()).hexdigest()
        (restart / "batch.json").write_text(json.dumps(m))
        try:
            server.cp2k_bench_input("hokusai", str(restart), "x", str(tmp / "y"))
        except ValueError as e:
            assert "SCF_GUESS ATOMIC" in str(e), e
        else:
            raise AssertionError("a restart-guess label input was written as a benchmark")
