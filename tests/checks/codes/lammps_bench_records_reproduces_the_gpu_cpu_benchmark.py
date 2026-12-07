import csv
import os
import pathlib
import subprocess
import tarfile
import tempfile
from unittest.mock import patch
from checks._common import ROOT, no_user_config

LABEL = 'the MLMD benchmark job and lammps_bench_records reproduce the GPU/CPU benchmark'

FIX = ROOT / "tests" / "fixtures" / "lammps" / "gpu_mlmd_bench" / "logs.tgz"
SCRIPT = ROOT / "codes" / "lammps" / "mlmd" / "scripts" / "bench_mlmd.sh"
MODEL = "uio66-r3-mh-f32 (Default head), metatomic export mace-uio66-r3-m0-f32.pt"
ELEM = {"Zr": 24, "O": 128, "C": 192, "H": 112}

# the hand-made records (notebook 2026-11-30-83f9): Loop time / steps of the timed run
CPU = {("open-nvt", "1x28"): 0.240574, ("open-nvt", "1x56"): 0.209356, ("open-nvt", "2x1x56"): 0.224259,
       ("collapsed-npt", "1x28"): 0.388994, ("collapsed-npt", "1x56"): 0.319534,
       ("collapsed-npt", "2x1x56"): 0.343962, ("222-nvt", "1x28"): 1.555884,
       ("222-nvt", "1x56"): 1.182308, ("222-nvt", "2x1x56"): 1.232686}
GPU = {"open-nvt": 0.02825855, "open-npt": 0.0290494, "collapsed-npt": 0.04256885, "222-nvt": 0.1433625}

STUBS = {
    # srun: drop the options, run the binary
    "srun": '#!/bin/bash\nwhile [ "${1#-}" != "$1" ]; do shift; done\nexec "$@"\n',
    "timeout": '#!/bin/bash\nshift\nexec "$@"\n',
    # lmp: the fixture's log for this run folder (runs/<layout>/<case>[/<copy>])
    "lmp": ('#!/bin/bash\nrel=${PWD#*/runs/}\n[ -n "${GPU_FIXTURE:-}" ] && rel=${rel#*/}\n'
            'cp "$FIXTURE/$rel/log.lammps" log.lammps\n'),
}


def _bench(tmp: pathlib.Path, fixture: pathlib.Path, cases, layouts, gpu: bool) -> pathlib.Path:
    """Run bench_mlmd.sh on the fixture logs, as the job would on the cluster."""
    stubs = tmp / "bin"
    stubs.mkdir(exist_ok=True)
    for name, text in STUBS.items():
        (stubs / name).write_text(text)
        (stubs / name).chmod(0o755)
    d = tmp / ("gpu" if gpu else "cpu")
    for c in cases:
        (d / "cases" / c).mkdir(parents=True)
        (d / "cases" / c / "in.lmp").write_text("# stub\n")
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "LMP": str(stubs / "lmp"), "LAYOUTS": " ".join(layouts),
           "BENCH_LIMIT_S": "3600", "RUN_TIMEOUT": "900", "FIXTURE": str(fixture),
           "BENCH_SCHED": "slurm", "BENCH_RUN": "srun --mpi=pmix --ntasks={R} --cpus-per-task={T}",
           **({"GPU_FIXTURE": "1"} if gpu else {})}
    p = subprocess.run(["bash", str(SCRIPT)], cwd=d, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    return d / "bench.tsv"


def lammps_bench_records_reproduces_the_gpu_cpu_benchmark():
    """MLMD benchmark gap 1 (2026-11-29/30): the layout scan and the GPU matrix
    ran from hand-written shell (run_layouts.sh, matrix.sh) and the 13 lammps
    records were assembled by hand. launch_plan(run_type="benchmark",
    code="lammps") plans the job (CPU: an exclusive mpc node, 2 x 56 cores;
    device="gpu": one GPU on gpu_i), bench_mlmd.sh times every case at every
    layout (copies side by side), and lammps_bench_records turns its bench.tsv
    into records. Replayed on the benchmark's real logs (stub srun and lmp), the
    records carry the hand-made values, and launch_plan then gives the same
    GPU-vs-CPU answer (7.41x, 86.5 %)."""
    from hpc_codes import server
    from hpc_codes.records import RecordsError

    env = {k: v for k, v in os.environ.items()
           if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT", "HPC_SUBMIT_GUARD")}
    with tempfile.TemporaryDirectory() as t, \
            patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": str(pathlib.Path(t) / "records")}):
        tmp = pathlib.Path(t)
        with tarfile.open(FIX) as tf:
            tf.extractall(tmp / "fix", filter="data")
        base = {"facility": "hokusai", "code": "lammps", "version": "4 Jul 2026", "toolchain": "gcc",
                "env_script": "~/software/mlip/2026.10/mlip_env.sh",
                "install_path": "~/software/mlip/2026.10/lammps-cpu-d3",
                "test_status": {"level": "none", "result": "pass"}}
        server.records_append("hokusai", "software_registry", [
            {**base, "build_id": "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc",
             "variant": {"exe": "other", "target": "cpu"}, "default": True, "date": "2026-11-07"},
            {**base, "build_id": "lammps-4jul2026-metatomic-d3-mpi-gpu-gcc",
             "variant": {"exe": "other", "target": "gpu"}, "default": False, "date": "2026-11-29"}])

        # --- the job: planned, signed like any plan -------------------------------------------
        cpu_job = server.launch_plan("hokusai", "lammps", "benchmark", {"atoms": 456})
        spec = cpu_job["job_spec"]
        assert spec["resources"] == {"node_count": 1, "processes_per_node": 2, "cpu_cores_per_process": 56,
                                     "exclusive_node_use": True}, spec
        assert spec["attributes"] == {"duration": "01:00:00", "queue_name": "mpc"}, spec
        assert spec["environment"]["LAYOUTS"] == "1x56 1x28 2x1x56" and "--exact" in spec["environment"]["SRUN_OPTS"]
        assert spec["environment"]["LMP"].endswith("lammps-cpu-d3/bin/lmp_mpi"), spec["environment"]
        assert "launcher" not in spec and cpu_job["benchmark"]["script"] == "bench_mlmd.sh", cpu_job
        gpu_job = server.launch_plan("hokusai", "lammps", "benchmark", {"atoms": 456}, device="gpu")
        gs = gpu_job["job_spec"]
        assert gs["resources"] == {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 28,
                                   "gpus": 1}, gs
        assert gs["attributes"]["queue_name"] == "gpu_i" and gs["environment"]["LAYOUTS"] == "1x28", gs
        assert "--exact" not in gs["environment"]["SRUN_OPTS"], gs
        for kw, why in (({"steps": 100}, "not a benchmark setting"), ({"nodes": 2}, "one node"),
                        ({"layout": "1x28"}, "LAYOUTS environment")):
            try:
                server.launch_plan("hokusai", "lammps", "benchmark", {"atoms": 456}, **kw)
            except ValueError as exc:
                assert why in str(exc), (why, str(exc))
            else:
                raise AssertionError(f"planned a benchmark with {kw}")

        # --- the runs: the script on the real logs ---------------------------------------------
        cpu_tsv = _bench(tmp, tmp / "fix" / "cpu-layouts" / "runs", ["open-nvt", "collapsed-npt", "222-nvt"],
                         ["1x56", "1x28", "2x1x56"], gpu=False)
        rows = list(csv.DictReader(cpu_tsv.open(), delimiter="\t"))
        assert len(rows) == 12 and {r["status"] for r in rows} == {"ok"}, rows
        gpu_tsv = _bench(tmp, tmp / "fix" / "stage2" / "matrix", list(GPU), ["1x28"], gpu=True)

        # --- the records -----------------------------------------------------------------------
        def system(label, atoms):
            n = atoms // 456
            return {"label": label, "atoms": atoms, "elements": {k: v * n for k, v in ELEM.items()},
                    "periodic": "xyz", "kpoints": "none"}
        cases = {"open-nvt": system("UiO-66-conv", 456), "open-npt": system("UiO-66-conv", 456),
                 "collapsed-npt": system("UiO-66-conv-collapsed", 456),
                 "222-nvt": system("UiO-66-222", 3648)}
        method = {"model": MODEL, "precision": "f32", "interface": "LAMMPS pair_style metatomic"}
        common = dict(method=method, date="2026-11-30", tag="r3mhf32-f32", timestep_fs=0.5)
        cpu = server.lammps_bench_records("hokusai", {k: cases[k] for k in ("open-nvt", "collapsed-npt", "222-nvt")},
                                          table_path=str(cpu_tsv), node_type="MPC (bwmpc), 112 cores",
                                          job_ids=["10141001"], **common)
        assert len(cpu["valid"]) == 9 and not cpu["invalid"] and not cpu["check_errors"], cpu
        by = {(r["notes"].split("case ")[1].split(",")[0], r["notes"].split("layout ")[1].split(")")[0]): r
              for r in cpu["records"]}
        for key, want in CPU.items():
            got = by[key]["metric"]["value"]
            assert abs(got - want) <= 1e-6, (key, got, want)
        two = by[("open-nvt", "2x1x56")]
        assert two["extra"]["concurrent_runs"] == 2 and (two["ranks_per_node"], two["threads_per_rank"]) == (1, 56)
        assert two["id"] == "hokusai-lammps-2026-11-30-uio66conv-mdstep-r3mhf32-f32-cpu-1n-2x1x56", two["id"]
        assert by[("open-nvt", "1x28")]["extra"]["ns_per_day"] == round(86400 / 0.240574 * 0.5e-6, 4)
        gpu = server.lammps_bench_records("hokusai", cases, table_path=str(gpu_tsv), device="gpu",
                                          node_type="GPU (bwgpu4), 1 H100", dry_run=True, **common)
        assert gpu["appended"] == [] and len(gpu["valid"]) == 4, gpu
        for r in gpu["records"]:
            case = r["notes"].split("case ")[1].split(",")[0]
            assert abs(r["metric"]["value"] - GPU[case]) <= 1e-7, (case, r["metric"], GPU[case])
            assert r["gpus"] == 1 and r["partition"] == "gpu_i" and r["method"]["device"] == "gpu", r
            assert r["build_id"] == "lammps-4jul2026-metatomic-d3-mpi-gpu-gcc", r
        ids = sorted(r["id"] for r in gpu["records"])
        assert "hokusai-lammps-2026-11-30-uio66conv-mdstep-r3mhf32-f32-gpu-1x28-open-npt" in ids, ids
        assert "hokusai-lammps-2026-11-30-uio66222-mdstep-r3mhf32-f32-gpu-1x28" in ids, ids
        server.lammps_bench_records("hokusai", cases, table_path=str(gpu_tsv), device="gpu",
                                    node_type="GPU (bwgpu4), 1 H100", **common)

        # launch_plan reads them back: the benchmark's GPU-vs-CPU answer
        g = server.launch_plan("hokusai", "lammps", "md_step", {"atoms": 456, "label": "UiO-66-conv"},
                               device="gpu", steps=10000)
        assert g["device_choice"]["speedup_gpu"] == 7.41, g["device_choice"]
        assert g["device_choice"]["break_even_wait_fraction"] == 0.865, g["device_choice"]

        # refusals: a run that failed is recorded invalid; a stored id stops the call
        bad = tmp / "bad.tsv"
        text = cpu_tsv.read_text().replace("\t1x28\t-\t1\t1\t28\tok\t", "\t1x28\t-\t1\t1\t28\terror\t", 1)
        bad.write_text(text)
        try:
            server.lammps_bench_records("hokusai", {k: cases[k] for k in ("open-nvt", "collapsed-npt", "222-nvt")},
                                        table_path=str(bad), node_type="MPC (bwmpc), 112 cores", **common)
        except RecordsError as exc:
            assert "already exists" in str(exc), str(exc)
        else:
            raise AssertionError("appended over stored ids")
        r = server.lammps_bench_records("hokusai", {k: cases[k] for k in ("open-nvt", "collapsed-npt", "222-nvt")},
                                        table_path=str(bad), node_type="MPC (bwmpc), 112 cores",
                                        dry_run=True, **{**common, "tag": "rerun"})
        assert len(r["invalid"]) == 1 and "error" in next(iter(r["invalid"].values())), r["invalid"]
        try:
            server.lammps_bench_records("hokusai", {"open-nvt": cases["open-nvt"]}, table_path=str(cpu_tsv),
                                        dry_run=True, **common)
        except ValueError as exc:
            assert "does not describe" in str(exc), str(exc)
        else:
            raise AssertionError("recorded cases without their systems")
