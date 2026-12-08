import os
import pathlib
import subprocess
import sys
import tempfile
from unittest.mock import patch
from checks._common import ROOT, linux_shims

LABEL = 'scheduler choice is data: the bench scripts run under every dialect, unknown ones are refused'

# operative lines of baseline hpc-rookery@2652ecb that a Slurm render keeps verbatim
BASELINE = {
    "run_layouts.sh": ('STAGEDIR=${BENCH}/runs/${SLURM_JOB_ID:?run inside the Slurm job}/${STAGE:?set STAGE first}',
                       'nodeopt="--nodes=${BENCH_NODES} --ntasks-per-node=$(( R / BENCH_NODES ))"'),
    "dryrun.sh": ('export BENCH=${SCR}/bench SLURM_JOB_ID=${ID} BENCH_START=$(date +%s) '
                  'BENCH_LIMIT_S=${BENCH_LIMIT_S:-3180}',),
    "bench_job.sh": ('#SBATCH --nodes=1', '#SBATCH --exclusive'),
}
#: dialect -> (job id variable, CP2K launcher line, its program)
DIALECTS = {"slurm": ("SLURM_JOB_ID", "srun --ntasks={R} --cpus-per-task={T}", "srun"),
            "pbs": ("PBS_JOBID", "mpiexec -n {R}", "mpiexec"),
            "gridengine": ("JOB_ID", "mpiexec -n {R}", "mpiexec"),
            "pjm": ("PJM_JOBID", "mpiexec -n {R}", "mpiexec"),
            "bridge": ("BRIDGE_JOBID", "ccc_mprun -n {R}", "ccc_mprun"),
            "none/local": ("BENCH_RUN_ID", "mpirun -np {R}", "mpirun")}
JOB_VARS = {v for v, _, _ in DIALECTS.values()}


def _unknown(**kwargs):
    from hpc_codes import schedulers
    try:
        got = schedulers.dialect_of(**kwargs)
    except schedulers.UnknownScheduler:
        return
    raise AssertionError(f"{kwargs} gave {got!r} instead of refusing")


def _exe(path: pathlib.Path, text: str):
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


def scheduler_choice_is_data_and_slurm_matches_baseline():
    """The scheduler is a facility fact (hpc_codes/schedulers.py). Facts that
    are missing, malformed or unknown (LSF) stop with an error and never mean
    "no scheduler". The rendered CP2K benchmark job and bench_mlmd.sh run,
    with stub launchers, under Slurm, PBS, Grid Engine, PJM, Bridge and no
    scheduler; srun's options reach only srun. A Slurm render keeps baseline
    2652ecb's lines, and no rendered plugin script has a token left."""
    from hpc_agent_core import config
    from hpc_codes import machine_probe, schedulers, server
    from hpc_codes.cp2k import tools

    # --- facts -> dialect, or a refusal ---------------------------------
    for text, want in (("slurm", "slurm"), ("PBS Professional (Altair), 2022.1", "pbs"),
                       ("Altair Grid Engine", "gridengine"), ("Fujitsu PJM (Job Operation Software)", "pjm"),
                       ("TGCC Bridge over Slurm", "bridge"), ("none", "none/local"), ("local", "none/local")):
        assert schedulers.dialect_of(facts={"scheduler": text}) == want, (text, want)
    for facts in (None, {}, {"scheduler": ""}, {"scheduler": {}}, {"scheduler": ["slurm"]},
                  {"scheduler": "IBM Spectrum LSF"}, {"scheduler": "a local batch system"},
                  {"scheduler": "HTCondor"}):
        _unknown(facts=facts)
    _unknown(machine={"scheduler": {"on_node": "lsf"}})
    for fac in config.list_facilities():
        assert schedulers.dialect_of(facts=config.load_facts(fac.slug)) in schedulers.SCHEDULERS, fac.slug
    scan = ["M_SCHED_qsub=/usr/bin/qsub", "M_SCHED_qconf=/usr/bin/qconf"]
    assert machine_probe.parse(scan)["scheduler"]["on_node"] == "gridengine"
    assert machine_probe.parse(scan[:1])["scheduler"]["on_node"] == "pbs"

    # --- CP2K: the rendered benchmark job runs under every dialect ------
    base = {**tools.pack_values("hokusai"), "CP2K_PYTHON": sys.executable}
    ref = ROOT / "tests" / "fixtures" / "cp2k_bench" / "stage1" / "H2O-32_8x14_r1" / "cp2k.out"
    sources = ROOT / "codes" / "cp2k" / "benchmark" / "scripts"
    slurm = tools.bench_scripts(base, dialect="slurm")
    for name, lines in BASELINE.items():
        for line in lines:
            assert line in slurm[name], (name, line)

    for dialect, (var, launch, program) in DIALECTS.items():
        rendered = tools.bench_scripts({**base, "CP2K_BENCH_LAUNCH": launch}, dialect=dialect)
        if dialect != "slurm":
            for name, text in rendered.items():
                text = "\n".join(line for line in text.splitlines() if not line.startswith("# "))
                assert "SLURM_JOB_ID" not in text and "#SBATCH" not in text and "--ntasks-per-node" not in text, \
                    (dialect, name)
        with tempfile.TemporaryDirectory() as t:
            tmp = pathlib.Path(t)
            bench, bin_ = tmp / "bench", tmp / "bin"
            (bench / "inputs").mkdir(parents=True)
            bin_.mkdir()
            for f in sources.iterdir():
                (bench / f.name).write_text(rendered.get(f.name, f.read_text()))
            for name in ("smoke.inp", "scan.inp"):
                (bench / "inputs" / name).write_text("&GLOBAL\n&END\n")
            _exe(bin_ / program, f'echo "$*" >> {tmp}/argv\ncp "{ref}" cp2k.out\n')
            _exe(bin_ / "cp2k.psmp", "exit 9\n")
            (tmp / "env.sh").write_text(f"export PATH={bin_}:$PATH\n")
            env = {k: v for k, v in os.environ.items() if k not in JOB_VARS}
            env["PATH"] = linux_shims(tmp / "shims") + os.pathsep + env["PATH"]   # timeout, lscpu on macOS
            env.update(CP2K_ENV=str(tmp / "env.sh"), SMOKE_INPUT="smoke.inp", SCAN_INPUT="scan.inp",
                       VALIDATE_INPUT="none", SMOKE_LAYOUTS="8x14", SCAN_LAYOUTS="8x14", **{var: "4242"})
            done = subprocess.run(["bash", "bench_job.sh"], cwd=bench, env=env, capture_output=True,
                                  text=True, timeout=120)
            assert done.returncode == 0, (dialect, done.stdout[-2000:], done.stderr[-2000:])
            assert (bench / "runs" / "4242" / "stage2" / "status.tsv").is_file(), (dialect, done.stdout)
            assert "cp2k.psmp -i" in (tmp / "argv").read_text(), dialect
            if dialect != "none/local":       # a scheduled job without its id stops
                env.pop(var)
                done = subprocess.run(["bash", "bench_job.sh"], cwd=bench, env=env, capture_output=True,
                                      text=True, timeout=120)
                assert done.returncode != 0 and "run inside the" in done.stderr, (dialect, done.stderr)

    with tempfile.TemporaryDirectory() as records, \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": records, "HOKUSAI_HOST": "localhost"}):
        server.records_append("hokusai", "software_registry", {
            "build_id": "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc", "facility": "hokusai", "code": "lammps",
            "version": "4Jul2026", "variant": {"exe": "other", "target": "cpu"}, "toolchain": "fake",
            "env_script": "~/software/mlip/2026.10/mlip_env.sh",
            "install_path": "~/software/mlip/2026.10/lammps-cpu-d3",
            "test_status": {"level": "none", "result": "pass"}, "default": True, "date": "2026-11-07"})

        # --- LAMMPS: launch_plan's environment, run through bench_mlmd.sh ----
        script = ROOT / "codes" / "lammps" / "mlmd" / "scripts" / "bench_mlmd.sh"
        real_facts = config.load_facts
        for dialect, (_, _, program) in DIALECTS.items():
            with patch.object(config, "load_facts",
                              lambda f, d=dialect: {**real_facts(f), "scheduler": d}):
                plan = server.launch_plan("hokusai", "lammps", "benchmark", {"atoms": 456})
            plan_env = plan["job_spec"]["environment"]
            assert plan_env["BENCH_SCHED"] == dialect and ("SRUN_OPTS" in plan_env) == (dialect == "slurm"), plan_env
            with tempfile.TemporaryDirectory() as t:
                tmp = pathlib.Path(t)
                (tmp / "cases" / "a").mkdir(parents=True)
                (tmp / "cases" / "a" / "in.lmp").write_text("run 1\n")
                if dialect != "none/local":
                    _exe(tmp / program, f'echo "$*" >> {tmp}/argv\n')
                _exe(tmp / "lmp", f'echo "$*" >> {tmp}/lmp.argv\n'
                                  'printf "Loop time of 1.0 on 1 procs for 1 steps with 3 atoms\\n'
                                  'Total wall time: 0:00:01\\n" > log.lammps\n')
                if dialect != "none/local":       # the stub launcher goes on to the binary
                    _exe(tmp / program, f'echo "$*" >> {tmp}/argv\nwhile [ "$1" != "{tmp}/lmp" ]; do shift; done\n"$@"\n')
                env = {**os.environ, **plan_env, "LMP": str(tmp / "lmp"), "LAYOUTS": "2x4",
                       "PATH": f"{tmp}:{linux_shims(tmp / 'shims')}:{os.environ['PATH']}"}
                done = subprocess.run(["bash", str(script)], cwd=tmp, env=env, capture_output=True, text=True,
                                      timeout=120)
                assert done.returncode == 0, (dialect, done.stdout, done.stderr)
                assert (tmp / "lmp.argv").is_file(), dialect
                argv = (tmp / "argv").read_text() if dialect != "none/local" else ""
                if dialect == "slurm":
                    assert argv.startswith("--mpi=pmix --cpu-bind=cores --exact --ntasks=2 --cpus-per-task=4 "), argv
                elif dialect != "none/local":
                    assert argv.startswith(f"-n 2 {tmp}/lmp "), (dialect, argv)
                # without launch_plan's environment nothing is guessed, even in a Slurm job
                bare = {k: v for k, v in env.items() if k not in ("BENCH_RUN", "BENCH_SCHED")}
                done = subprocess.run(["bash", str(script)], cwd=tmp, env={**bare, "SLURM_JOB_ID": "1"},
                                      capture_output=True, text=True, timeout=120)
                assert done.returncode == 2 and "no launcher" in done.stderr, (done.returncode, done.stderr)

        # unknown facts stop launch_plan: no silent local fallback
        with patch.object(config, "load_facts", lambda f: {**real_facts(f), "scheduler": "HTCondor"}):
            try:
                server.launch_plan("hokusai", "lammps", "benchmark", {"atoms": 456})
            except schedulers.UnknownScheduler:
                pass
            else:
                raise AssertionError("launch_plan planned a job for an unknown scheduler")

    # --- the rendered plugins carry no unfilled token --------------------
    left = [str(p) for p in (ROOT / "plugins").rglob("*.sh") if "[[SCHED_" in p.read_text()]
    assert not left, left
