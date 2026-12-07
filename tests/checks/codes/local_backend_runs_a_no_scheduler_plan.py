import pathlib
import time
from checks._common import ROOT

LABEL = 'local backend (no scheduler) runs a benchmark plan and the bench scripts do not hard-wire srun/SLURM_JOB_ID'


def local_backend_runs_a_no_scheduler_plan():
    """T5 of the machine-prep inventory: machines with no scheduler (verlet
    2xP100 with vq, leapfrog with lfq, a DGX Spark or a workstation) need a
    run backend. LocalBackend takes a JobSpec, renders a script with no
    squeue/#SBATCH header, runs it on this machine (background bash, a
    vq/lfq-like queue via queue_hook) and reports status like a scheduler.
    Rendered for no scheduler, the bench scripts name no Slurm id or header:
    the run id is BENCH_RUN_ID or local-<epoch>."""
    from hpc_agent_core.compute.local import LocalBackend
    from hpc_agent_core.models import JobAttributes, JobSpec, ResourceSpec

    from hpc_codes.cp2k import tools
    rendered = tools.bench_scripts({**tools.pack_values("hokusai"), "CP2K_BENCH_LAUNCH": "mpirun -np {R}"},
                                   dialect="none/local")
    for name in ("run_layouts.sh", "bench_job.sh", "stage3_validate.sh"):
        text = rendered[name]
        assert "SLURM_JOB_ID" not in text and "#SBATCH" not in text and "BENCH_RUN_ID" in text, (name, text)

    # the backend itself: no scheduler, one local run
    spec = JobSpec(name="conformance-local",
                   executable="echo ok-from-local-backend",
                   resources=ResourceSpec(node_count=1, processes_per_node=1),
                   attributes=JobAttributes(duration=60))
    b = LocalBackend("test-facility")
    script = b.render_script(spec)
    assert script.startswith("#!/bin/bash"), script
    for bad in ("#SBATCH", "#PBS", "srun ", "SLURM_JOB_ID"):
        assert bad not in script, (bad, script)
    assert b.check_scheduler() is True
    jobs = b.get_node_availability()
    assert jobs and jobs[0]["node"] == "localhost" and jobs[0]["cores"] >= 1

    out = b.submit(spec)
    assert out["job_id"].startswith("local-"), out
    assert pathlib.Path(out["script_path"]).exists()
    for _ in range(200):
        st = b.get_statuses([out["job_id"]])[0]
        if st.status.state.name in ("COMPLETED", "FAILED", "CANCELED"):
            break
        time.sleep(0.1)
    finished = b.get_statuses([out["job_id"]])[0]
    assert finished.status.state.name == "COMPLETED", finished
    log = pathlib.Path(out["script_path"]).with_suffix(".out")
    assert log.exists() and "ok-from-local-backend" in log.read_text(), log

    recent = b.get_recent_statuses()
    assert any(j.id == out["job_id"] for j in recent), [j.id for j in recent]
    # cancel on an unknown id is clear, not a crash
    c = b.cancel("no-such-job")
    assert isinstance(c, str) and "not known" in c, c

    # a facility's own local queue (vq/lfq) plugs in without this file knowing its name
    seen = {}
    def fake_vq(script_path):
        seen["script_path"] = str(script_path)
        return "vq-42"
    b2 = LocalBackend("verlet", queue_hook=fake_vq)
    res = b2.submit(spec)
    assert res["job_id"] == "vq-42" and seen["script_path"] == res["script_path"], res
    assert b2.get_statuses(["vq-42"])[0].status.state.name == "ACTIVE"

    # fixture: the no-scheduler machine facts (verbatim from the recorded probe)
    from hpc_codes import machine_probe
    verlet = machine_probe.parse((ROOT / "tests" / "fixtures" / "machine_probe" / "verlet-2xP100.scan")
                                 .read_text().splitlines())
    assert verlet["scheduler"]["on_node"] == "none/local", verlet["scheduler"]

    # Importing the module is the hook a facility uses: register_backend(slug, LocalBackend(slug))
    from hpc_agent_core.compute.local import LocalBackend as LB
    from facilities.registry import register_backend, get_backend
    register_backend("local-conformance-only-unused", LB("local-conformance-only-unused"))
    assert isinstance(get_backend("local-conformance-only-unused"), LB)
