import re
from unittest.mock import patch

LABEL = 'Slurm status of hundreds of ids answers every id sacct knows (TG-AL28a)'


def slurm_statuses_of_many_ids_are_all_answered():
    """get_job_statuses over 324 W2 label jobs (2026-12-07) said COMPLETED for
    264 and "unknown" for the last 60: sacct's answer, a row per job step,
    passed run_command's output limit and was cut, and scontrol had forgotten
    the finished jobs. The fake cluster below cuts output exactly as
    middleware.run_command does. Every id sacct knows must come back with its
    state, with no scontrol call; an id it does not know still says plainly
    that it was not found; jobs with many steps split the chunk again."""
    from hpc_agent_core import middleware
    from hpc_agent_core.compute import slurm
    from hpc_agent_core.models import JobState

    limit = middleware.OUTPUT_LIMIT_BYTES
    tail = ("|mpc|COMPLETED|00:06:31|2026-12-06T10:00:00|2026-12-06T10:06:31|0:0|bwmpc101|"
            "/lustre/home/u/agent/work/uio66-water/w2-explore/labels/batch-007/frame-0123")
    unknown = {"10999999"}
    calls = []

    def fake(_facility, cmd):
        calls.append(cmd)
        if cmd.startswith("scontrol"):
            raise RuntimeError("slurm_load_jobs error: Invalid job id specified")
        ids = re.search(r"--jobs=(\S+)", cmd).group(1).split(",")
        rows = []
        for jid in ids:
            if jid in unknown:
                continue
            steps = 400 if jid.endswith("7") else 2   # a few fleet-like jobs
            rows.append(f"{jid}|w2-label{tail}|4G||sbatch --parsable --chdir=/lustre/home/u/agent/"
                        f"work/w2/{jid} /lustre/home/u/agent/jobs/w2-label-{jid}.sh")
            rows += [f"{jid}.{s}|cp2k{tail}||812345K|srun cp2k.psmp -i label.inp" for s in range(steps)]
        out = "\n".join(rows) + "\n"
        if len(out) > limit:
            out = out[:limit] + f"\n[output truncated at {limit} bytes]"
        return out

    ids = [str(10556000 + i) for i in range(324)] + ["10999999"]
    backend = slurm.SlurmBackend("test-slurm", has_accounting=True)
    with patch("hpc_agent_core.compute.slurm.run_command", side_effect=fake):
        jobs = backend.get_statuses(ids)
    assert [j.id for j in jobs] == ids, "order or ids changed"
    states = {j.id: j.status.state for j in jobs}
    wrong = [i for i in ids[:-1] if states[i] != JobState.COMPLETED]
    assert not wrong, f"{len(wrong)} known ids not COMPLETED, e.g. {wrong[:3]}"
    assert all(j.status.meta_data.get("req_mem") == "4G" for j in jobs[:-1])
    scontrol = [c for c in calls if c.startswith("scontrol")]
    assert scontrol == ["scontrol show job 10999999"], scontrol
    lost = jobs[-1].status
    assert lost.state == JobState.UNKNOWN and "not found" in lost.message, lost
    sizes = [len(re.search(r"--jobs=(\S+)", c).group(1).split(",")) for c in calls if "--jobs=" in c]
    assert max(sizes) <= slurm._SACCT_CHUNK and min(sizes) < slurm._SACCT_CHUNK // 2, sizes
