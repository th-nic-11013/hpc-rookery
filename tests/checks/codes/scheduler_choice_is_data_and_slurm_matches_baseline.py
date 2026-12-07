import pathlib
import re
from checks._common import ROOT

LABEL = 'scheduler choice is data (facility facts), and a Slurm fixture renders the baseline bench/layout lines'

# the operative job-id/launcher lines of baseline hpc-rookery@2652ecb's
# bench/layout scripts (git show 2652ecb:...). A Slurm facility must keep them.
BASELINE = {
    "run_layouts.sh": (
        'STAGEDIR=${BENCH}/runs/${SLURM_JOB_ID:?run inside the Slurm job}/${STAGE:?set STAGE first}',
    ),
    "bench_job.sh": (
        'RUN_ID=${SLURM_JOB_ID:-${BENCH_RUN_ID:-local-$(date +%s)}}',
    ),
    "stage3_validate.sh": (
        '#!/bin/bash',
    ),
}


def scheduler_choice_is_data_and_slurm_matches_baseline():
    """T8c of the machine-prep review (fixing T5/7486e0b as the review found
    it broken: `command -v srun` / `$SLURM_JOB_ID` guesses in scripts, so a
    PBS/GridEngine/PJM job fell into the local arm and stage3_validate.sh
    still baked a Slurm id into a path). The scheduler choice is now data:
    hpc_codes/schedulers.py maps the facility facts' and machine_probe's
    scheduler names to a row (job id variable, run folder expression, how one
    run starts), the bench scripts carry tokens it fills, and the
    Slurm/PBS/GridEngine/PJM backends are untouched. A Slurm render keeps
    baseline 2652ecb's operative lines exactly."""
    from hpc_codes import schedulers
    from hpc_codes.cp2k import tools

    # --- the table is data: five schedulers plus the local arm -------------
    for d in ("slurm", "pbs", "gridengine", "pjm", "bridge", "none/local"):
        row = schedulers.names(d)
        assert row["job_id_var"] and (row["run_dir"] or d == "none/local"), (d, row)

    # dialect_of reads the facts as data, never a facility name in code
    assert schedulers.dialect_of(facts={"scheduler": "slurm"}) == "slurm"
    assert schedulers.dialect_of(facts={"scheduler": {"type": "PBS Professional (Altair), 2022.1",
                                                      "submit": "qsub"}}) == "pbs"
    assert schedulers.dialect_of(facts={"scheduler": {"type": "Altair Grid Engine"}}) == "gridengine"
    assert schedulers.dialect_of(facts={"scheduler": {"type": "Fujitsu PJM (Job Operation Software)"}}) == "pjm"
    assert schedulers.dialect_of(facts={"scheduler": {"type": "TGCC Bridge over Slurm"}}) == "bridge"
    assert schedulers.dialect_of(facts={"scheduler": {"type": "Slurm"}}) == "slurm"
    assert schedulers.dialect_of(facts=None) == "none/local"
    # machine_probe's own on_node wins (the node meets the launcher)
    verlet = {"scheduler": {"on_node": "none/local"}}
    assert schedulers.dialect_of(machine=verlet) == "none/local"
    hokusai_scan = {"scheduler": {"slurm": True, "on_node": "slurm"}}
    assert schedulers.dialect_of(machine=hokusai_scan) == "slurm"

    # every real facility's facts name a known dialect (data all the way)
    from hpc_agent_core import config
    from hpc_codes import mcp_tools  # noqa: F401 -- registers the tools/facilities
    import hpc_mcp  # noqa: F401
    for fac in config.list_facilities():
        d = schedulers.dialect_of(facts=config.load_facts(fac.slug))
        assert d in schedulers.SCHEDULERS, (fac.slug, d)

    # --- a Slurm render keeps baseline 2652ecb's operative lines ----------
    hokusai = pathlib.Path(ROOT) / "facilities" / "hokusai" / "codes" / "cp2k" / "values.json"
    import json
    vals = json.loads(hokusai.read_text())
    out = tools.bench_scripts(vals, dialect="slurm")
    body = out["run_layouts.sh"]
    assert 'STAGEDIR=${BENCH}/runs/${SLURM_JOB_ID:?run inside the Slurm job}/${STAGE:?set STAGE first}' in body, body
    assert "[[" not in body and "{{" not in body, body          # no token left
    assert "command -v srun" not in body and "BENCH_RUN_ID:-local-" not in body, body

    bj = out["bench_job.sh"]
    assert 'RUN_ID=${SLURM_JOB_ID:-${BENCH_RUN_ID:-local-$(date +%s)}}' in bj, bj
    assert "${BENCH}/runs/${RUN_ID}/stage*" in bj, bj
    assert "command -v srun" not in bj, bj

    s3 = out["stage3_validate.sh"]
    # the dead Slurm-baked path is gone: the same run dir expression the
    # stages use, filled from the same scheduler row
    assert 'S2=${BENCH}/runs/${SLURM_JOB_ID' in s3 or "S2=${BENCH}/runs/${RUN_ID" in s3, s3
    assert "runs/${SLURM_JOB_ID}/" not in s3.replace("runs/${SLURM_JOB_ID:?", ""), s3

    dr = out["dryrun.sh"]
    assert "SLURM_JOB_ID=${ID}" in dr, dr   # the dryrun's stub job id is still Slurm-shaped

    # --- the local arm: no scheduler launcher, BENCH_RUN_ID names the runs
    local = tools.bench_scripts(vals, dialect="none/local")
    body = local["run_layouts.sh"]
    assert "BENCH_RUN_ID" in body and "STAGEDIR=${BENCH}/runs/${BENCH_RUN_ID" in body, body
    assert "SLURM_JOB_ID" not in body, body
    bj = local["bench_job.sh"]
    assert "SLURM_JOB_ID" not in bj and "local-$(date +%s)" in bj, bj
    s3 = local["stage3_validate.sh"]
    assert "SLURM_JOB_ID" not in s3 and "BENCH_RUN_ID" in s3, s3

    # --- the other dialects: their own job id variable, never Slurm's -----
    for d, var in (("pbs", "PBS_JOBID"), ("gridengine", "JOB_ID"),
                   ("pjm", "PJM_JOBID"), ("bridge", "BRIDGE_JOBID")):
        script = tools.bench_scripts(vals, dialect=d)["run_layouts.sh"]
        assert f"${{{var}" in script, (d, var, script)
        if d != "none/local":
            assert "SLURM_JOB_ID:?run inside the Slurm job" not in script, (d, script)

    # --- LAMMPS's bench_mlmd.sh: the run line is data too -----------------
    lm = (ROOT / "codes" / "lammps" / "mlmd" / "scripts" / "bench_mlmd.sh").read_text()
    assert "BENCH_RUN" in lm and "command -v srun" not in lm, "bench_mlmd still guesses srun"
    assert 'BENCH_SCHED' in lm or 'BENCH_RUN:-' in lm, lm
    # and launch_plan puts the chosen row in the job's environment
    from hpc_codes import launch
    spec_line = pathlib.Path(ROOT / "hpc_codes" / "launch.py").read_text()
    assert '"BENCH_SCHED"' in spec_line and "schedulers.run_ask" in spec_line, "launch.py does not carry the row"
