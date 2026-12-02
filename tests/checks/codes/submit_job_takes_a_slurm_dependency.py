import copy
import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = 'submit_job takes custom_attributes.dependency on Slurm, past the guard (kairo F2-1)'


def submit_job_takes_a_slurm_dependency():
    """kairo F2: the HOKUSAI shadow's restart legs could not be chained (no job dependency), so leg 2 had to be
    held by hand until leg 1 ended. A signed spec may now add custom_attributes.dependency
    (afterany:<job id>...), rendered as #SBATCH --dependency; any other form, or a facility that is not Slurm,
    is refused (it would start the job at once)."""
    from hpc_codes import server
    from hpc_mcp import hpc_server
    from facilities.registry import get_backend

    backend = get_backend("hokusai")
    with tempfile.TemporaryDirectory() as tmp:
        home = pathlib.Path(tmp)
        cfg = home / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}, "defaults": {"account": "rb000000"},
                                   "submit_guard": {"budget_core_hours": 500}}))
        env = {k: v for k, v in os.environ.items()
               if k not in ("HOKUSAI_HOST", "HPC_SUBMIT_GUARD", "HPC_RECORDS_ROOT")}
        env.update(HOME=tmp, HOKUSAI_CONFIG=str(cfg), HPC_RECORDS_USER_DIR=str(home / "records"),
                   HPC_SUBMIT_GUARD="1")
        with patch.dict(os.environ, env, clear=True), \
                patch.object(backend, "submit", lambda spec: {"job_id": "1"}):
            server.records_append("hokusai", "software_registry", {
                "build_id": "cp2k-2026.2-psmp-cpu-gcc", "facility": "hokusai", "code": "cp2k",
                "version": "2026.2", "variant": {"exe": "psmp", "target": "cpu"}, "toolchain": "gcc",
                "install_path": "software/cp2k", "env_script": "~/software/cp2k/cp2k_env.sh",
                "test_status": {"level": "none", "result": "pass"}, "default": True, "date": "2026-11-04"})
            js = server.launch_plan("hokusai", "cp2k", "single_point", {"atoms": 456, "label": "UiO-66-conv"},
                                    nodes=1)["job_spec"]
            spec = {**copy.deepcopy(js), "name": "leg2", "executable": "bash run.sh", "directory": "~/agent/work/l2"}
            spec["attributes"] = {**spec["attributes"], "duration": "01:00:00"}

            def dry(dep, facility="hokusai"):
                s = copy.deepcopy(spec)
                s["attributes"].setdefault("custom_attributes", {})["dependency"] = dep
                return hpc_server.submit_job(facility, hpc_server.JobSpec.model_validate(s), dry_run=True)

            ok = dry("afterany:10254546")
            assert ok["verdict"] == "accept", ok["refusals"]
            assert "#SBATCH --dependency=afterany:10254546" in ok["script"], ok["script"]
            assert dry("afterok:1:2")["verdict"] == "accept"
            for bad in ("singleton", "afterany:1,afterok:2", "afterany:x", "afterany:1 --nodes=64"):
                out = dry(bad)
                assert out["verdict"] == "refuse" and "dependency must be" in out["refusals"][0], (bad, out)
            # a real submit with a bad form is refused before anything reaches the scheduler
            s = copy.deepcopy(spec)
            s["attributes"].setdefault("custom_attributes", {})["dependency"] = "afterany:1 --nodes=64"
            try:
                hpc_server.submit_job("hokusai", hpc_server.JobSpec.model_validate(s))
            except ValueError as e:
                assert "dependency must be" in str(e)
            else:
                raise AssertionError("submitted a malformed dependency")

    from hpc_agent_core import submit_guard
    from hpc_agent_core.models import JobSpec
    pbs = get_backend("miyabi")
    j = JobSpec.model_validate({"name": "x", "executable": "true",
                                "attributes": {"custom_attributes": {"dependency": "afterany:1"}}})
    try:
        submit_guard.check_dependency(j, pbs)
    except ValueError as e:
        assert "needs a Slurm facility" in str(e), e
    else:
        raise AssertionError("a PBS facility took a Slurm dependency")
