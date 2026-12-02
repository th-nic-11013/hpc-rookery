import copy
import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = "submit guard: the worst case counts the facility's overtime grace (kairo F13-7)"


def submit_guard_worst_case_counts_the_overtime_grace():
    """live-tmmc-2 asked 03:00:00 on HOKUSAI mpc and ran 03:30:02 (Slurm
    TIMEOUT, OverTimeLimit=30): the approved worst case said 3.0 core-h, the
    job was billed 3.5. The worst case is (walltime + the facts'
    over_time_limit_s) x nodes x cores; a partition's own value wins over
    partition_defaults; facts with none mean 0; a bad value raises instead of
    shrinking the worst case. The refusal names the grace."""
    from hpc_agent_core import submit_guard
    from hpc_mcp import hpc_server
    from facilities.registry import get_backend

    facts = submit_guard.config.load_facts("hokusai")
    assert facts["partition_defaults"]["over_time_limit_s"] == 1800, facts["partition_defaults"]
    assert "OverTimeLimit=30" in facts["partition_defaults"]["note"]

    backend = get_backend("hokusai")
    spec = {"name": "tmmc", "executable": "raspa3", "directory": "~/agent/work/t",
            "resources": {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 1},
            "attributes": {"duration": "03:00:00", "queue_name": "mpc"}}
    js = hpc_server.JobSpec.model_validate(copy.deepcopy(spec))
    wc = submit_guard.worst_case("hokusai", js)
    assert wc == {"walltime_s": 10800, "over_time_s": 1800, "nodes": 1, "cores_per_node": 1,
                  "core_hours": 3.5}, wc

    def with_facts(f):
        return patch.object(submit_guard.config, "load_facts", lambda fac: f)

    part = copy.deepcopy(facts)
    for p in part["partitions"]:
        if p["name"] == "mpc":
            p["over_time_limit_s"] = 600
    with with_facts(part):
        assert submit_guard.over_time_s("hokusai", "mpc") == 600
        assert submit_guard.over_time_s("hokusai", "lmc") == 1800
    none = copy.deepcopy(facts)
    del none["partition_defaults"]["over_time_limit_s"]
    with with_facts(none):
        assert submit_guard.worst_case("hokusai", js)["core_hours"] == 3.0
    for bad in (-1, "30", True):
        b = copy.deepcopy(facts)
        b["partition_defaults"]["over_time_limit_s"] = bad
        with with_facts(b):
            try:
                submit_guard.over_time_s("hokusai", "mpc")
            except ValueError as e:
                assert "over_time_limit_s" in str(e), e
            else:
                raise AssertionError(f"over_time_limit_s {bad!r} was taken")

    # the budget refusal names the grace: 3.0 fits a 3.2 core-h budget, 3.5 does not
    with tempfile.TemporaryDirectory() as tmp:
        cfg = pathlib.Path(tmp) / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"},
                                   "defaults": {"account": "rb000000"},
                                   "submit_guard": {"budget_core_hours": 3.2}}))
        env = {k: v for k, v in os.environ.items() if k not in ("HOKUSAI_HOST", "HPC_SUBMIT_GUARD")}
        env.update(HOME=tmp, HOKUSAI_CONFIG=str(cfg))
        with patch.dict(os.environ, env, clear=True):
            js = hpc_server.JobSpec.model_validate(copy.deepcopy(spec))
            backend.apply_defaults(js)
            try:
                submit_guard.check_budget("hokusai", js)
            except ValueError as e:
                msg = str(e)
            else:
                raise AssertionError("a 3.5 core-h worst case passed a 3.2 core-h budget")
            assert "worst case 3.5 core-h" in msg and "+ 30 min overtime grace" in msg, msg
