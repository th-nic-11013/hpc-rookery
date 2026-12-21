LABEL = 'submit_job warns (never refuses, unless the facts say so) about an over-socket or unbound OpenMP layout on HOKUSAI mpc'


def omp_layout_is_warned_at_submit():
    """TG-AL31, Tier D fault case from run 2026-11-16-4dae: on 12-18 round 6's
    four MACE training jobs on HOKUSAI mpc (10929205-08) were hand-built as
    1 process x 112 OpenMP threads, exported in the executable, with no srun
    and no binding. They trained at 3,468-4,318 s/epoch against round 5's
    ~570 (56 threads bound to one socket) and all four timed out at 24 h.
    Leg 2 (10937943-46) used launch_plan's layout: srun --cpu-bind=cores, 56
    threads, OMP_PROC_BIND=close, OMP_PLACES=cores. The leg-1 spec must get
    both warnings in the dry-run verdict and still be accepted; the leg-2 spec
    none; another facility (no omp_layout facts) none; and a facility whose
    facts say refuse must refuse."""
    from unittest.mock import patch
    from hpc_agent_core import config, submit_guard
    from hpc_agent_core.compute import layout_check
    from hpc_agent_core.models import JobSpec
    import hpc_mcp.hpc_server as server

    def spec(**kw):
        base = {"name": "r6-m0", "directory": "~/agent/work/mace-finetune",
                "resources": {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 112},
                "attributes": {"queue_name": "mpc", "duration": "24:00:00", "account": "acct0001",
                               "custom_attributes": {"exclusive": ""}}}
        base.update(kw)
        return JobSpec.model_validate(base)

    leg1 = spec(executable="source ~/software/mlip/2026.10/mlip_env.sh; export OMP_NUM_THREADS=112; "
                           "bash r6-jobs/run_one.sh uio66-r6-mh-f32")
    leg2 = spec(executable="bash r6-jobs/run_one.sh uio66-r6-mh-f32",
                pre_launch="source ~/software/mlip/2026.10/mlip_env.sh",
                launcher="srun --ntasks=1 --cpus-per-task=56 --cpu-bind=cores",
                environment={"OMP_NUM_THREADS": "56", "MKL_NUM_THREADS": "56",
                             "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})
    rules = layout_check.rules("hokusai")
    assert rules and "mpc" in rules["partitions"] and rules["max_threads"] == 56, rules
    assert rules.get("refuse") is False, "HOKUSAI's layout rule is a warning, not a refusal"

    backend = server.get_backend("hokusai")
    with patch.object(submit_guard, "enabled", lambda: False):
        bad = submit_guard.dry_run("hokusai", leg1, backend)
        good = submit_guard.dry_run("hokusai", leg2, backend)
    assert bad["verdict"] == "accept", bad["refusals"]
    assert len(bad["warnings"]) == 2, bad["warnings"]
    assert "OMP_NUM_THREADS=112" in bad["warnings"][0] and "56" in bad["warnings"][0], bad["warnings"]
    assert "no core binding" in bad["warnings"][1], bad["warnings"]
    assert good["verdict"] == "accept" and good["warnings"] == [], good["warnings"]

    # each rule alone: 56 unbound threads warns only about binding; 14 unbound is fine
    only_unbound = layout_check.warnings("hokusai", spec(executable="bash x.sh", environment={"OMP_NUM_THREADS": "56"}))
    assert len(only_unbound) == 1 and "no core binding" in only_unbound[0], only_unbound
    assert layout_check.warnings("hokusai", spec(executable="OMP_NUM_THREADS=14 bash x.sh")) == []
    assert layout_check.warnings("hokusai", spec(executable="bash x.sh", environment={
        "OMP_NUM_THREADS": "56", "OMP_PROC_BIND": "false"})), "OMP_PROC_BIND=false is not binding"
    # other partitions and facilities without the rule are not checked
    gpu = leg1.model_copy(deep=True)
    gpu.attributes.queue_name = "gpu"
    assert layout_check.warnings("hokusai", gpu) == []
    assert layout_check.warnings("rikyu", leg1) == []

    # submit_job returns the warnings with the scheduler's answer
    tool = getattr(server.submit_job, "__wrapped__", server.submit_job)
    with patch.object(submit_guard, "enabled", lambda: False), \
            patch.object(type(backend), "submit", lambda self, s: {"job_id": "1", "script_path": "x"}):
        out = tool("hokusai", leg1.model_copy(deep=True))
        assert out["job_id"] == "1" and len(out["warnings"]) == 2, out
        assert "warnings" not in tool("hokusai", leg2.model_copy(deep=True))

    # a facility whose facts say refuse refuses
    facts = dict(config.load_facts("hokusai"))
    facts["job_checks"] = {"omp_layout": dict(rules, refuse=True)}
    with patch.object(config, "load_facts", lambda f: facts):
        try:
            layout_check.check("hokusai", leg1)
        except ValueError as e:
            assert "112" in str(e)
        else:
            raise AssertionError("refuse=True did not refuse")
