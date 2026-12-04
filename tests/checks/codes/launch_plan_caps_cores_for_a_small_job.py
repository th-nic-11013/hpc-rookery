import copy
import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = 'launch_plan max_cores: a signed one-node plan of at most N cores; the guard unchanged (kairo nano, M5)'


def launch_plan_caps_cores_for_a_small_job():
    """kairo's Tier C nano tasks run at most 8 cores on a shared node, but a HOKUSAI cp2k plan is the
    whole node (16x7, or the generic 28x4 with no record) and layout= took only recorded layouts, so a
    guarded harness had no signed small spec. max_cores=N now caps the planner (never the guard): the
    recorded layout cut to fit (threads kept, fewer ranks) with the time scaled by cores as an upper
    bound, or layout="RxT" within the cap, recorded or not. The plan is signed for the capped resources;
    submit_job takes it as planned and refuses any other resources, as before. A GPU plan over the cap,
    nodes > 1, a benchmark and a layout over the cap are refused."""
    from hpc_codes import server
    from hpc_mcp import hpc_server

    with tempfile.TemporaryDirectory() as tmp:
        home = pathlib.Path(tmp)
        cfg = home / "hokusai.json"
        cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"},
                                   "defaults": {"account": "rb000000"},
                                   "submit_guard": {"budget_core_hours": 150}}))
        env = {k: v for k, v in os.environ.items()
               if k not in ("HOKUSAI_HOST", "HPC_SUBMIT_GUARD", "HPC_RECORDS_ROOT")}
        env.update(HOME=tmp, HOKUSAI_CONFIG=str(cfg), HPC_RECORDS_USER_DIR=str(home / "records"),
                   HPC_SUBMIT_GUARD="1")
        with patch.dict(os.environ, env, clear=True):
            server.records_append("hokusai", "software_registry", {
                "build_id": "cp2k-2026.2-psmp-cpu-gcc", "facility": "hokusai", "code": "cp2k",
                "version": "2026.2", "variant": {"exe": "psmp", "target": "cpu"}, "toolchain": "gcc",
                "install_path": "software/cp2k", "env_script": "~/software/cp2k/cp2k_env.sh",
                "test_status": {"level": "none", "result": "pass"}, "default": True,
                "date": "2026-11-04"})
            uio = {"atoms": 456, "label": "UiO-66-conv"}
            full = server.launch_plan("hokusai", "cp2k", "single_point", uio)
            assert full["basis"]["match"] == "exact" and full["estimate"], full["basis"]
            fr = full["job_spec"]["resources"]
            measured = fr["processes_per_node"] * fr["cpu_cores_per_process"]
            assert measured > 8, fr

            # the recorded layout cut to fit: threads kept, fewer ranks, the time scaled by cores
            cap = server.launch_plan("hokusai", "cp2k", "single_point", uio, max_cores=8)
            r = cap["job_spec"]["resources"]
            assert r["node_count"] == 1 and r["processes_per_node"] * r["cpu_cores_per_process"] <= 8, r
            assert not r.get("exclusive_node_use"), r
            assert r["cpu_cores_per_process"] == min(full["layout"]["threads_per_rank"], 8), r
            assert cap["basis"]["capped"]["max_cores"] == 8 and cap["basis"]["capped"]["from_cores"] == measured
            used = r["processes_per_node"] * r["cpu_cores_per_process"]
            f = measured / used
            assert abs(cap["estimate"]["value"] - full["estimate"]["value"] * f) < 1e-9, cap["estimate"]
            assert cap["estimate"]["rough"] is True and cap["estimate"]["scaled_by_cores"] == round(f, 3)
            assert any(w.startswith("max_cores=8") for w in cap["warnings"]), cap["warnings"]
            assert cap["job_spec"].get("plan_signature", "").startswith("g95.v1."), "the capped plan is not signed"

            # layout= within the cap, recorded or not (a system with no record at all)
            h2o = server.launch_plan("hokusai", "cp2k", "single_point", {"atoms": 3, "label": "H2O-1"},
                                     layout="1x8", max_cores=8)
            assert h2o["job_spec"]["resources"] == {"node_count": 1, "processes_per_node": 1,
                                                    "cpu_cores_per_process": 8}, h2o["job_spec"]["resources"]
            assert h2o["estimate"] is None and "as asked" in h2o["basis"]["why"], h2o["basis"]
            # without the cap, layout= still takes only recorded layouts
            try:
                server.launch_plan("hokusai", "cp2k", "single_point", {"atoms": 3, "label": "H2O-1"},
                                   nodes=1, layout="1x8")
                raise AssertionError("an unrecorded layout without max_cores was accepted")
            except ValueError as e:
                assert "picks among the valid recorded layouts" in str(e), e

            # the guard is unchanged: the capped spec as planned is accepted, other resources are refused
            spec = {**copy.deepcopy(h2o["job_spec"]), "name": "nano", "executable": "bash nano_guard.sh cp2k.psmp",
                    "directory": "~/agent/work/nano/cp2k-h2o-sp/sp"}
            spec["attributes"] = {**spec.get("attributes", {}), "duration": "00:15:00"}
            v = hpc_server.submit_job("hokusai", hpc_server.JobSpec.model_validate(spec), dry_run=True)
            assert v["verdict"] == "accept" and v["refusals"] == [], v
            more = copy.deepcopy(spec)
            more["resources"]["cpu_cores_per_process"] = 16
            v = hpc_server.submit_job("hokusai", hpc_server.JobSpec.model_validate(more), dry_run=True)
            assert v["verdict"] == "refuse" and v["refusals"], v

            # refusals
            for kw, word in (({"layout": "4x4"}, "over max_cores"), ({"nodes": 2}, "one-node job"),
                             ({"max_cores": 0}, "positive integer")):
                try:
                    server.launch_plan("hokusai", "cp2k", "single_point", uio, **{"max_cores": 8, **kw})
                    raise AssertionError(f"{kw} was accepted")
                except ValueError as e:
                    assert word in str(e), (kw, e)
            try:
                server.launch_plan("hokusai", "cp2k", "benchmark", uio, max_cores=8)
                raise AssertionError("a capped benchmark was accepted")
            except ValueError as e:
                assert "benchmark" in str(e), e
