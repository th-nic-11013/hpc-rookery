import json
import os
import pathlib
import tempfile
from unittest.mock import patch

LABEL = 'submit_packs (TG-AL27a): a packed batch is one call, under submit_job\'s checks and a summed budget'


def submit_packs_submits_a_batch_once_within_the_budget():
    """Production submitted 324 one-frame jobs with a hand loop over submit_job, because packs.json kept
    no spec and there was no batch submit. submit_packs takes the batch folders. Every job passes
    submit_job's checks, the worst cases add up against the budget, one refusal submits nothing, and a
    rerun sends only what was never sent. The scheduler is a stub; key and config are in a temporary HOME."""
    from hpc_codes import server
    from hpc_mcp import hpc_server
    from facilities.registry import get_backend

    backend = get_backend("hokusai")
    sent, fail_at = [], []

    def fake_submit(spec):
        if len(sent) in fail_at:
            fail_at.clear()
            raise RuntimeError("Timed out; the command may still be running")
        sent.append(spec)
        return {"job_id": str(100 + len(sent))}

    with tempfile.TemporaryDirectory() as tmp:
        home = pathlib.Path(tmp)
        cfg = home / "hokusai.json"

        def configure(budget):
            cfg.write_text(json.dumps({"ssh": {"host": "hokusai.example"}, "defaults": {"account": "rb000000"},
                                       "submit_guard": {"budget_core_hours": budget}}))

        env = {k: v for k, v in os.environ.items() if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT")}
        env.update(HOME=tmp, HOKUSAI_CONFIG=str(cfg), HPC_SUBMIT_GUARD="1",
                   HPC_RECORDS_USER_DIR=str(home / "records"))
        with patch.dict(os.environ, env, clear=True), patch.object(backend, "submit", fake_submit):
            configure(100000)
            server.records_append("hokusai", "software_registry", {
                "build_id": "cp2k-2026.2-psmp-cpu-gcc", "facility": "hokusai", "code": "cp2k",
                "version": "2026.2", "variant": {"exe": "psmp", "target": "cpu"}, "toolchain": "gcc",
                "install_path": "software/cp2k", "env_script": "~/software/cp2k/cp2k_env.sh",
                "test_status": {"level": "none", "result": "pass"}, "default": True, "date": "2026-11-04"})
            plan = server.launch_plan("hokusai", "cp2k", "aimd_step", {"atoms": 456, "label": "UiO-66-conv"},
                                      nodes=1)

            def batch(name, n):
                d = home / name
                d.mkdir()
                (d / "batch.json").write_text(json.dumps({
                    "kind": "cp2k-label-batch", "version": 1, "input": "label.inp", "output": "label.out",
                    "wfn": "label-RESTART.wfn", "settings": {},
                    "frames": [{"name": f"f{i:04d}"} for i in range(n)]}))
                server.cp2k_pack_jobs("hokusai", str(d), f"~/agent/work/{name}", plan, frames_per_job=1,
                                      frame_s=600.0)
                return d

            a, b = batch("batch-a", 3), batch("batch-b", 2)
            packs = json.loads((a / "packs.json").read_text())["packs"]
            assert packs[0]["spec"]["plan_signature"], packs[0]
            both = [str(a), str(b)]

            def submit(dirs=both, **kw):
                return hpc_server.submit_packs("hokusai", dirs, **kw)

            def refused(needle, dirs=both):
                before = len(sent)
                try:
                    submit(dirs)
                except ValueError as e:
                    assert needle in str(e), (needle, str(e))
                else:
                    raise AssertionError(f"accepted, expected {needle!r}")
                assert len(sent) == before, "a refused batch submitted something"

            dry = submit(dry_run=True)
            assert dry["verdict"] == "accept" and dry["to_submit"] == 5 and not sent, dry
            assert not list(a.glob("submitted-*")), "dry_run wrote a record"
            one = dry["worst_case_core_hours"] / 5

            # every job fits the budget alone, the five together do not: nothing goes out
            configure(one * 4.5)
            single = hpc_server.submit_job("hokusai", hpc_server.JobSpec.model_validate(packs[0]["spec"]),
                                           dry_run=True)
            assert single["verdict"] == "accept", single
            refused("add up to")
            assert submit(dry_run=True)["verdict"] == "refuse"
            configure({"rb000000": one * 4.5, "*": 100000})
            refused("account rb000000")
            configure(100000)

            # one bad job (altered resources, or no spec) refuses the whole batch
            good = (b / "packs.json").read_text()
            data = json.loads(good)
            data["packs"][1]["spec"]["resources"]["node_count"] = 4
            (b / "packs.json").write_text(json.dumps(data))
            refused("spec.resources.node_count is 4")
            del data["packs"][1]["spec"]["plan_signature"]
            (b / "packs.json").write_text(json.dumps(data))
            refused("no plan_signature")
            del data["packs"][1]["spec"]
            (b / "packs.json").write_text(json.dumps(data))
            refused("no spec")
            (b / "packs.json").write_text(good)
            refused("each once", [str(a), str(a)])

            # the third submit fails: two recorded, the third kept as unknown and never sent again
            fail_at.append(2)
            out = submit()
            assert out["submitted"] == 2 and out["not_submitted"] == 2 and "pack-03" in out["error"], out
            out = submit()
            assert out["submitted"] == 2 and out["already_submitted"] == 2, out
            assert out["unknown"] == ["batch-a/pack-03.sh"], out
            assert [s.name for s in sent] == ["batch-a-p01", "batch-a-p02", "batch-b-p01", "batch-b-p02"]
            out = submit()
            assert out["submitted"] == 0 and out["already_submitted"] == 4 and len(sent) == 4, out

            # recorded jobs still count against the budget when new packs are added
            server.cp2k_pack_jobs("hokusai", str(b), "~/agent/work/batch-b", plan, frames_per_job=1,
                                  frame_s=600.0, frames=["f0000"])
            configure(one * 5.5)
            refused("add up to")
            configure(one * 6.5)
            assert submit()["submitted"] == 1

            # new packs under an old script name are not silently skipped
            server.cp2k_pack_jobs("hokusai", str(b), "~/agent/work/batch-b", plan, frames_per_job=1,
                                  frame_s=600.0, frames=["f0001"], overwrite=True)
            refused("packs.json changed")
