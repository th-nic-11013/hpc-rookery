import os
import pathlib
import tarfile
import tempfile
from unittest.mock import patch
from checks._common import ROOT, no_user_config

LABEL = 'launch_plan sizes RASPA3 Monte Carlo points from the shipped records of the past runs'

FIX = ROOT / "tests" / "fixtures" / "raspa" / "mc_runs.tgz"
# fixture folder -> (label, interface, threads, side by side, date and tag of the shipped records)
# (the placements' records were superseded by "cut6" ones: their model said 12 A, the runs used 6 A; kairo F14-3)
GROUPS = {"placement": ("UiO-66-prim-water", "RASPA3 nvt", 1, 15, "2026-11-29", "cut6"),
          "ads": ("UiO-66-conv-2x2x2-water", "RASPA3 gcmc", 4, 1, "2026-11-17", "ads"),
          "test": ("UiO-66-conv-2x2x2-water", "RASPA3 gcmc", 4, 1, "2026-11-17", "test"),
          "desc2": ("UiO-66-conv-2x2x2-water", "RASPA3 gcmc", 4, 1, "2026-11-20", "desc2"),
          "des2": ("UiO-66-conv-2x2x2-water", "RASPA3 gcmc", 4, 1, "2026-11-23", "des2"),
          "seedc2": ("UiO-66-conv-2x2x2-water", "RASPA3 gcmc", 4, 1, "2026-11-20", "seedc2"),
          "psat": ("water-640-box", "RASPA3 npt", 4, 1, "2026-11-25", "psat")}
TOLERANCE = 0.30   # a past run's wall time from the other records, leaving its own out
BUILD = {"build_id": "raspa3-3.0.30-other-cpu-rpm", "facility": "hokusai", "code": "raspa",
         "version": "3.0.30", "variant": {"exe": "other", "target": "cpu"},
         "toolchain": "prebuilt el8 RPM", "install_path": "~/software/mlip/2026.10/raspa3/root/usr",
         "env_script": "~/software/mlip/2026.10/raspa3/raspa3_env.sh",
         "test_status": {"level": "smoke", "result": "pass"}, "default": True, "date": "2026-11-17"}


def raspa_launch_plan_reproduces_past_runs():
    """launch_plan(code="raspa") raised "no RASPA_LAUNCH template", so a kairo
    GCMC loop could not pass S2's launch_plan gate. A RASPA3 run costs a
    nearly flat time per MC step for one box and move set (UiO-66 2x2x2 GCMC:
    1.05 ms empty to 1.6 ms filled), while a cycle is max(20, N) steps. From
    the 44 finished runs of the UiO-66 water campaign (their timing lines in
    the fixture), raspa_bench_records rebuilds the shipped mc_step records;
    each run's wall time is planned from the other records within 30 %; a
    filled-box 5k+15k+60k point is capped at the 24 h limit with the cycles
    that fit (the desorption runs hit it); a batch of 15 placements is one
    job of 15 cores; and a box with no record, a missing loading, too many
    runs or cycles on an MD run are handled as the docstring says."""
    from hpc_codes import launch, raspa, records, server

    env = {k: v for k, v in os.environ.items()
           if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT", "HPC_SUBMIT_GUARD")}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOME": tmp}):
        server.records_append("hokusai", "software_registry", [BUILD])
        fx = pathlib.Path(tmp) / "fx"
        with tarfile.open(FIX) as tf:
            tf.extractall(fx, filter="data")
        old = records.superseded("hokusai", "benchmarks")
        shipped = {r["id"]: r for r in records.query("hokusai", "benchmarks", {"code": "raspa"})
                   if r["id"] not in old}
        assert len(old) == 15 and all("-cut6-" not in i for i in old), sorted(old)
        assert all("6 A" in r["method"]["model"] for r in shipped.values()
                   if r["system"]["label"] == "UiO-66-prim-water"), "a placement record keeps the 12 A model"
        assert len(shipped) == 44 and all(r["_scope"] == "facility" for r in shipped.values()), len(shipped)

        # 1. raspa_bench_records rebuilds every shipped record from the timing lines
        rebuilt = 0
        for group, (label, iface, T, conc, date, tag) in GROUPS.items():
            some = next(r for r in shipped.values() if r["system"]["label"] == label
                        and r["method"]["interface"] == iface)
            runs = [{"output": str(d)} for d in sorted((fx / group).iterdir())]
            got = raspa.bench_records("hokusai", runs, some["system"], some["method"], T, conc,
                                      local=True, date="2000-01-01", tag=tag, dry_run=True)
            assert not got["warnings"], got["warnings"]
            for rec in got["records"]:
                want = shipped[rec["id"].replace("2000-01-01", date)]
                assert rec["metric"] == want["metric"] and rec["extra"] == want["extra"], (rec, want)
                rebuilt += 1
        assert rebuilt == 44, rebuilt

        # 2. each past run's wall time, planned from the other records
        worst = (0.0, None)
        for group, (label, iface, T, conc, date, tag) in GROUPS.items():
            for d in sorted((fx / group).iterdir()):
                t = raspa.timings(next(d.glob("output/*.txt")).read_text())
                rid = next(i for i, r in shipped.items() if r["system"]["label"] == label
                           and r["method"]["interface"] == iface and r["date"] == date
                           and i.endswith("-" + "".join(c for c in d.name.lower() if c.isalnum())))
                with patch.object(records, "superseded", lambda f, rt, rid=rid: old | {rid}):
                    p = launch.plan("hokusai", "raspa", "mc_step",
                                    {"label": label, "atoms": shipped[rid]["system"]["atoms"],
                                     "molecules": t["molecules"]},
                                    {"interface": iface}, cycles=t["cycles"], runs=conc)
                assert rid not in p["basis"]["record_ids"], p["basis"]
                assert p["layout"]["threads_per_rank"] == T and p["layout"]["cores"] == T * conc, p["layout"]
                err = p["estimate"]["total_wall_s"] / t["time_s"]["total"] - 1
                worst = max(worst, (abs(err), f"{group}/{d.name}: {err:+.0%}"))
                assert abs(err) <= TOLERANCE, (group, d.name, p["estimate"], t["time_s"])
        assert worst[0] > 0.01, worst   # leave-one-out really used another record

        # 3. a filled box: 80k cycles x ~1,000 steps do not fit 24 h (jobs 9825681-88 did not)
        uio = {"label": "UiO-66-conv-2x2x2-water", "atoms": 3648, "molecules": 1000}
        p = server.launch_plan("hokusai", "raspa", "mc_step", uio, {"interface": "RASPA3 gcmc"},
                               cycles={"init": 5000, "equil": 15000, "prod": 60000})
        e = p["estimate"]
        assert e["suggested_duration"] == "24:00:00" and e["total_wall_s"] > 86400, e
        assert 30000 < e["cycles_per_job"] < 60000 and e["steps_per_cycle"] == 1000, e
        assert any("24 h limit" in w and "restart" in w for w in p["warnings"]), p["warnings"]
        js = p["job_spec"]
        assert js["resources"] == {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 4}, js
        assert js["environment"]["OMP_NUM_THREADS"] == "4" and "raspa3_env.sh" in js["pre_launch"], js
        assert js["attributes"] == {"queue_name": "mpc"} and "launcher" not in js, js
        # an adsorption point from empty fits easily, at the nearly empty box's time per step
        p = launch.plan("hokusai", "raspa", "mc_step", dict(uio, molecules=5), {"interface": "RASPA3 gcmc"},
                        cycles={"init": 20000, "equil": 20000, "prod": 100000})
        assert p["estimate"]["value"] < 0.0013 and p["estimate"]["steps_per_cycle"] == 20, p["estimate"]

        # 4. a batch of placements: one job, one core per run
        p = launch.plan("hokusai", "raspa", "mc_step", {"label": "UiO-66-prim-water", "atoms": 114,
                                                         "molecules": 30}, cycles=20000, runs=15)
        assert p["job_spec"]["resources"]["cpu_cores_per_process"] == 15, p["job_spec"]
        assert p["estimate"]["suggested_duration"] == "00:15:00", p["estimate"]

        # 4b. hyogo's mode "nvt_mc" is the records' "RASPA3 nvt": an explicit alias (kairo F14-2), no looser match
        sysp = {"label": "UiO-66-prim-water", "atoms": 114, "molecules": 8}
        cyc = {"init": 5000, "equil": 5000, "prod": 10000}
        a = launch.plan("hokusai", "raspa", "mc_step", sysp, {"interface": "RASPA3 nvt_mc"}, cycles=cyc)
        b = launch.plan("hokusai", "raspa", "mc_step", sysp, {"interface": "RASPA3 nvt"}, cycles=cyc)
        assert a["basis"]["match"] == "exact" and a["basis"]["record_ids"] == b["basis"]["record_ids"], a["basis"]
        assert a["estimate"] == b["estimate"], (a["estimate"], b["estimate"])
        assert any("recorded as 'RASPA3 nvt'" in w for w in a["warnings"]), a["warnings"]
        for other in ("RASPA3 nvt-mc", "RASPA3 nvtmc", "RASPA3 nvt_mc2"):   # case is already ignored (_same)
            p = launch.plan("hokusai", "raspa", "mc_step", sysp, {"interface": other}, cycles=cyc)
            assert p["basis"]["match"] == "none", (other, p["basis"])
        d = sorted((fx / "placement").iterdir())[0]
        some = next(r for r in shipped.values() if r["system"]["label"] == "UiO-66-prim-water")
        got = raspa.bench_records("hokusai", [{"output": str(d)}], some["system"],
                                  {**some["method"], "interface": "RASPA3 nvt_mc"}, 1, local=True,
                                  date="2000-01-01", tag="f14", dry_run=True)
        try:   # kairo F14-5: another box's composition (the conventional cell's) is refused
            raspa.bench_records("hokusai", [{"output": str(d)}],
                                {**some["system"], "elements": {"Zr": 24, "O": 128, "C": 192, "H": 96}},
                                some["method"], 1, local=True, date="2000-01-01", tag="f14", dry_run=True)
        except ValueError as exc:
            assert "add up to 440" in str(exc), exc
        else:
            raise AssertionError("a 440-atom composition was accepted for the 114-atom box")
        rec = got["records"][0]
        assert rec["method"]["interface"] == "RASPA3 nvt" and "-mcstep-nvt-f14-" in rec["id"], rec
        assert any("recorded as 'RASPA3 nvt'" in w for w in got["warnings"]), got["warnings"]

        # 5. no record of the box: the pack's default threads, no estimate
        p = launch.plan("hokusai", "raspa", "mc_step", {"label": "MOF-801-water", "atoms": 100,
                                                         "molecules": 50}, cycles=1000)
        assert p["basis"]["match"] == "none" and p["estimate"] is None, p["basis"]
        assert p["layout"]["threads_per_rank"] == 1 and "UiO-66-prim-water" in p["basis"]["why"], p["basis"]

        # 6. refusals
        for kw, msg in ((dict(system={"label": "UiO-66-prim-water", "atoms": 114}), "molecules"),
                        (dict(runs=113), "split the batch"),
                        (dict(cycles={"init": 10, "warmup": 5}), "unknown stage"),
                        (dict(nodes=2), "one node")):
            args = {"system": {"label": "UiO-66-prim-water", "atoms": 114, "molecules": 30},
                    "cycles": 1000, **kw}
            try:
                launch.plan("hokusai", "raspa", "mc_step", **args)
            except ValueError as exc:
                assert msg in str(exc), (kw, exc)
            else:
                raise AssertionError(f"{kw} was accepted")
        try:
            launch.plan("hokusai", "lammps", "md_step", {"atoms": 456}, cycles=1000)
        except ValueError as exc:
            assert "mc_step" in str(exc), exc
        else:
            raise AssertionError("cycles on an md_step plan was accepted")

        from hpc_codes import mcp_tools
        if not mcp_tools.TOOLS:
            mcp_tools.load()
        assert "raspa_bench_records" in {f.__name__ for f in mcp_tools.TOOLS}
