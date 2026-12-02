import gzip
import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT, no_user_config

LABEL = 'raspa_bench_records records a finished TMMC run (no "Simulation finished!" in TMMC)'

FIX = ROOT / "tests" / "fixtures" / "raspa" / "tmmc_live"
BUILD = {"build_id": "raspa3-3.0.30-other-cpu-rpm", "facility": "hokusai", "code": "raspa",
         "version": "3.0.30", "variant": {"exe": "other", "target": "cpu"},
         "toolchain": "prebuilt el8 RPM", "install_path": "~/software/mlip/2026.10/raspa3/root/usr",
         "env_script": "~/software/mlip/2026.10/raspa3/raspa3_env.sh",
         "test_status": {"level": "smoke", "result": "pass"}, "default": True, "date": "2026-11-17"}
SYSTEM = {"label": "UiO-66-conv-2x2x2-water", "atoms": 3648,
          "elements": {"Zr": 192, "O": 1024, "C": 1536, "H": 896}, "periodic": "xyz", "kpoints": "none"}
METHOD = {"model": "TIP4P/2005 + UFF LJ (Lorentz-Berthelot), REPEAT charges, LJ shifted at 12 A, Ewald",
          "interface": "RASPA3 tmmc"}


def raspa_bench_records_takes_a_finished_tmmc_run():
    """kairo F13 (live-tmmc-1, job 10294805): RASPA3 3.0.30 prints neither 'Simulation finished!' nor
    'Final state after N cycles' for MonteCarloTransitionMatrix, so raspa_bench_records refused the
    finished 1-core TMMC run ("no finished run") and launch_plan kept no TMMC timing. A TMMC run is
    finished when the total time is printed and tmmc/tmmc_statistics.txt's steps equal the production
    MC steps; the molecules are the last report's running average. A killed run (no closing timings)
    or statistics from an earlier bias update still give no record."""
    from hpc_codes import raspa, server

    env = {k: v for k, v in os.environ.items()
           if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT", "HPC_SUBMIT_GUARD")}
    text = gzip.decompress((FIX / "output_298_950.7.s0.txt.gz").read_bytes()).decode()
    stats = (FIX / "tmmc_statistics.txt").read_text()
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOME": tmp}):
        server.records_append("hokusai", "software_registry", [BUILD])

        def run(name, out_text, stats_text):
            d = pathlib.Path(tmp) / name
            (d / "output").mkdir(parents=True)
            (d / "output" / "output_298_950.7.s0.txt").write_text(out_text)
            if stats_text is not None:
                (d / "tmmc").mkdir()
                (d / "tmmc" / "tmmc_statistics.txt").write_text(stats_text)
            return str(d)

        def rec(d):
            return raspa.bench_records("hokusai", [{"output": d}], SYSTEM, METHOD, 1, local=True,
                                       date="2026-12-02", tag="live-tmmc-1", dry_run=True,
                                       node_type="MPC (bwmpc), 112 cores")

        got = rec(run("w0-12", text, stats))
        (r,) = got["records"]
        assert r["method"]["interface"] == "RASPA3 tmmc" and r["threads_per_rank"] == 1, r
        assert r["id"] == "hokusai-raspa-2026-12-02-uio66conv2x2x2water-mcstep-tmmc-live-tmmc-1-1x1-w012", r["id"]
        assert abs(r["metric"]["value"] - 411.777685 / 660000) < 1e-9, r["metric"]
        assert r["extra"] == {"mc_steps": 660000, "cycles": 35000, "molecules": 0.266}, r["extra"]

        t = raspa.timings(text)            # the output alone (no statistics): not finished, as before
        assert t["finished"] is False and t["tmmc_steps"] is None, t
        for name, out_text, stats_text in (
                ("killed", text[:text.index("Production run counting of the MC moves")], stats),
                ("stale", text, stats.replace("660000 steps", "500000 steps")),
                ("nostats", text, None)):
            try:
                rec(run(name, out_text, stats_text))
            except ValueError as e:
                assert "no finished run" in str(e), (name, e)
            else:
                raise AssertionError(f"{name}: recorded an unfinished TMMC run")
