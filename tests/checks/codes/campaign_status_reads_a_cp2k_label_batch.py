import gzip
import os
import pathlib
import shutil
import tempfile
from unittest.mock import patch
from checks._common import ROOT, local_run_command

LABEL = 'campaign_status finds a cp2k_make_label_batch folder and reads it in place (kairo CS-1)'


def campaign_status_reads_a_cp2k_label_batch():
    """kairo CS-1: campaign_status defaulted to the VASP fleet's layout
    ([A-Z]*/f###, vasp.out, OUTCAR), so a CP2K label batch (flat
    fNNNN/label.out) showed 0 frames. With no layout, a root holding a
    cp2k_make_label_batch manifest is read with the label layout, in the same
    one command: frames at the root, done in place when label.out has
    PROGRAM ENDED (the packed jobs' own test), the log tail of the others.
    An explicit layout still wins, and a fleet tree is still read as one."""
    from hpc_codes import campaign, server
    batch_fx = ROOT / "tests" / "fixtures" / "cp2k_label_batch"
    out_gz = ROOT / "tests" / "fixtures" / "cp2k_outputs" / "r2scan-sp.out.gz"
    calls = []

    def run(facility, cmd, timeout=None):
        calls.append(cmd)
        return local_run_command(facility, cmd, timeout)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        root = tmp / "r1 r2scan"            # a space: the root must be quoted
        shutil.copytree(batch_fx, root)
        ended = gzip.decompress(out_gz.read_bytes()).decode()
        (root / "f0000" / "label.out").write_text(ended)
        for name in ("f0001", "f0002"):     # done, like f0000
            shutil.copytree(root / "f0000", root / name)
        killed = root / "f0003"
        shutil.copytree(root / "f0000", killed)
        cut = ended.index(" ENERGY| Total FORCE_EVAL")
        (killed / "label.out").write_text(ended[:cut] + "  *** SCF run converged in    12 steps ***\n")
        (root / "f0004").mkdir()            # not run yet: no label.out
        shutil.copy(batch_fx / "f0000" / "label.inp", root / "f0004")
        (root / "logs").mkdir()             # not a frame
        envs = {"HPC_RECORDS_USER_DIR": str(tmp / "records"), "HOKUSAI_HOST": "localhost"}
        with patch.object(campaign, "run_command", run), patch.dict(os.environ, envs):
            r = server.campaign_status("hokusai", str(root))
            assert len(calls) == 1, "more than one command for one status"
            calls.clear()
            assert r["layout_used"] == "cp2k_label_batch", r
            assert r["total"] == 5 and r["counts"]["done"] == 3 and r["counts"]["pending"] == 2, r
            assert r["left"] == 2 and r["summary"].startswith("3 of 5 done"), r["summary"]
            assert not r["warnings"], r["warnings"]
            assert list(r["by_group"]) == ["."], r["by_group"]
            assert r["by_group"]["."]["done"] == 3, r["by_group"]
            r2 = server.campaign_status("hokusai", str(root), limit=0, record=True)
            from hpc_codes import records
            snap = records.query("hokusai", "campaign", {"id": r2["record_id"]})[0]
            assert sorted(snap["frames"]) == [f"f000{i}" for i in range(5)], snap["frames"]
            assert snap["frames"]["f0003"]["log_tail"].strip().startswith("*** SCF run converged"), snap["frames"]
            assert snap["layout"]["end_regex"] == "PROGRAM ENDED AT", snap["layout"]
            calls.clear()
            # the not-done frame with a log shows its last line; nothing needs attention by itself
            assert r["attention_total"] == 0, r["attention"]

            # an explicit layout wins over the manifest (the old call, now pointless but honoured)
            r = server.campaign_status("hokusai", str(root), layout={"frame_glob": "f[0-9][0-9][0-9]"})
            assert r["layout_used"] == "given" and r["total"] == 0, r
            # the caller's label layout from before CS-1 still works, now with done frames
            r = server.campaign_status("hokusai", str(root), layout={
                "group_glob": ".", "frame_glob": "f[0-9][0-9][0-9][0-9]", "log_file": "label.out",
                "end_file": "label.out", "end_regex": "PROGRAM ENDED AT"})
            assert r["total"] == 5 and r["counts"]["done"] == 3, r
            try:
                server.campaign_status("hokusai", str(root), layout={"end_regex": ""})
            except ValueError as e:
                assert "end_regex" in str(e), e
            else:
                raise AssertionError("an empty end_regex was taken")

            # a manifest of another kind is not a label batch: the fleet layout as before
            (root / "batch.json").write_text('{"kind": "something-else"}\n')
            r = server.campaign_status("hokusai", str(root))
            assert r["layout_used"] == "fleet" and r["total"] == 0, r
            # and a fleet tree without a manifest is read with the fleet layout
            fleet = tmp / "fleet"
            (fleet / "Mo2CO2" / "f000").mkdir(parents=True)
            (fleet / "completed" / "Mo2CO2" / "f001").mkdir(parents=True)
            r = server.campaign_status("hokusai", str(fleet))
            assert r["layout_used"] == "fleet" and r["total"] == 2 and r["counts"]["done"] == 1, r
