import os
import pathlib
import re
import subprocess
import tempfile
from checks._common import ROOT

LABEL = 'cp2k_pack_jobs driver fails a job whose frame did not end'


def cp2k_pack_driver_fails_a_job_whose_frame_did_not_end():
    """TG-AL29a: pack-NN.sh ran on HOKUSAI node bwmpc232, srun died in < 1 s
    (slurm.conf permission denied), no frame ended, and the script exited 0,
    so sacct said COMPLETED for 50 of 68 block D label jobs. The driver is
    run here with stub launchers: a frame that ran and did not end exits 1
    (the real pack log's lines come out the same); all ended, all skipped as
    finished, or a stop for time with nothing run: exit 0."""
    from hpc_codes.cp2k.label_array import driver
    real = (ROOT / "tests" / "fixtures" / "cp2k_labels" / "bwmpc232-pack-11.log").read_text()
    strip = lambda t: [re.sub(r"^\S+ \S+ ", "", ln) for ln in t.splitlines()]
    srun_dies = ("#!/bin/bash\necho 'srun: error: s_p_parse_file: unable to read "
                 "\"/etc/slurm/slurm.conf\": Permission denied' >&2\nexit 1\n")
    cp2k_ends = '#!/bin/bash\nwhile [ "$1" != -o ]; do shift; done\necho " PROGRAM ENDED AT" > "$2"\n'
    half = ('#!/bin/bash\nwhile [ "$1" != -o ]; do shift; done\n'
            '[ "$(basename "$PWD")" = f0001 ] && exit 1\necho " PROGRAM ENDED AT" > "$2"\n')

    def run(tmp, launcher, frames, budget=60, duration=3600, done=()):
        batch = tmp / f"b{len(list(tmp.iterdir()))}"
        for f in frames:
            (batch / f).mkdir(parents=True)
            (batch / f / "label.inp").write_text("&GLOBAL\n&END\n")
        for f in done:
            (batch / f / "label.out").write_text(" PROGRAM ENDED AT\n")
        stub = batch / "launch.sh"
        stub.write_text(launcher)
        stub.chmod(0o755)
        (batch / "pack-11.sh").write_text(driver("w2d", 11, 17, frames, f"bash {stub} srun", budget,
                                                 duration, False, "label.inp", "label.out",
                                                 "label-RESTART.wfn", None))
        env = {**os.environ, "SLURM_JOB_ID": "10548913"}
        p = subprocess.run(["bash", "pack-11.sh"], cwd=batch, env=env, capture_output=True, text=True)
        return p.returncode, (batch / "pack-11.log").read_text()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        rc, log = run(tmp, srun_dies, ["f0010"])
        assert rc == 1, (rc, log)
        got = [re.sub(r"on \S+,", "on bwmpc232,", ln) for ln in strip(log)]
        assert got[:3] == strip(real), (got, strip(real))
        assert got[3] == "fail: 1 of 1 frames run here did not end", got
        rc, log = run(tmp, half, ["f0000", "f0001", "f0002"])
        assert rc == 1 and "end: 2 of 3 frames ended" in log and "fail: 1 of 3" in log, (rc, log)
        rc, log = run(tmp, cp2k_ends, ["f0000", "f0001"])
        assert rc == 0 and "end: 2 of 2 frames ended" in log and "fail" not in log, (rc, log)
        rc, log = run(tmp, srun_dies, ["f0000", "f0001"], done=("f0000", "f0001"))
        assert rc == 0 and log.count("skip: finished") == 2, (rc, log)
        # no time left for a frame: nothing ran, nothing failed; a resubmit runs it
        rc, log = run(tmp, srun_dies, ["f0000"], budget=600, duration=600)
        assert rc == 0 and "stop before f0000" in log and "end: 0 of 1" in log, (rc, log)
