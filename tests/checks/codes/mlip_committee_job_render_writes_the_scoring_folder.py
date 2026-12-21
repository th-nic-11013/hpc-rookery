import json
import pathlib
import subprocess
import tempfile
from checks._common import no_user_config

LABEL = 'mlip_committee_job_render writes a restartable committee-scoring folder (tool gap 21)'

# stands in for python on the login node: logs its call and writes what predict.py / committee_run would
STUB = """#!/bin/bash
echo "$*" >> "{log}"
if [ "$1" = -c ]; then exit 0; fi
if [ "$1" = -m ]; then mkdir -p committee; for f in scores.npy scores.json committee.csv committee.json; do echo x > committee/$f; done; exit 0; fi
pool=$2; out=""; prev=""
for a in "$@"; do
  [ "$prev" = --out-dir ] && out=$a
  case "$prev" in --model) n=${{a%%=*}}; mkdir -p "$out"; [ -n "$FAIL" ] && [[ $pool == *$FAIL* ]] && exit 1; echo '{{}}' > "$out/$n.predictions.json";; esac
  prev=$a
done
echo "3 frames, done"
"""


def _xyz(path: pathlib.Path, atoms: list[int]) -> None:
    lines = []
    for n in atoms:
        lines += [str(n), 'Lattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3']
        lines += [f"H {i}.0 0.0 0.0" for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def mlip_committee_job_render_writes_the_scoring_folder():
    """The hand-made scoring jobs (r3 pool job 9965272, W1 water pool) as one
    call: the folder (pool copies, predict.py, run_pool.sh, committee_job.json),
    the spec (mpc from MACE_CPU, cores = threads, walltime from frames x atoms x
    members on the 9965272 basis), the script run with a stub python (every
    member on every file, the committee step through python -m
    hyogo.mace.committee_run with members in pool order and the trust window,
    a resubmit that skips finished files and redoes a failed one, no
    committee step after a failure), and every refusal."""
    from hpc_codes import mlip_committee as mc
    from hpc_codes.mcp_tools.mace import mlip_committee_job_render as render
    members = {"r3m0": "~/agent/work/mf/m0/m0.model", "r3s1": "/abs/s1.model", "r3s2": "~/agent/work/mf/s2.model"}
    with no_user_config("hokusai"), tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        _xyz(d / "w02-300K.extxyz", [3, 3, 3])
        _xyz(d / "w30-450K.extxyz", [5, 7])
        pool = [str(d / "w30-450K.extxyz"), str(d / "w02-300K.extxyz")]    # pool order is the caller's
        env = d / "env.sh"
        env.write_text("export ENV_SOURCED=1\n")
        out = d / "job"
        r = render("hokusai", pool, members, "~/agent/work/mf/eval-x/", str(out), trust_lo=12,
                   env_script=str(env), name="eval-x")
        assert sorted(r["files"]) == sorted(["run_pool.sh", "pool/w30-450K.extxyz", "pool/w02-300K.extxyz",
                                             "predict.py", "committee_job.json"]), r["files"]
        assert r["pool"] == [{"file": "w30-450K.extxyz", "frames": 2, "atoms_max": 7},
                             {"file": "w02-300K.extxyz", "frames": 3, "atoms_max": 3}], r["pool"]
        assert r["frames"] == 5 and r["warnings"] == [], r
        est = 21 * 3 * mc.S_PER_ATOM_EVAL + mc.LOAD_S * 3 * 2
        assert r["estimate"]["seconds"] == round(est) and r["estimate"]["duration"] == "00:30:00", r["estimate"]
        spec = r["spec"]
        assert spec == {"name": "eval-x", "directory": "~/agent/work/mf/eval-x", "executable": "bash run_pool.sh",
                        "resources": {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 28},
                        "attributes": {"queue_name": "mpc", "duration": "00:30:00"}}, spec
        assert r["then"]["mlip_select_frames"]["pool"] == [str(out / "pool" / "w30-450K.extxyz"),
                                                           str(out / "pool" / "w02-300K.extxyz")]
        assert r["preflight"]["fs_stat"].endswith("hyogo-src/hyogo/mace/committee_run.py")
        assert (out / "pool" / "w02-300K.extxyz").read_bytes() == (d / "w02-300K.extxyz").read_bytes()
        assert json.loads((out / "committee_job.json").read_text())["stems"] == ["w30-450K", "w02-300K"]
        # the round-3 basis itself: 3,948 x 456-atom frames x 4 members at 28 threads -> 2.8 h + loads
        assert abs(3948 * 456 * 4 * mc.S_PER_ATOM_EVAL - 2.8 * 3600) < 1
        big = mc.render([str(d / "w02-300K.extxyz")], members, "~/agent/work/x", str(d / "t"), env_script="/e",
                        partition=None, threads=14, safety=1.0)
        assert big["warnings"] and "rough" in big["warnings"][0] and "queue_name" not in big["spec"]["attributes"]

        # run it with the stub python
        run = d / "run"
        subprocess.run(["cp", "-R", str(out), str(run)], check=True)
        bindir = d / "bin"
        bindir.mkdir()
        log = d / "python.log"
        (bindir / "python").write_text(STUB.format(log=log))
        (bindir / "python").chmod(0o755)
        base = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(d / "home")}

        def go(fail=""):
            p = subprocess.run(["bash", "run_pool.sh"], cwd=run, env={**base, "FAIL": fail},
                               capture_output=True, text=True)
            calls = log.read_text().splitlines() if log.exists() else []
            log.unlink(missing_ok=True)
            return p, calls

        p, calls = go(fail="w02-300K")
        assert p.returncode == 1 and "w02-300K failed" in p.stdout and "committee skipped" in p.stdout, p.stdout
        assert not any(c.startswith("-m") for c in calls), calls
        assert (run / "pred" / "w30-450K" / "r3s2.predictions.json").is_file()
        p, calls = go()
        assert p.returncode == 0 and "w30-450K done before" in p.stdout, p.stdout + p.stderr
        pred = [c for c in calls if c.startswith("predict.py")]
        assert len(pred) == 1 and pred[0].startswith("predict.py pool/w02-300K.extxyz --out-dir pred/w02-300K "
                                                     "--dispersion none --head Default --dtype float64 --overwrite"), pred
        home = d / "home"
        assert f"--model r3m0={home}/agent/work/mf/m0/m0.model --model r3s1=/abs/s1.model" in pred[0], pred[0]
        com = [c for c in calls if c.startswith("-m")]
        assert com == ["-m hyogo.mace.committee_run committee --overwrite --trust-lo 12 "
                       + " ".join("--member " + ",".join(f"pred/{s}/{m}.predictions.json"
                                                         for s in ("w30-450K", "w02-300K")) for m in members)], com
        assert sorted(x.name for x in (run / "committee").iterdir()) == sorted(mc.OUTPUTS)

        # refusals
        def refused(why, **kw):
            args = {"facility": "hokusai", "pool": pool, "members": members, "remote_dir": "~/agent/work/y",
                    "out_dir": str(d / "r"), "env_script": "/e", **kw}
            try:
                render(**args)
            except ValueError as e:
                assert why in str(e), (why, str(e))
            else:
                raise AssertionError(f"not refused: {kw}")
        refused("at least 2", members={"a": "/m"})
        refused("letters", members={"a b": "/m", "c": "/n"})
        refused("two pool files", pool=pool + [pool[0]])
        refused("not a local file", pool=[str(d / "nope.extxyz")])
        refused("absolute", remote_dir="agent/work/y")
        refused("absolute", members={"a": "rel.model", "b": "/m"})
        refused("trust_lo", trust_lo=20, trust_hi=10)
        refused('"none" or "included"', dispersion="d3")
        refused("not empty", out_dir=str(out))
        cut = d / "cut.extxyz"
        cut.write_text("4\ncomment\nH 0 0 0\n")
        refused("cut short", pool=[str(cut)])
