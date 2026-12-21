"""The MACE committee-scoring job of an active-learning round, as one run folder.

Every round so far (r2 pool, r3 pool job 9965272, the W1 water pool) scored its
MLMD pool by hand-copying run_pool.sh and a wrapper that stubbed hyogo's mcp
import (tool gap 21). render() writes the same folder from arguments: the pool
files, the mace pack's predict.py, and run_pool.sh, which runs predict.py for
each pool file with every member (restartable per file), then hyogo's
`python -m hyogo.mace.committee_run` on the cluster, so only the four committee
files come back to the laptop. Local only: nothing here touches the cluster.

Walltime: predict.py's cost is about linear in frames x atoms x members. The
basis is job 9965272 (round-3 pool, HOKUSAI mpc, 28 threads, float64, CPU):
3,948 frames x 456 atoms x 4 members in 2.8 h, all steps included.
"""
import json
import math
import re
import shutil
from pathlib import Path

BASIS = {"job": "9965272", "what": "round-3 pool, 4 round-2 members, Default head, float64, CPU",
         "frames": 3948, "atoms": 456, "members": 4, "threads": 28, "elapsed_s": 2.8 * 3600}
S_PER_ATOM_EVAL = BASIS["elapsed_s"] / (BASIS["frames"] * BASIS["atoms"] * BASIS["members"])
LOAD_S = 10            # model load + torch start, per pool file and member (rough)
PREDICT_PY = Path(__file__).resolve().parents[1] / "codes" / "mace" / "eval" / "scripts" / "predict.py"
OUTPUTS = ["scores.npy", "scores.json", "committee.csv", "committee.json"]
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def count_frames(path: Path) -> tuple[int, int, int]:
    """(frames, total atoms, max atoms) of an extxyz file, from its count lines."""
    frames = total = most = 0
    with open(path) as fh:
        while True:
            line = fh.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                n = int(line.split()[0])
            except ValueError:
                raise ValueError(f"{path}: expected an atom count, got {line[:60]!r}; "
                                 "the pool must be plain extxyz (structure_to_extxyz's out)") from None
            fh.readline()
            for _ in range(n):
                if not fh.readline():
                    raise ValueError(f"{path}: frame {frames} is cut short")
            frames, total, most = frames + 1, total + n, max(most, n)
    if not frames:
        raise ValueError(f"{path} has no frames")
    return frames, total, most


def _hms(s: int) -> str:
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _sh_path(p: str) -> str:
    """A remote path for a double-quoted shell word: ~/ becomes $HOME/."""
    if p.startswith("~/"):
        p = "$HOME/" + p[2:]
    if any(c in p for c in '"`\\\n') or not (p.startswith("/") or p.startswith("$HOME/")):
        raise ValueError(f"{p!r}: give an absolute or ~/ path with no quotes or backslashes")
    return p


def script(name, stems, members, env_script, threads, head, dtype, dispersion, hyogo_src,
           trust_lo, trust_hi, header) -> str:
    models = "\n".join(f'  --model {m}="{_sh_path(p)}"' for m, p in members.items())
    done = " && ".join(f"[ -s pred/$s/{m}.predictions.json ]" for m in members)
    member_args = " ".join("--member " + ",".join(f"pred/{s}/{m}.predictions.json" for s in stems)
                           for m in members)
    trust = (f" --trust-lo {trust_lo:g}" if trust_lo is not None else "") + \
            (f" --trust-hi {trust_hi:g}" if trust_hi is not None else "")
    head_arg = f" --head {head}" if head else ""
    return f"""#!/bin/bash
{header}
# Written by mlip_committee_job_render; rerun (resubmit) to finish what is left: a pool file whose
# members all have predictions is skipped. Only committee/{{{",".join(OUTPUTS)}}} go back.
set -u
source "{_sh_path(env_script)}"
export OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads}
HYOGO_SRC="{_sh_path(hyogo_src)}"
# fail now, not after the predictions: the committee step needs hyogo's mcp-free entry point
PYTHONPATH="$HYOGO_SRC" python -c "import hyogo.mace.committee_run" || {{ echo "no hyogo.mace.committee_run under $HYOGO_SRC: upload a hyogo checkout that has it"; exit 3; }}
MODELS=(
{models}
)
STEMS="{' '.join(stems)}"
mkdir -p pred log
rc=0
for s in $STEMS; do
  if {done}; then echo "$s done before"; continue; fi
  python predict.py pool/$s.extxyz --out-dir pred/$s --dispersion {dispersion}{head_arg} --dtype {dtype} --overwrite "${{MODELS[@]}}" > log/$s.log 2>&1 || {{ echo "$s failed rc=$?"; rc=1; }}
  grep -E "frames," log/$s.log | tail -1
done
if [ $rc -ne 0 ]; then echo "committee skipped: a pool file failed (log/); resubmit to finish"; exit $rc; fi
PYTHONPATH="$HYOGO_SRC" python -m hyogo.mace.committee_run committee --overwrite{trust} {member_args} > committee.log 2>&1 || {{ echo "committee failed"; rc=1; }}
tail -n 30 committee.log
exit $rc
"""


def render(pool, members, remote_dir, out_dir, *, env_script, partition, head="Default",
           dtype="float64", dispersion="none", trust_lo=None, trust_hi=None, threads=28,
           hyogo_src="~/agent/work/tools/hyogo-src", name=None, safety=2.0, memory_gib=None,
           note=None, overwrite=False) -> dict:
    if isinstance(pool, str):
        pool = [pool]
    if not pool:
        raise ValueError("pool: give the pool extxyz files (structure_to_extxyz's outputs), in pool order")
    if not isinstance(members, dict) or len(members) < 2:
        raise ValueError("members: give at least 2 as {name: model path on the cluster}")
    for m in members:
        if not _NAME.fullmatch(m):
            raise ValueError(f"member name {m!r}: letters, digits, _ . - only (it names the predictions file)")
    if dispersion not in ("none", "included"):
        raise ValueError('dispersion is "none" or "included": what the members\' energies contain')
    if dtype not in ("float64", "float32"):
        raise ValueError('dtype is "float64" or "float32"')
    if head is not None and not _NAME.fullmatch(head):
        raise ValueError(f"head {head!r} is not a head name")
    if trust_lo is not None and trust_hi is not None and trust_lo >= trust_hi:
        raise ValueError("trust_lo must be below trust_hi")
    if int(threads) < 1:
        raise ValueError("threads must be at least 1")
    files = [Path(p).expanduser() for p in pool]
    stems = []
    for f in files:
        if not f.is_file():
            raise ValueError(f"{f} is not a local file: pool files are uploaded from this machine")
        if f.suffix != ".extxyz":
            raise ValueError(f"{f}: pool files must end in .extxyz")
        if f.stem in stems:
            raise ValueError(f"two pool files are named {f.stem}.extxyz; rename one")
        if not _NAME.fullmatch(f.stem):
            raise ValueError(f"{f.name}: the name must be letters, digits, _ . - only")
        stems.append(f.stem)
    rd = remote_dir.rstrip("/")
    _sh_path(rd)
    for p in [env_script, hyogo_src, *members.values()]:
        _sh_path(p)
    out = Path(out_dir).expanduser()
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise ValueError(f"{out} exists and is not empty; pass overwrite=true or another out_dir")
    counts = {s: count_frames(f) for s, f in zip(stems, files)}
    frames = sum(c[0] for c in counts.values())
    atom_frames = sum(c[1] for c in counts.values())
    k = len(members)
    est = atom_frames * k * S_PER_ATOM_EVAL * BASIS["threads"] / int(threads) + LOAD_S * k * len(stems)
    duration = max(1800, math.ceil((est * safety + 300) / 900) * 900)
    warnings = []
    if int(threads) != BASIS["threads"]:
        warnings.append(f"the timing basis ran {BASIS['threads']} threads; at {threads} the estimate "
                        "assumes linear scaling, which is rough")
    if "agent/work/" not in rd:
        warnings.append(f"{rd} is not under ~/agent/work/, where agent runs belong")
    if not PREDICT_PY.is_file():
        warnings.append("predict.py was not found beside this server: upload the mace pack's "
                        f"eval/scripts/predict.py to {rd}/predict.py yourself")
    jobname = name or out.name
    lo, hi = min(c[2] for c in counts.values()), max(c[2] for c in counts.values())
    header = (f"# {jobname}: score {len(stems)} pool file(s) ({frames:,} frames, {lo}-{hi} atoms) with "
              f"{k} committee members ({head or 'only'} head, {dtype}, CPU, {threads} threads),\n"
              f"# then hyogo's committee_run on the cluster (sigma_F,max per frame). Run from {rd}.")
    if note:
        header += "\n# " + "\n# ".join(str(note).splitlines())
    text = script(jobname, stems, members, env_script, int(threads), head, dtype, dispersion,
                  hyogo_src, trust_lo, trust_hi, header)
    if out.exists() and overwrite:
        shutil.rmtree(out)
    (out / "pool").mkdir(parents=True)
    for s, f in zip(stems, files):
        shutil.copyfile(f, out / "pool" / f"{s}.extxyz")
    (out / "run_pool.sh").write_text(text)
    written = ["run_pool.sh"] + [f"pool/{s}.extxyz" for s in stems]
    if PREDICT_PY.is_file():
        shutil.copyfile(PREDICT_PY, out / "predict.py")
        written.append("predict.py")
    resources = {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": int(threads)}
    if memory_gib:
        resources["memory"] = int(float(memory_gib) * 2**30)
    spec = {"name": jobname, "directory": rd, "executable": "bash run_pool.sh",
            "resources": resources,
            "attributes": {**({"queue_name": partition} if partition else {}), "duration": _hms(duration)}}
    summary = {"pool": [{"file": f"{s}.extxyz", "frames": counts[s][0], "atoms_max": counts[s][2]}
                        for s in stems],
               "frames": frames, "members": list(members),
               "estimate": {"seconds": round(est), "duration": _hms(duration), "safety": safety,
                            "basis": f"job {BASIS['job']}: {BASIS['frames']:,} frames x {BASIS['atoms']} "
                                     f"atoms x {BASIS['members']} members in {BASIS['elapsed_s'] / 3600:.1f} h "
                                     f"at {BASIS['threads']} threads"}}
    job = {"tool": "mlip_committee_job_render", "remote_dir": rd, "stems": stems,
           "local_pool": [str(f) for f in files], "members": members, "head": head, "dtype": dtype,
           "dispersion": dispersion, "trust_lo": trust_lo, "trust_hi": trust_hi, "threads": int(threads),
           "env_script": env_script, "hyogo_src": hyogo_src, "spec": spec, **summary}
    (out / "committee_job.json").write_text(json.dumps(job, indent=1) + "\n")
    written.append("committee_job.json")
    return {"out_dir": str(out), "files": written, **summary, "spec": spec,
            "upload": {"local_path": str(out), "remote_path": rd},
            "preflight": {"fs_stat": f"{hyogo_src.rstrip('/')}/hyogo/mace/committee_run.py",
                          "models": list(members.values())},
            "download": {"fs_download": [{"remote_path": f"{rd}/committee/{o}",
                                          "local_path": str(out / "committee" / o)} for o in OUTPUTS],
                         "log": f"{rd}/committee.log"},
            "then": {"mlip_select_frames": {"pool": [str(out / "pool" / f"{s}.extxyz") for s in stems],
                                            "scores": str(out / "committee" / "scores.npy")}},
            "warnings": warnings}
