---
name: hokusai-mlip-committee
description: Score an active-learning pool of MD frames with a committee of MACE models on HOKUSAI BigWaterfall2 (HBW2) and pick the frames to label - choose the members, write the scoring job with one tool call (mlip_committee_job_render), submit, bring back only the committee scores, and pick with mlip_select_frames, adding frames that must be labelled whatever their score. Use whenever the user wants committee disagreement, sigma_F, uncertainty or query-by-committee scores on MLMD frames, the next active-learning round's pool scored, or asks which frames to label next - even if they only say "score the water pool with the round-3 models".
---

# Committee scoring of an active-learning pool on HOKUSAI BigWaterfall2 (HBW2)

The committee step of an active-learning round: K fine-tuned members
predict forces on every pool frame, the per-frame spread (σ_F,max, the
DP-GEN max force deviation) ranks the frames, and `mlip_select_frames`
picks from it. Every cluster tool call uses `facility="hokusai"`. The
submit is shown to the user and needs their yes at that time.

## Contract

- **Reads:** the pool (local extxyz files from `structure_to_extxyz`,
  checked with `framework_check`), K ≥ 2 member models already on the
  cluster, and the round's plan (quotas, held-out blocks).
- **Writes:** a local run folder (`<campaign>/committee/job/`), the same
  folder on the cluster under `~/agent/work/`, and back on the laptop only
  `committee/{scores.npy, scores.json, committee.csv, committee.json}`.
  Predictions stay on the cluster.
- **Done when:** the σ_F,max summary (quantiles, per config_type, trust
  counts) is reported, the pick is proposed with its strata report, and
  the user has confirmed it before any labelling.

## When to score

- After a sampling round of MLMD (`hokusai-lammps-mlmd`) whose frames
  passed `framework_check` (no hard frames) and `trajectory_monitor`.
- Before labelling: the score is what keeps the label budget on frames
  the model does not yet know. A pool where the median σ_F,max sits at the
  committee's floor (the spread on its own training data) is already
  learned; say so instead of labelling more of it.

## Choosing members

- Same architecture, same training data size, differing in seed (and
  split or replay subset): round N's m0 plus 3 seeds (`-s1..-s3`) is the
  pattern. Four is enough; two gives a noisy spread.
- Members score the **non-replay head** (`head="Default"` for a multihead
  fine-tune). Never `pt_head`.
- `dispersion` says what the members' energies contain (`"none"` for a
  D3-free fine-tune); all members must agree or `committee_run` refuses.
- Score with the latest round's members, not the ones that made the pool's
  MD, unless the user asks to compare.

## Order

```text
r = mlip_committee_job_render(facility="hokusai", pool=[<local pool extxyz>, ...],
        members={"r3m0": "~/agent/work/.../m0.model", "r3s1": ..., ...},
        remote_dir="~/agent/work/<campaign>/eval-<pool>", out_dir="<campaign>/committee/job",
        head="Default", dtype="float64", dispersion="none", trust_lo=<floor>)
fs_stat(facility="hokusai", path=r["preflight"]["fs_stat"])   # hyogo checkout with committee_run
fs_stat each r["preflight"]["models"]
fs_upload(facility="hokusai", local_path=r["upload"]["local_path"], remote_path=r["upload"]["remote_path"])
render_job_script(facility="hokusai", spec=r["spec"])          # show it, ask
submit_job(facility="hokusai", spec=r["spec"])
... wait_for_jobs ...; read committee.log (fs_tail)
fs_download each r["download"]["fs_download"] item
mlip_select_frames(pool=r["then"]["mlip_select_frames"]["pool"],
                   scores=r["then"]["mlip_select_frames"]["scores"], ...)   # first without quotas
```

- The tool writes `run_pool.sh`, `predict.py` and copies of the pool;
  the walltime comes from frames × atoms × members on the round-3 basis
  (job 9965272). Pass `note=` for the header's provenance line.
- `run_pool.sh` is restartable: a resubmit skips files whose members all
  have predictions and redoes a failed one; the committee step runs only
  when every file succeeded.
- If `preflight.fs_stat` is missing, upload a hyogo checkout that has
  `hyogo/mace/committee_run.py` to `hyogo_src` first; the job also checks
  this before predicting and exits 3.
- `mlip_select_frames`' pool is the run folder's `pool/` copies, in the
  same order: scores.npy is in that order.

## Forcing frames into the pick

`mlip_select_frames` has no must-pick argument. Frames that must be
labelled whatever their score (events from `trajectory_monitor` such as a
proton transfer or a Zr–O opening, one placement frame per water count,
a collapse onset) go in their own extxyz (`export_frames`), with their own
config_type (`event`, `placement`). Label them beside the pick and pass
them to the next `mlip_select_frames` call as `exclude`, so the
committee pick does not take the same frame twice. Report them as a
separate line of the label table.

## Traps

- **Pool order.** Scores are in the order of the `pool` list given to the
  render tool. Pass the same list, same order, to `mlip_select_frames`.
- **Committee floor.** σ_F,max on the members' own training frames is the
  floor (~8–12 meV/Å for the UiO-66 rounds). `trust_lo` and
  `score_range` start there; frames below it are noise, not signal.
- **Held-out blocks.** Whole test runs or time blocks are held out
  (`holdout`), never picked frame by frame.
- **Water and small cells.** A 120-atom water cell's σ_F,max is a max
  over fewer atoms than a 456-atom cell's; compare strata, not raw values
  across cell sizes.
- **No real CP2K or MACE on the laptop.** Scoring runs on the cluster;
  the laptop sees only the four committee files.


