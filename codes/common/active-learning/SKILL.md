---
name: {{SLUG}}-active-learning
description: Plan and run active learning of a machine-learned potential (MACE fine-tuned on DFT labels) for a MOF or another framework material on {{DISPLAY_NAME}} - what the model must cover, the start model and label recipe, error map, exploration MD, structural filter, committee and trust window, frame picks, labels, fine-tune, the held-out gate and when to stop. Says which stage skill does each step, what to decide with the user, and the traps met in the UiO-66 rounds. Use whenever the user wants to fine-tune or improve an MLIP for a MOF, start or plan an active-learning round, asks whether the model is good enough or where it fails, what to label next, or when to stop - even if they only say "make the model work for this MOF at high temperature".
---

# Active learning of an MLIP for a MOF on {{DISPLAY_NAME}}

This is the map. Each step is done by its own skill, which has the tool calls. This file says
**what to decide, in what order, and what goes wrong**. Every cluster tool call uses
`facility="{{SLUG}}"`. Every submit is shown to the user and needs their yes at that time; an
approval of the plan doesn't cover the submits, and the next round is always the user's call.

## Contract

- **Reads:** a relaxed framework (extxyz or CIF with its cell), a foundation model or the last
  round's model and its committee, the earlier rounds' labels and held-out sets, and the user's
  goal (what the model must simulate).
- **Writes:** one campaign folder in the project's notes (`notes/<campaign>/`, one `round<N>/`
  per round, each with a plan, a cost table and a summary against its "done when"), and one
  notebook entry per decision or result. Run folders on the cluster go under
  `~/agent/work/<campaign>/`.
- **Tools:** this map calls few tools itself; its stage skills carry the calls:
  `framework_check`, `trajectory_monitor`, `structure_to_extxyz`, `mlip_committee`,
  `mlip_select_frames`, `mlip_check_dataset`, `cp2k_make_labels`, `cp2k_make_e0s`,
  `mlip_compare`, `mace_train_verdict`, `mlip_event_verdict`, `launch_plan`, `submit_job`.
- **Done when:** the round's "done when" table is filled with numbers and a met/not met per
  row, the model to use is named with its sha256, and the next round (or stopping) is put
  to the user with its cost.

## 1. Settle with the user before any job

Ask; don't assume. Write the answers in the campaign plan.

| question | why it matters |
|---|---|
| **What must the model simulate?** Temperatures, pressures, guests and loadings, defects, cell size, the observables (onset T, collapse P, uptake, diffusion). | Sets the regions to sample and the held-out sets. A model is only trusted where it was tested. |
| **Start model.** A foundation model trained at the label's level of theory (MACE-MATPES-r²SCAN-0 for r²SCAN labels), or the last round's model. | Fine-tuning across functionals spends the labels on a theory shift. |
| **Label recipe.** Functional, D3 in the labels or added at run time, cutoff and basis, the cell (primitive is cheaper; check it against the larger cell once). | Every round uses one recipe. Mixed recipes break the E0s and the comparison. |
| **"Done when" per region.** A target force RMSE and energy error per held-out set, plus no regression on the earlier sets. | Set the targets against the label noise floor, measured once by a cutoff scan (UiO-66: ~26–37 meV/Å). Nothing below the floor can be measured. |
| **Budget and machines.** Core-hours for MD, labels and training, and which partition does each. | MD is usually the largest cost; see the step costs below. |

## 2. Round 0: the error map

- E0s at the label level of theory (`{{SLUG}}-mace-finetune` §2), once per element and recipe.
- Label a small set (20–40 frames) from short MD of the start model in each region, and score
  the start model on it (`{{SLUG}}-mace-eval`). This shows which regions need labels, and it
  becomes the first held-out set.
- Hold out **whole runs with their own seed**, never frames next to training picks. Keep the
  held-out files in one place and never copy them into a run's data (a held-out copy once
  sat readable inside a training run until kairo's leak guard learned to deny it).

## 3. One round

| step | stage skill | decide or check |
|---|---|---|
| 1. Explore: MLMD with the current model in the target regions | `{{SLUG}}-lammps-mlmd` | Run table (T, P, loading, seed, length). One run per job. A ramp finds a rough onset; holds pin it. |
| 2. Filter: hard frames out | `framework_check` (in `{{SLUG}}-lammps-mlmd` §5) | Geometry decides what DFT can label, not the committee. Broken linkers, overlaps and lost metal–O are never training data; proton transfers and metal–O openings are soft and worth learning. |
| 3. Score the pool with the committee | `{{SLUG}}-mace-eval` (predict per member), then `mlip_committee` | Compare with the last round's committee (`reference`): a much flatter committee picks nothing at a fixed window. |
| 4. Pick | `mlip_select_frames` (report first, then quotas) | Strata (region, T, loading) × volume bins, a σ window, FPS inside it, ≥ 0.5–1 ps spacing, one reject file per pool file, a few control frames. The user confirms the pick. |
| 5. Label | `{{SLUG}}-campaign` (many frames) or `{{SLUG}}-cp2k-single-point` | The recipe of §1, a round prefix on `config_type`, then `mlip_check_dataset`. Check every part converged, not only the job state. |
| 6. Fine-tune | `{{SLUG}}-mace-finetune` | Multihead replay keeps the foundation's knowledge. Train every member from the foundation, never from one member's checkpoint. Use `launch_plan`'s layout. |
| 7. Gate | `{{SLUG}}-mace-eval`, `mlip_compare`, `mace_train_verdict` | Trained enough first (min epochs, validation force still improving < 2.5 % over the last 10 epochs). Then the candidate against the baseline on every held-out set. A worse candidate is never used for MD. |
| 8. The observable | `{{SLUG}}-lammps-mlmd` | Rerun the science quantity (onset, collapse pressure, volume). Compare it with the seed scatter, not one seed. |

## 4. Rules that took a round to learn

- **Committee diversity.** Members that differ only in seed agree too well. On UiO-66 their σ
  underestimated the worst-atom error by 15–20×. Give each member its own train/valid split and
  replay subset; 4 members are enough to rank frames, not to give calibrated errors.
- **The trust window.** The loop default is σ_F,max 50–300 meV/Å (kairo `loop.PICK_DEFAULTS`).
  Set the upper bound from the pool itself: the low percentiles of σ on the hard-rejected frames,
  with a floor that keeps genuine transition frames. Frames above it are listed, not auto-picked.
- **An event in MD is tagged, not argued.** For an onset, collapse or crash, run
  `mlip_event_verdict` on the committee and a DFT spot check of the event frames:
  `model_failure` → the next round targets those frames; `physics` → refine the run (bigger box,
  longer, second method); `unconverged` → smaller timestep. An onset in frames above the
  committee's trust limit is not an answer.
- **Rushed fine-tunes look worse.** Three rounds of 30-epoch fine-tunes all came out worse than
  the baseline; under-trained is a training problem, not a data problem. Write the epochs next to
  every error.
- **Stop when the held-out sets sit at the label floor**, the observable is stable against seed
  scatter, and no new region is asked for. Further rounds there can't show a gain.
- **D3.** Labels without D3 plus D3 added at run time is consistent only if every round does the
  same, and the model was trained without it. `mlip_committee` refuses D3-included models scored
  against D3-free labels.

## 5. With kairo

The same round is kairo's loop: L4 MLMD → L5 analysis → L6 committee and pick → L1 labels →
L2 fine-tune → L3 eval (`python3 -m kairo.loop init --start-link L4 ...`). Each link is an
ordinary run with gates. The next round needs the human's `next-round`, and a worse candidate
needs `accept-eval`. In goal mode an `al_round` starts only on a `model_failure` verdict, and
before any candidate beat the baseline only with the human's `approve-al`.

## Step costs (UiO-66, 456 atoms, HOKUSAI-class CPU nodes, 112 cores per node)

| step | cost |
|---|---|
| MLMD, 50 ps (100,000 × 0.5 fs), one exclusive node | ~650 core-h (0.21 s/step); a GPU is ~7× faster when its queue allows |
| committee on ~1,000 frames | 20–40 core-h |
| r²SCAN labels | ~6 core-h per frame (round 3: 84 frames, ~530 core-h, 0 reruns) |
| fine-tune, 100 epochs, CPU, 56 bound threads | ~7.6 h per member (round 3) |

## Traps

- **COMPLETED is not converged.** A job can end COMPLETED with failed parts (unconverged atoms
  in an E0 job). Check each part's own output; `cp2k_make_e0s` and `mlip_check_dataset` do.
- **Unbound threads.** A hand-written CPU training spec with 112 unbound threads ran 6–7× slower
  and timed out at a tenth of the epochs. Take the layout from `launch_plan`; `submit_job` warns.
- **The float32 export.** Check every export against the model's own predictions before MD
  (`{{SLUG}}-lammps-mlmd` §1).
- **Missing tools.** A step done by a hand script is a tool gap: log it, and build the tool in
  its own repository unless the user allows one stopgap.

{{CODE_NOTES}}
