---
name: {{SLUG}}-water-loading
description: Plan and run the whole "water in a MOF" workflow on {{DISPLAY_NAME}} - from how much water a rigid framework takes up (GCMC branches, then TMMC for the true step) to water-loaded frames for an MLIP (primitive cell, fixed-N placement, a thin-cell check, MLMD sampling, committee selection, DFT labels). Says which stage skill does each step, what to decide at each one, and the traps met in the UiO-66 water campaign. Use whenever the user wants water (or another guest) loaded into a MOF or zeolite for simulation, asks "how do I get water into the pores", "how much water at this humidity", wants water-loaded training frames or a water round of active learning, or asks where such a campaign stands - even if they only say "teach the model about water in UiO-66".
---

# Water loading into a MOF on {{DISPLAY_NAME}}

This is the map. Each step is done by its own skill, which has the tool
calls; this file says **what order, what to decide, and what goes wrong**.
Every cluster tool call uses `facility="{{SLUG}}"`. Every submit is
shown to the user and needs their yes at that time. An approval of the
plan doesn't cover the submits.

## Contract

- **Reads:** a relaxed, ordered framework (extxyz or CIF with its cell) and
  its partial charges (REPEAT/RESP from DFT); the goal: an uptake curve,
  loaded frames for MD, or labelled frames for an MLIP.
- **Writes:** one campaign folder in the project's notes
  (`notes/<campaign>/`, e.g. `notes/gcmc-uio66-water/`), with a `results/`
  folder, a written plan with a cost table, and one notebook entry per
  decision or result. Run folders on the cluster go under `~/agent/work/<campaign>/`.
- **Tools:** this map calls few tools itself; its stage skills carry the
  calls: `structure_cell_transform`, `structure_check`, `framework_check`,
  `trajectory_monitor`, `raspa_parse_output`, `mlip_select_frames`,
  `mlip_committee`, `mlip_check_dataset`, `cp2k_make_labels`,
  `cp2k_collect_labels`, `labels_compare`, `submit_job`.
- **Preconditions:** the stage skills' own preconditions; the user's yes
  at the time of each submit, and for any structure edit or production run.
- **Done when:** the stage the user asked for is reported with its numbers
  and checks, every tool gap met on the way is logged, and the next step's
  cost is put to the user.

## 1. The two questions

| question | answer comes from | stage skills |
|---|---|---|
| A. How much water, at which humidity? | GCMC, then TMMC | `{{SLUG}}-raspa-gcmc`, `{{SLUG}}-raspa-tmmc` |
| B. Frames with water inside, for MD / MLIP labels | fixed-N placement → MLMD → selection → DFT | `{{SLUG}}-structure-making`, `{{SLUG}}-raspa-placement`, `{{SLUG}}-lammps-mlmd`, `{{SLUG}}-cp2k-single-point` / `{{SLUG}}-campaign` |

Question B uses the answer to A only to choose loadings, so it can start
once A gives the full-pore loading.

## 2. A. Uptake: GCMC, then TMMC

1. **Setup** (`{{SLUG}}-raspa-gcmc`): rigid framework, TIP4P/2005 water,
   UFF LJ for the framework, DFT charges symmetrised per atom type, Ewald,
   cutoff 12 Å, so the box is replicated until every perpendicular width ≥ 24 Å.
2. **Pressure axis: say which P0.** The usual choice is P/P0 with the
   experimental P0 (3169 Pa at 298 K). TIP4P/2005's own saturation pressure
   is lower (~700–1050 Pa in the literature), so the model's "100 % RH" sits
   higher on that axis. Quote both scales when you compare with experiment.
   Computing the model's own P0 with a CFCMC Widom test did not converge in
   a few days. Use the literature value; don't spend core-hours on it.
3. **Run both branches.** Adsorption from empty and desorption from a
   filled restart. Water in a hydrophobic or weakly hydrophilic pore shows wide
   hysteresis. In UiO-66 the empty branch stayed at ≤ 3 per cell up to P/P0 = 1,
   while the filled branch held ~115–125 per cell down to 0.05. **Neither branch
   is the equilibrium curve.** Never quote one as "the isotherm".
4. **Quote absolute loading.** RASPA3 can take the Peng-Robinson liquid
   root for water (`raspa_parse_output` warns). The excess loading is
   then wrong; the absolute loading is fine.
5. **TMMC for the true step** (`{{SLUG}}-raspa-tmmc`): overlapping N windows,
   CBMC swap only, stitched ln Π(N), equal-area coexistence. Read that skill's
   RASPA3 3.0.30 traps before writing windows: start-N bounds aren't checked,
   the matrix can't be rezeroed, the bias updates only every 1e6 steps, and the
   stats file's lnpi column is stale. Windows of ≤ 10 molecules converge; the
   high-N windows (near full) are the slow ones. Report what didn't converge.
   UiO-66 result: dry below P/P0(exp) ≈ 0.30, full above ≈ 0.32 at 116–120 per
   conventional cell; barrier 124–144 kT. Only N ≈ 0 and N ≈ full are equilibrium states.

## 3. B. Water-loaded frames for an MLIP

Write the plan with a cost table first (step costs below), and get the
user's decisions on: tool gaps (build first, or not), the model for MD,
MD length, the thin-cell check, D3 in the labels.

1. **Smallest cell** (`{{SLUG}}-structure-making`; yagura
   `structure_cell_transform`, `operation="primitive"`). An fcc MOF's
   primitive cell is a quarter of the conventional one (UiO-66: 456 → 114
   atoms, widths 12.0 Å). Labels then cost about 3–4× less per frame.
   Keep `to_input_supercell_matrix`: the thin-cell check needs it.
2. **Why not cut frames from the GCMC?** GCMC restarts are in the big
   replicated box, and their waters aren't periodic in the primitive cell.
   TMMC leaves only statistics (its configurations are in a binary file
   with no reader). So place water fresh, at fixed N.
3. **Fixed-N placement** (`{{SLUG}}-raspa-placement`): NVT-MC with
   `placement_only=True`, cutoff 6 Å (half the 12 Å width), the same force
   field and charges as the GCMC, 3 seeds per N. Choose N from A: a few
   points from near-empty to full, weighted towards the equilibrium states
   (UiO-66 primitive cell: N = 2, 8, 15, 23, 30; 30 ≈ full). It costs about
   1 core-h for 15 runs. Checks: N constant, `O_H_A` 0.9572,
   `min_guest_framework_A` > 1.6 Å (1.96–2.92 Å seen, i.e. hydrogen
   bonds), `structure_check` ok.
   Near-zero reinsertion acceptance at N ≥ 8 is normal in a dense pore;
   translation and rotation do the mixing.
4. **Thin-cell check before any batch of labels.** Γ-only DFT in a 12 Å cell
   can differ from the 20 Å cell the earlier labels used. Tile one full-water
   frame back to the conventional cell (`structure_cell_transform`,
   `operation="supercell"`, the matrix from step 1), label both with the
   batch settings (`cp2k_make_label_batch`, `cp2k_pack_jobs`, `submit_job`,
   `cp2k_collect_labels`, `cp2k_make_labels`), and compare energy per atom,
   per-atom forces (each conventional atom mapped to its primitive image) and
   stress. Pass if the force difference is below the label noise floor.
   UiO-66, 30 waters: dE −0.24 meV/atom, force RMS 18 meV/Å (floor ~37),
   stress ≤ 1 MPa, ~20 core-h. Almost all of the difference was on O while
   H agreed to 0.3 meV/Å, so it is most likely grid (egg-box) noise, not
   the small cell. `labels_compare` can't pair a frame with its supercell
   (gap G-D); until it can, a short mapping script in the campaign folder
   does it (`notes/gcmc-uio66-water/frames/gamma-check/compare_gamma.py`).
5. **Sampling MD** (`{{SLUG}}-lammps-mlmd`): the latest fine-tuned MACE
   through LAMMPS-metatomic, D3 added at MD time, NPT with a triclinic
   barostat (the cell responds to the water, and the dump carries time and
   volume for the selection). Use 300 K and a hotter run (450 K). Avoid the
   temperatures where the dry framework already breaks (UiO-66: Zr–O opened
   at 600 K); with water present they mix in hydrolysis. No minimise mode
   yet (gap G-C): start with 1 ps NVT at 50 K. Benchmark one run before the
   batch: MD is ~80 % of the plan's cost. Expect the model to extrapolate on
   water; the frames where it breaks are the ones the committee should pick.
   Check every run with `framework_check` / `trajectory_monitor` (Zr–O
   openings, proton transfer to µ3-O, water O–H > 1.2 Å).
6. **Pick frames** (hyogo `mlip_committee`, `mlip_select_frames`): committee
   σ_F per frame, strata = config_type (N and T), score range from the
   committee's floor, farthest-point sampling, ≥ 0.5 ps spacing, a held-out
   test block per 300 K run. Add one placement frame per N.
7. **Labels** (`{{SLUG}}-cp2k-single-point` / `{{SLUG}}-campaign`): the same
   DFT settings as the model's earlier rounds (here r²SCAN, no D3, 1000/60
   Ry, UZH SCAN-GTH), with a round prefix on config_type (`W1-`). Then
   `mlip_check_dataset`. Without D3 the labels under-bind water–linker
   dispersion; that is consistent only if the model adds D3 at run time,
   as in earlier rounds.

## 4. C. Monte Carlo with the fine-tuned model: what runs here

RASPA is classical: the loading in A and the placements in B come from the
force field, and the fine-tuned MACE model enters at the MD step (B5). That
chain is the supported "MC with the MLIP" route. Two checks tie them together:

- **Is the model on its ground?** Score the placement frames (B3) with the
  committee (`{{SLUG}}-mace-eval` per member, then `mlip_committee`) before
  the MD. A high σ_F at some N says the MD there will extrapolate; those N
  are the label priority, not a reason to drop them.
- **Does MACE agree with the classical loading?** Compare the energy per
  added water across N from the model (the committee's mean energies of the
  placed frames) with the classical energies in the placement output
  (`raspa_parse_output`). The same trend says the classical loading is a fair
  start; a different sign or a large slope difference goes to the user
  before any labels. This is a check, not a MACE isotherm.

True MACE-driven GCMC (insertions and deletions scored by the model) needs a
LAMMPS with the MC package (`fix gcmc full_energy`, `fix widom`):
`lammps_check_build` lists the build's packages, and HOKUSAI's builds have no
MC. A rebuild is an install (the user's decision), and every trial move costs
one full model call (~0.03 s on an H100 for 456 atoms, ~10× more on a CPU
node), so a converged point is GPU-hours, plus the water chemical potential
from the same model. Put that cost to the user before proposing it.

### Step costs (UiO-66, HOKUSAI-class nodes, 112 cores per node)

| step | core-h |
|---|---|
| primitive cell + 15 placements | ~1 |
| thin-cell check (204 + 816 atoms, r²SCAN) | ~20 (175 s + 459 s wall) |
| MD 10 × 5 ps, 204 atoms, MACE | ~320 (benchmark first) |
| committee on ~1000 frames | 20–40 |
| ~49 labels, 204 atoms | 50–100 |

## Traps

- **Hysteresis is not uptake.** GCMC branches are metastable; only TMMC (or
  another free-energy method) places the step.
- **Which P0.** Say it on every axis.
- **The cutoff and the cell.** In a 12 Å cell, 12 Å GCMC settings are
  refused (correctly). Placement may drop to 6 Å; never quote those
  energies next to GCMC energies.
- **Download pattern.** `fs_compress`'s `match_pattern` is an extended
  regex. The `\|` alternation some recipes print matches nothing. Use
  `.*/(f[0-9]+/label\.out|pack-[0-9]+\.log)`.
- **Missing tools.** Each missing step (primitive cell, placement,
  minimise, comparison across cells) is a tool gap: log it, and build the
  tool in its own repository rather than a hand script, unless the user
  allows one stopgap.

{{CODE_NOTES}}
