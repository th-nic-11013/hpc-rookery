---
name: hokusai-cp2k-rt-tddft
description: Run CP2K real-time TDDFT on HOKUSAI BigWaterfall2 (HBW2) for an isolated molecule or cluster - a delta kick for the absorption spectrum, a Gaussian laser pulse resonant with one excited state, or Ehrenfest dynamics - from the LR-TDDFT check through the input, restart legs across the wall-time limit, the leg join and run checks (missing kick, numerical blow-up), to the spectrum. Use whenever the user mentions RT-TDDFT, RTP, RT_PROPAGATION, EHRENFEST_DYN, delta kick / delta pulse, APPLY_DELTA_PULSE, an &EFIELD laser pulse, electron dynamics, an absorption spectrum from a dipole time series, the moments / dipole file of a CP2K run, joining RTP restart legs, or a dipole that "explodes" on HOKUSAI BigWaterfall2 (HBW2).
---

# CP2K real-time TDDFT on HOKUSAI BigWaterfall2 (HBW2)

Every rookery tool call uses `facility="hokusai"`. Show the user the key
settings and the job spec, state the cost, and wait for permission before
submitting.

## Contract

- **Reads:** `software_registry` and `benchmarks` through `launch_plan`.
- **Writes:** the run's `<project>-output-moments.dat`, `<project>-1.restart`
  and `<project>-RESTART.rtpwfn` per leg; locally `dipole.dat` and the spectrum.
- **Tools:** `cp2k_make_subsys`, `cp2k_make_rtp_input`, `cp2k_parse_rtp`
  (the hyogo server: structure, input, leg join and run checks);
  `dipole_spectrum` (yagura: the spectrum); `launch_plan`, `fs_upload`,
  `cp2k_check_input`, `submit_job`, `get_job_status`, `fs_tail`,
  `fs_download`, `cp2k_parse_output`.
- **Preconditions:** a CP2K build (`hokusai-cp2k-build`); a relaxed
  molecule (`hokusai-cp2k-geo-opt`, periodic NONE); for a pulse, the
  LR-TDDFT state to drive (section 2); the user's approval of each leg.
- **Done when:** the legs cover the planned time, `cp2k_parse_rtp`'s
  `check.flags` are empty, and the spectrum (kick) or post-pulse energy
  (pulse) is reported with its resolution and damping.

## 1. Decide what the run is for

| Goal | `mode` | Result |
|---|---|---|
| Absorption spectrum, all states at once | `kick` | S(E); one run per direction, x + y + z averaged for an isotropic spectrum |
| Drive one state, follow the electrons (charge transfer, H-bond response) | `pulse` | the dipole oscillating at that state's energy; the field in `applied_field` |
| Let the nuclei respond to the excited electrons | either, `ehrenfest=true` | EHRENFEST_DYN (mean field, no surface hopping) |

`RT_PROPAGATION` moves only the electrons; `EHRENFEST_DYN` moves both.

## 2. Before the RT run

1. Geometry: an optimised molecule centred with >= 5-6 Å of vacuum on each
   side: `cp2k_make_subsys(xyz_path=..., kinds=..., periodic="NONE")`.
   A periodic subsys is refused.
2. For `pulse`: a linear-response TDDFT single point (`&TDDFPT`, written by
   hand for now) with the same functional and basis. Take the target state's
   **energy** (`pulse.energy_ev`) and its **transition dipole direction**
   (`pulse.polarisation`). A pulse perpendicular to the transition dipole
   does nothing. Keep the pulse bandwidth (2.355 ħ/SIGMA) narrower than the
   gap to the neighbouring states.
3. Basis: TZV2P-MOLOPT handles valence π-π* states. Diffuse (aug-) bases
   reach Rydberg states but make the propagation stiffer and need a larger box.

## 3. Write the input

```text
cp2k_make_rtp_input(subsys=<cp2k_make_subsys' result>, mode="kick", kinds=<cp2k_kinds' result>,
                    project="mol_kick_z", kick={"direction": [0, 0, 1], "scale": 0.001},
                    timestep_fs=0.005, steps=8000, max_energy_ev=30)
cp2k_make_rtp_input(subsys=<...>, mode="pulse", kinds=<...>, project="mol_pulse",
                    pulse={"energy_ev": 3.834, "sigma_fs": 16.6, "intensity_wcm2": 1.7e10,
                           "polarisation": [1, 0, 0]},
                    timestep_fs=0.005, steps=35800)
```

What it enforces and why:
- **Kick mode always writes `APPLY_DELTA_PULSE .TRUE.`**:
  `DELTA_PULSE_DIRECTION` alone never kicks.
- **`eps_iter` <= 1e-7** (default 1e-9). Looser runs drift.
- **Time step**: <= 0.01 fs is the stable range seen so far, with >= 10 steps
  per period of `max_energy_ev` and of the pulse carrier (refused below that).
  The Nyquist energy is π ħ / dt: 0.005 fs → 414 eV. Core-level work needs ~0.001 fs.
- **Kick scale** <= 0.01 a.u. (linear response). Intensities above 1e13 W/cm²
  give a warning (strong field).
- Ground-state `eps_scf` 1e-7; isolated Poisson (WAVELET); `&MOMENTS` every step.
- Resolution = 2π ħ / T: 40 fs → 0.10 eV. Plan the total time from the
  resolution you need.

Parse-check before staging the run:
`cp2k_check_input(facility="hokusai", input_path="<run dir>/mol_kick_z.inp")`.
Stage the input, `subsys.inc`, the basis and potential files and (with D3)
`dftd3.dat` in `~/agent/work/cp2k-runs/<system>/rtp/<leg>/`.

## 4. Cost and submit

launch_plan has no RT run type yet. Plan the layout with
`launch_plan(facility="hokusai", code="cp2k", run_type="aimd_step", system={"label": "<system>", "atoms": <atoms>}, steps=<steps>)`
and treat its cost as an **order of magnitude only**. An RT step has no
forces (except with Ehrenfest), but each step runs 3-7 self-consistency
iterations of the propagator. Time 50-100 steps first: the step times are
in the `.out`. Then scale up and tell the user the core-hours per leg. For
reference, the PBI+H2O pulse run (27 atoms, 800 Ry, 20 Å box, 2 nodes)
needed four legs to reach 179 fs.

Submit `job_spec` unchanged, as in `hokusai-cp2k-aimd` section 3, with
`executable` `cp2k.psmp -i <project>.inp -o <project>.out`.

### On HOKUSAI BigWaterfall2 (HBW2)



## 5. Restart legs

Write the next leg with the same settings plus `restart=true`, and with
`steps` set to this leg's count. It reads `<project>-1.restart` and
`<project>-RESTART.rtpwfn` from the previous leg (copy both into the new
leg's folder), starts from `INITIAL_WFN RT_RESTART`, and **does not kick
again**. Keep each leg's moments file in its own folder.

A restart re-prints the steps after the last restart file (every
`restart_every` steps), and not bit-for-bit (~1e-4 D). **Never `cat` or
hand-trim the legs**: pbi_collab's hand-trimmed join kept one duplicated
step and lost two. `cp2k_parse_rtp` joins them by matching the re-printed rows.

## 6. Check and analyse

`fs_download` every leg's moments file and `.out`. `cp2k_parse_output` on
each `.out` (finished, wall-time stop). Then:

```text
cp2k_parse_rtp(moments_paths=["leg1/x-output-moments.dat", "leg2/x-output-moments.dat"],
               timestep_fs=0.005, mode="kick", out_dir="analysis")
dipole_spectrum(path="analysis/dipole.dat", mode="kick", kick_direction=[0, 0, 1],
                kick_scale=0.001, emin_ev=1, emax_ev=30, out_path="analysis/spectrum_z.dat")
dipole_spectrum(path="analysis/dipole.dat", mode="pulse", pulse_end_fs=<T0 + 3 SIGMA>,
                pulse_polarisation=[1, 0, 0])
```

| `cp2k_parse_rtp` says | meaning | do |
|---|---|---|
| `joins[].matched: false` | no re-printed rows found; appended end to end | check that leg's restart by hand |
| `rows` = STEPS + 1 | complete (row 0 is the ground state) | go on |
| `no_kick` | the dipole is still for the first 0.05 fs | the input had no `APPLY_DELTA_PULSE`: rerun |
| `unstable` | the response grows instead of decaying | tighten `eps_iter`, shorten `timestep_fs`, check the box: rerun |
| `non_finite` | the run blew up | as above |

Never transform a flagged run. `dipole_spectrum` reports S(E) = (2ω/π)·Im α
per eV with peaks (area ≈ oscillator strength along the kick) and a sum
rule that tends to the valence electron count. A negative sum means the
kick direction's sign is wrong. Report the damping and resolution with
every spectrum. In pulse mode, the post-pulse energy should match the
driven state within the resolution.

## Mistakes seen in real scripts (pbi_collab, 2023-25)

| Mistake | Effect | Right way |
|---|---|---|
| `DELTA_PULSE_DIRECTION` without `APPLY_DELTA_PULSE` | no kick; a "spectrum" of noise | `cp2k_make_rtp_input` writes it |
| EPS_ITER 1e-5, dt 0.025 fs, aug basis in a 9 Å box | the dipole grew to 30 D within 15 fs | 1e-9, 0.005 fs, 15 Å |
| FFT without subtracting μ(0) | a huge zero-frequency peak | `dipole_spectrum` |
| `Im(numpy.fft.fft)`, no ω factor | flipped sign, wrong intensities | e^{+iωt}, S = (2ω/π) Im α |
| `dt_fs / 41.34` for atomic units, no 2π | energies about 270× off | `dipole_spectrum` |
| ħ = 6.582 eV fs | energies 10× too high | 0.6582119569 eV fs |
| transforming x for a z kick | off-diagonal noise | the kick component |
| plotting beyond π ħ / dt | aliased artefacts | stop at Nyquist |
| hand-trimmed restart legs | duplicated and missing steps | `cp2k_parse_rtp` |
| a folder named `ehrenfest_md` holding an RT_PROPAGATION run | confusion | name runs by RUN_TYPE and mode |
