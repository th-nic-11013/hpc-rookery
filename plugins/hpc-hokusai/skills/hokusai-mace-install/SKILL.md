---
name: hokusai-mace-install
description: Install or rebuild a MACE training/serving environment on HOKUSAI BigWaterfall2 (HBW2) - uv venv or conda, torch matched to the probe's arch and CUDA, fpsample required, cueq optional - and record the env as a build so the run skills can find it. Use whenever the user wants MACE installed, a new mace-torch/torch environment, a CUDA mismatch fixed (import torch fails, "no kernel image", fpsample missing so selection silently degraded), or wants to know which MACE envs exist on HOKUSAI BigWaterfall2 (HBW2).
---

# MACE on HOKUSAI BigWaterfall2 (HBW2): make or find the environment

Every tool call uses `facility="hokusai"`. Same method as `hokusai-cp2k-build`
and `hokusai-lammps-build`: probe → plan → the user's yes → install → check →
record. The environment is a build record like any other (the verlet lesson:
`mace-basic` conda env was recorded in `software_registry` and everyone found it
again from there).

## 1. Probe (read-only)

`machine_probe(facility="hokusai")`: `arch` (aarch64 or x86_64), `gpu_cuda` and
`gpus[].driver` (the torch CUDA build), `toolchain.uv`, `toolchain.conda.path`,
`disk_free_mb`. `references/lessons.md`: what real installs taught; read it first.

## 2. Plan

```
prep_plan(facility="hokusai", code="mace", machine=<the machine dict>)
```

Route table `hpc_codes/routes/mace.yaml`:
- `uv-torch-by-cuda-and-arch` (aarch64, uv on PATH): the DGX Spark route
  (uv venv, fpsample required).
- `uv-torch-x86` (x86_64, uv on PATH): the normal route.
- `conda-mace-gpu` (conda present, x86_64): the leapfrog/verlet `mace-basic`
  pattern (conda env named `mace-gpu`).
- fallback `hand` with `blocked` when neither uv nor conda is on PATH
  (the DGX Spark lesson: `uv` must be installed first, in `~/.local/bin`; no
  sudo needed).

These are package routes, so `prep_install` can run the plan, once, on the user's
yes. Do **not** call it without that yes (D1).

## 3. Route requirements that must not regress

- **fpsample is required**, not optional: without it MACE silently falls back
  to random selection (HOKUSAI lesson). The plan shows it inside the install
  command; never leave it out.
- Torch must match the arch and the probe's CUDA. **The route scripts do not
  choose it**: they install the default `torch` wheel. Check
  `torch.cuda.is_available` after the install, and when the default is wrong,
  say so and leave the CUDA index to the user.
- cueq stays optional (a metatomic/cueq overlay venv is not in the registry
  yet — hidden install H2).

## 3a. The versions this facility needs (per pair style)

`launch_plan(facility="hokusai", code="mace", ...)` returns `pair_style`: how
the fine-tuned model will run in this facility's LAMMPS (the lammps pack's
`LAMMPS_PAIR_STYLE`). The MACE environment must match it, because the model is
exported from it:

| pair_style | the MACE environment must have | export step |
|---|---|---|
| `metatomic` | mace-torch 0.3.14 (0.3.15 needs `mtt_mace_compat.py`), the torch LAMMPS links, metatensor-torch / metatomic-torch / metatrain / metatomic-ase at the versions the `hokusai-lammps-build` skill lists for that torch (its versions reference) | `mtt` 0-epoch export to a metatomic `.pt` |
| `mliap` | mace-torch ≥ 0.3.16 (models with `mace.modules.gate` need it; it ships `mace.calculators.lammps_mliap_mace`), `cupy` for the CUDA major of torch (`cupy-cuda11x` / `cupy-cuda12x`), `cython`, the torch LAMMPS's embedded Python imports. LAMMPS is installed **into this same environment** (`hokusai-lammps-build`) | `<model>-mliap_lammps.pt`, built from the fine-tuned head |

Verified `mliap` stack (2026-10, V100, NVIDIA driver 470): Python 3.10, torch
2.6.0+cu118, numpy 2.2.6, e3nn 0.4.4, matscipy 1.2.0, mace-torch 0.3.16,
cupy-cuda11x 13.6.0, cython 3.3.0. Install mace-torch with a pip constraints
file that pins the working torch, numpy, e3nn and matscipy, so pip upgrades
nothing under it; ask for binary wheels (`--prefer-binary`) on an old glibc.
Back the environment up first (`pip freeze`, `conda list --explicit`).

Verify before recording:

```bash
python -c "import torch, mace, cupy, cython, mace.modules.gate; from mace.calculators import lammps_mliap_mace; print(torch.__version__, mace.__version__, cupy.__version__)"   # mliap
python -c "import torch, mace, metatensor.torch, metatomic.torch; print(torch.__version__, mace.__version__)"            # metatomic
```

Where a login node has the internet and compute nodes do not, install and
download models on the login node.

## 4. Check

`mace_check_build(facility="hokusai")` must report `ok: true`: the venv's
Python imports `mace`, torch, and fpsample; the foundation models are on
disk and their sha256 matches the registry record. The check reads the venv
path from the record (no hard-wired `bin/...`) — the same rule as
`lammps_check_build` and `cp2k_check_build` after the fix.

## 5. Record

One `software_registry` record with `code: "mace"`, `variant.exe` recording the
env path, `test_status.level: "import"` (what `mace_smoke_build` earns). Anything later (mace-ft training,
mace-eval) reads the record, not a path from this skill.

## On HOKUSAI BigWaterfall2 (HBW2)

- **Pair style:** `metatomic` (`LAMMPS_PAIR_STYLE`): the MACE environment
  exports metatomic `.pt` files for `lammps-4jul2026-metatomic-*`.
- **The MLIP venv** `~/software/mlip/2026.10` (`mlip_env.sh`): torch
  2.14.1+cu132, mace-torch 0.3.14, metatensor-torch 0.10.7, metatomic-torch
  0.1.19, metatrain 2026.4.1, metatomic-ase 0.1.4. Wheels load as they are
  (the `hokusai-lammps-build` versions reference).
