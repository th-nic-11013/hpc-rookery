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
  yet — hidden install H2; see the PROPOSAL for the test levels).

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
