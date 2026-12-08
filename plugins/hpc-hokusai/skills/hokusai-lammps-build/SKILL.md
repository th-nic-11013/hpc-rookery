---
name: hokusai-lammps-build
description: Find, build or conda-install LAMMPS with the metatomic (ML-IAP) package for MLMD on HOKUSAI BigWaterfall2 (HBW2), run its checks and record the build. Use whenever the user wants LAMMPS-metatomic, a new MLMD binary, a rebuild after a torch or CUDA change, or asks which LAMMPS builds exist on HOKUSAI BigWaterfall2 (HBW2).
---

# LAMMPS (metatomic/ML-IAP) on HOKUSAI BigWaterfall2 (HBW2): find a build, or make one

Every tool call uses `facility="hokusai"`. Same method as `hokusai-cp2k-build`:
probe → plan → the user's yes → build → check → record. The user's yes is
required before each job or install; state the cost first.

The routes are data (`hpc_codes/routes/lammps.yaml`) that `prep_plan` matches
against `machine_probe`'s facts. `references/lessons.md` holds what real builds
taught: **read it before building.**

## 1. Probe (read-only)

`machine_probe(facility="hokusai")`: no writes. The fields that matter here:
`toolchain.nvcc` (is a CUDA toolkit there?), `gpu_cuda` and `gpus` (the torch
build must match), `toolchain.cmake`, `toolchain.mpi`, `toolchain.fc`,
`toolchain.binutils`. The probe does not look inside a venv: read torch's
version from the environment that will hold the build.

## 2. Plan (`prep_plan`) — no install yet

```
prep_plan(facility="hokusai", code="lammps", machine=<the machine dict>)
```

Reads `hpc_codes/routes/lammps.yaml`, matches the first route whose `when`
holds, and returns a signed plan (`route`, `script`, `cores`, `time_s`,
`disk_mb`, `download_mb`, `why`, `blocked`, `signature`, `notice`). Show the
notice to the user. Only a package route (conda-forge) can then run through
`prep_install`, on their yes; a source build's plan is blocked.

Do **not** call `prep_install` yourself (D1: builds are the human's decision).

## 3. The routes

- `cmake-torch-from-venv` (source build): libtorch from the venv's `torch`, never
  a system libtorch, and `CUDAToolkit_ROOT` set. The script needs `CUDA_HOME`, the
  source at `$INSTALL/src/lammps` and an activated venv, and stops without them.
  It has not been run as written. Add `-mno-avx512fp16` only when the assembler is
  too old for the compiler (`no such instruction: vmovw`).
- `conda-forge-lammps-metatomic`: the fallback; it brings its own libtorch.

`prep_install` does not run builds yet: the user builds from the script and
`references/lessons.md`, in a job where the plan says `job`.

## 4. Check (`lammps_check_build`)

```
lammps_check_build(facility="hokusai")
```

must return `ok: true` before anything else. It reads the binary path from the
software_registry record, **not** a fixed `bin/lmp_mpi` (verlet taught us that
hard-wired paths break as soon as the install prefix or the binary name
differs). `build_check.py` already does this — the rule for any new check: read
the binary from the record.

## 5. Record

Append to `software_registry` (the `hokusai-records` skill) when the check
passes: `build_id`, `facility`, `code` (="lammps"), `version`, `variant`
(exe, target, libs, package list), `toolchain`, `install_path`, `env_script`,
`test_status` (the highest test that ran: `lammps_smoke_build` earns `smoke`;
`records_from_build` writes the record). The record is the only way later steps
find the binary.

## 6. When nothing matches: blocked by hand

If `prep_plan` returns `route: "hand"` with a `blocked` reason, say so to the
user and stop. There is no silent install path (D1).
