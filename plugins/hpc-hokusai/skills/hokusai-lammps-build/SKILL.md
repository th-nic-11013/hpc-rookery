---
name: hokusai-lammps-build
description: Find, build or conda-install LAMMPS with the metatomic (ML-IAP) package for MLMD on HOKUSAI BigWaterfall2 (HBW2), run its checks and record the build. Use whenever the user wants LAMMPS-metatomic, a new MLMD binary, a rebuild after a torch or CUDA change, or asks which LAMMPS builds exist on HOKUSAI BigWaterfall2 (HBW2).
---

# LAMMPS (metatomic/ML-IAP) on HOKUSAI BigWaterfall2 (HBW2): find a build, or make one

Every tool call uses `facility="hokusai"`. Same method as `hokusai-cp2k-build`:
probe → plan → the user's yes → build → check → record. The user's yes is
required before each job or install; state the cost first.

`references/routes.md`: the available routes and how the machine `machine` facts
of `machine_probe` select one (that file is data-driven matches plugged into
`prep_plan`; do not guess the facility). `references/lessons.md`: the lessons
from real builds, per route.

## 1. Probe (read-only)

`machine_probe(facility="hokusai")` — the hardware, toolchain and CUDA facts,
no writes. The key fields for this code:
`torch` (from the environment that will hold the build), `nvcc` (whether a CUDA
toolkit is present), `cuda` (the driver's CUDA version — choose the torch build
from this), `tools.cmake`, `tools.compiler`.

## 2. Plan (`prep_plan`) — no install yet

```
prep_plan(facility="hokusai", code="lammps", machine=<the machine dict>)
```

Reads `hpc_codes/routes/lammps.yaml`, matches the first route whose `when`
holds, and returns a signed plan (`route`, `script`, `cores`, `time_s`,
`disk_mb`, `download_mb`, `why`, `blocked`, `signature`, `notice`). Show the
notice to the user and stop until they say yes to `prep_install` with that plan.

Do **not** call `prep_install` yourself (D1: builds are the human's decision).

## 3. The three known routes (as data — never hard-code the facility)

### `cmake-torch-from-venv` (source build)

- libtorch comes from the installed `torch` Python package
  (`torch.utils.cmake_prefix_path`), not from a system libtorch. This is the
  HOKUSAI lesson.
- `CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON` and `CUDAToolkit_ROOT` must be set
  (the second is what the HOKUSAI tutorial missed and it failed at link time).
- `-mno-avx512fp16` is only for old binutils (≤ 2.38, HOKUSAI's toolchain-era
  problem). Add it **only** when the probe's binutils is old; do not add it
  unconditionally (verlet's binutils 2.38, DGX Spark's 2.42 do not need it on
  modern x86_64 — this is why it goes in the route table as a when-clause,
  not in the procedure).
- `pair_style metatomic` for the check; the GPU binary still runs `device cuda`
  on H100-class hardware without Kokkos (the HOKUSAI CPU build runs on GPU).

### `conda-forge-lammps-metatomic` (fallback)

conda-forge ships `lammps-metatomic`; this is the only route when there is no
Fortran compiler or no MPI (the verlet lesson: the conda package was the working
fallback after the CMake build hit the CUDA toolkit wall).

### `toolchain-script`

Not a route for LAMMPS (there is no CP2K-style toolchain script); it is in the
table only if a facility provides its own build script (e.g. fugaku-build).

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
`test_status` (level from the proposed widened levels, see the PROPOSAL
commit — do not invent a new shape). The record is the only way later steps
find the binary.

## 6. When nothing matches: blocked by hand

If `prep_plan` returns `route: "hand"` with a `blocked` reason, say so to the
user and stop. There is no silent install path (D1).
