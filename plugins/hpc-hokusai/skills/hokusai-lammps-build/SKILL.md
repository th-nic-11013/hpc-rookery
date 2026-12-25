---
name: hokusai-lammps-build
description: Find, build, and test a LAMMPS that runs MACE on HOKUSAI BigWaterfall2 (HBW2) with the pair style the facility uses - pair_style metatomic (CPU, or GPU through `device cuda`) or pair_style mliap unified (KOKKOS CUDA + ML-IAP + embedded PYTHON, installed into the MACE environment) - and record the build. Use whenever the user wants LAMMPS with MACE / metatomic / ML-IAP / an MLIP installed, rebuilt, upgraded or checked on HOKUSAI BigWaterfall2 (HBW2), asks which LAMMPS builds exist there or which one the MLMD skill uses, or a LAMMPS job fails with "Unrecognized pair style 'metatomic'" or 'mliap', a missing libtorch / libmetatomic_torch / libmetatensor_torch / libcuda, an undefined torch symbol, or lmp_mpi not found.
---

# LAMMPS for MACE on HOKUSAI BigWaterfall2 (HBW2): find a build, or build one

## 0. Which pair style, which versions

`launch_plan(facility="hokusai", code="lammps", ...)` returns `pair_style`, the
facility's `LAMMPS_PAIR_STYLE` (`metatomic` here). The build must
have it; `lammps_check_build` checks exactly that (`pair_style_ok`).

| pair_style | LAMMPS | packages | torch side | MD line |
|---|---|---|---|---|
| `metatomic` | the metatensor/lammps fork, branch `metatomic` (`references/versions.md`: 4 Jul 2026 and 30 Sep 2026 verified) | ML-METATOMIC (+ KSPACE, OPENMP, MOLECULE, RIGID, MC, EXTRA-*; EXTRA-PAIR for D3) | libtorch of the MACE environment's torch (same major.minor) | `pair_style metatomic <model>.pt ... device cuda\|cpu` |
| `mliap` | stock LAMMPS, stable 22 Jul 2025 (update 1) verified | KOKKOS (CUDA, the GPU's `Kokkos_ARCH_*`, plus Serial), ML-IAP with `MLIAP_ENABLE_PYTHON=ON`, PYTHON (+ KSPACE, MOLECULE, MANYBODY, RIGID, EXTRA-FIX, EXTRA-COMPUTE) | the MACE environment itself: LAMMPS is installed into it (`CMAKE_INSTALL_PREFIX` = the env, `Python_EXECUTABLE` = its python), so the embedded Python imports its torch, mace and cupy (`hokusai-mace-install` §3a) | `pair_style mliap unified <model>-mliap_lammps.pt 0`, run with `-k on g 1 -sf kk -pk kokkos newton on neigh half` (`LAMMPS_RUN_ARGS`) |

The `metatomic` route is the rest of this file and `references/procedure.md`.
The `mliap` route, generic steps (the facility's notes at the end of this file
hold the site specifics: module names, the CUDA toolkit, the stub path):

1. Install the MACE environment first (`hokusai-mace-install`, pair style
   `mliap`) and verify its imports.
2. CMake from the LAMMPS source's `cmake/`: `BUILD_SHARED_LIBS=ON`,
   `CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON`, the C++ compiler
   `lib/kokkos/bin/nvcc_wrapper` (with `NVCC_WRAPPER_DEFAULT_COMPILER` a host
   g++ that the CUDA toolkit accepts), `PKG_KOKKOS=ON Kokkos_ENABLE_CUDA=ON
   Kokkos_ARCH_<GPU>=ON Kokkos_ENABLE_SERIAL=ON`, `FFT=KISS FFT_KOKKOS=KISS`,
   `PKG_ML-IAP=ON MLIAP_ENABLE_PYTHON=ON PKG_PYTHON=ON`. With MPI
   (`BUILD_MPI=ON LAMMPS_MACHINE=mpi`, binary `lmp_mpi`) for runs over more
   than one GPU; without it, `lmp`, one GPU per process.
3. A node without an NVIDIA driver (a login node) has no `libcuda.so.1`: link
   against the toolkit's stub with `-Wl,-rpath-link,<dir>` only, never into
   RPATH (compute nodes use the real driver). To run `lmp -h` there, put the
   stub directory on `LD_LIBRARY_PATH` in that shell only.
4. A pip torch wheel built with the old C++ ABI (`torch._C._GLIBCXX_USE_CXX11_ABI`
   False) can bind to the `std::` symbols liblammps exports and abort in
   `torch.jit.load` (`munmap_chunk: invalid pointer`): link liblammps with a
   linker version script that makes `std::*` and `__gnu_cxx::*` local.
5. Multi-rank KOKKOS ML-IAP over a non-CUDA-aware MPI (`gpu/aware off`) takes
   the host pair-comm path, which stock 22 Jul 2025 gets wrong for ML-IAP
   (segfault in MACE's `forward_exchange`): it needs the facility's patches
   to `pair_mliap_kokkos` and `comm_kokkos` (notes below). One rank per job
   does not.
6. `make install` (and `make install-python` for the serial build), then
   verify: `lmp -h` lists `KOKKOS package API: CUDA ...`, the packages KOKKOS,
   ML-IAP, PYTHON and pair style `mliap`; `python -c "import lammps, lammps.mliap"`.
   `lammps_check_build` and `lammps_smoke_build` do the login-node part.
7. Run time: the job's environment puts torch's own CUDA runtime before any
   system CUDA on `LD_LIBRARY_PATH` (an older system libcudart lacks symbols
   torch needs), sets `PYTHONFAULTHANDLER=1`, and loads no CUDA module the
   torch wheel does not match. The env script of the record does this.
8. Record it (§3): `variant.libs` `["KOKKOS", "ML-IAP", "PYTHON", ...]`,
   `exe_path` the installed `lmp` (or `lmp_mpi`), `variant.target` `gpu`.

## The metatomic route

Every tool call uses `facility="hokusai"`. Preview each command and job
spec and wait for the user's permission (`hokusai-remote-command`). A
build job spends the project's core time, so state its cost first.

This file is the entry point. The method is in two references:
- `references/procedure.md`: the build procedure, steps 0 to 9, for any
  release of the metatomic LAMMPS fork on any machine. **Read it in full
  before building.**
- `references/versions.md`: what differs between fork commits, torch and
  metatensor/metatomic releases, and the test references.

The facility's own values (compiler, MPI, CUDA toolkit for torch's CMake,
build sizes, failures seen there) are at the end of this file. Builds are
`software_registry` records, read and written through `hokusai-records`.
`hokusai-lammps-mlmd` takes the build to use from there.

## Contract

- **Reads:** `software_registry` (which LAMMPS builds exist, which is the
  default, which build of the MACE stack owns the torch they link).
- **Writes:** `software_registry`, one record per finished build (user
  scope: install paths are personal).
- **Tools:** `lammps_check_build`, `env_check` / `env_install` (Python
  packages of the export environment), `run_command_on_cluster` (read
  files, `git clone`, downloads), `fs_view`, `submit_job`,
  `get_job_status`, `fs_tail`, and `hokusai-records` locally.
- **Preconditions:** the user's go-ahead for each job, with its cost; a
  recorded MACE build (the torch that exports the models).
- **Done when:** `lammps_check_build` returns `ok`, the tests of procedure
  step 8 pass (melt reference, export check, LAMMPS = ASE on one
  structure), and the build is appended to `software_registry`; or the
  failure is reported with its log lines.

## 1. Look for an existing build first

```text
records_query(facility="hokusai", record_type="software_registry", filters={"code": "lammps"},
              fields=["build_id", "version", "variant.target", "variant.libs", "toolchain",
                      "install_path", "env_script", "test_status.level", "test_status.result",
                      "default", "removed"])
```

The record with `default: true` is the build `hokusai-lammps-mlmd` uses
when the user names none. Skip any record with `removed` set. For GPU
MLMD the record's `variant.target` is `gpu`; on this path that is often the
*same* binary as a CPU record (the model runs on the GPU through libtorch,
the rest of LAMMPS on CPU cores), recorded twice for its two uses.

A build is usable for a model only when its **libtorch is the torch that
exported the model's `.pt`** (same major.minor; `toolchain` names it).
A `.pt` from a newer torch may not load in an older libtorch.

Confirm it still works before relying on it:

```text
lammps_check_build(facility="hokusai", build_id="<build_id>")   # omit build_id for the default
```

`ok: true` means the env script exists, the record's binary runs with no
missing library, the version and every recorded package match and the
facility's pair style is there (metatomic; or mliap with KOKKOS, ML-IAP and
PYTHON). If a suitable build exists, stop here.

## 2. Build a new one (only when needed)

Before building, probe the machine and let `prep_plan` pick the route. `references/lessons.md` holds what real builds taught: read it too.

### Probe (`machine_probe`, read-only)

`machine_probe(facility="hokusai")`: no writes. The fields that matter here:
`toolchain.nvcc` (is a CUDA toolkit there?), `gpu_cuda` and `gpus` (the torch
build must match), `toolchain.cmake`, `toolchain.mpi`, `toolchain.fc`,
`toolchain.binutils`. The probe does not look inside a venv: read torch's
version from the environment that will hold the build.

### Plan (`prep_plan`), no install yet

```
prep_plan(facility="hokusai", code="lammps", machine=<the machine dict>)
```

Reads `hpc_codes/routes/lammps.yaml`, matches the first route whose `when`
holds, and returns a signed plan (`route`, `script`, `cores`, `time_s`,
`disk_mb`, `download_mb`, `why`, `blocked`, `signature`, `notice`). Show the
notice to the user. Only a package route (conda-forge) can then run through
`prep_install`, on their yes; a source build's plan is blocked.

Do **not** call `prep_install` yourself (D1: builds are the human's decision).

### The routes (`hpc_codes/routes/lammps.yaml`)

- `cmake-torch-from-venv` (source build): libtorch from the venv's `torch`, never
  a system libtorch, and `CUDAToolkit_ROOT` set. The script needs `CUDA_HOME`, the
  source at `$INSTALL/src/lammps` and an activated venv, and stops without them.
  It has not been run as written. Add `-mno-avx512fp16` only when the assembler is
  too old for the compiler (`no such instruction: vmovw`).
- `conda-forge-lammps-metatomic`: the fallback; it brings its own libtorch.

`prep_install` does not run builds yet: the user builds from the script and
`references/lessons.md`, in a job where the plan says `job`.

### When no route matches

If `prep_plan` returns `route: "hand"` with a `blocked` reason, say so to the
user and stop. There is no silent install path (D1).

Follow `references/procedure.md`. In short:

0. **Pick the torch.** The libtorch LAMMPS links must be the torch of the
   environment that exports the models (the recorded MACE build). Decide
   the route:
   - **source build** (the default): the metatensor/lammps fork, branch
     `metatomic`, against that environment's libtorch;
   - **conda-forge `lammps-metatomic`** (fast path, no compiling): only when
     its libtorch has the same major.minor as the export torch and its CUDA
     build includes this machine's GPU architecture. It brings its own
     torch, so otherwise the models would have to be exported in that
     environment instead.
1. **Python side** of the export environment: `metatensor-torch`,
   `metatomic-torch`, `metatrain` (its `experimental.mace` exports MACE),
   `metatomic-ase`, `vesin` at versions that accept this torch, installed
   only through `env_check` → the user's yes → `env_install`. Then check
   that `import metatensor.torch` works: a wheel built for another C++ ABI
   of the same torch fails to load (procedure step 3).
2. **Source:** `git clone --branch metatomic` into a new folder; record the
   commit.
3. **CMake line:** `-S cmake`, C++20, `PKG_ML-METATOMIC=ON` with
   `DOWNLOAD_METATENSOR=OFF DOWNLOAD_METATOMIC=OFF` and the cmake prefixes
   of torch, metatensor, metatensor.torch and metatomic.torch from the
   export environment; KSPACE (`FFT=KISS`), OPENMP, MOLECULE, RIGID, MC,
   EXTRA-FIX/COMPUTE/DUMP/PAIR (D3 is `pair_style dispersion/d3` in
   EXTRA-PAIR); PLUMED optional (its own metatomic-enabled build first);
   `CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON`. No Kokkos, no GPU package:
   the GPU is used through `pair_style metatomic ... device cuda`.
   A CUDA torch needs a CUDA toolkit for its CMake config (nvcc, cudart,
   nvrtc headers), not for compiling LAMMPS.
4. **Build job:** 1 node, 14 cores,
   `-j 14`, `01:00:00`, no GPU.
5. **Tests (step 8):** `lmp_mpi -h` and `ldd`; the melt example against
   its reference log; export the foundation model and check it; LAMMPS
   vs ASE on one structure, on the device the build is for; a short NVE
   for drift.
6. **Record it** (step 3 below).

Job spec for `submit_job` (the script runs as a plain bash script):

```json
{
  "name": "lammps-metatomic-build",
  "directory": "<absolute path of the new build folder>",
  "executable": "bash build_lammps_metatomic.sh",
  "resources": {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 14},
  "attributes": {"queue_name": "mpc", "duration": "01:00:00"}
}
```

`bash -n` the script before submitting.

## 3. Record the build

`records_from_build` writes the record from the build's log tail and its `lammps_check_build` result (exe_path from the check, never a fixed `bin/lmp_mpi`; target required).

Append one `software_registry` record through `hokusai-records`:
- `build_id` `lammps-<version>-metatomic[-d3]-mpi-<cpu|gpu>-gcc`, where
  `<version>` is `LAMMPS_VERSION` of `src/version.h` without spaces in
  lower case (e.g. `30sep2026`);
- `variant.target` `gpu` when it is meant for `device cuda`, and
  `variant.libs` the LAMMPS packages that matter (ML-METATOMIC, KSPACE,
  OPENMP, EXTRA-PAIR, PLUMED, MC…): `lammps_check_build` compares them
  with `lmp_mpi -h`;
- `toolchain`: compiler, MPI, the libtorch (torch version, CUDA, which
  recorded MACE build it comes from), metatensor-torch/metatomic-torch
  versions, the fork commit;
- `install_path` (it holds `bin/lmp_mpi`), `env_script`, `build_system`
  `cmake`, `test_status` with the highest test and the job IDs;
- `default: false` unless no LAMMPS build is recorded yet. Moving the
  default means editing the old record: say so and leave it to the user.

Then put what was learned where it belongs: a fork/torch/metatensor fact
in `references/versions.md`, a site fact in this facility's notes, a wrong
step fixed in `references/procedure.md`. Tell the user, so it reaches the
repo.

**The model table.** `hokusai-lammps-mlmd` expects each foundation model
of the MACE pack's `MACE_MODELS` to carry `lammps: {<precision>: <.pt>}`,
the exported file. Exporting a foundation model with the new build gives
that file; adding it to the facility's `MACE_MODELS` is a facility-file
edit the user (or the facility's maintainer) makes.

## Running any build

```bash
source <env_script>
<MPI launcher> lmp_mpi -in in.lmp            # pair_style metatomic model.pt device cuda (GPU) or device cpu
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.lmp   # pair_style mliap unified, one GPU
```

The switches a build needs on every run are the pack's `LAMMPS_RUN_ARGS`;
`launch_plan` puts them in `job_spec.arguments`.

Layouts and job specs come from `launch_plan(facility="hokusai", code="lammps", ...)`
(`hokusai-lammps-mlmd`).

### On HOKUSAI BigWaterfall2 (HBW2)

- **Builds so far** (software_registry): `lammps-4jul2026-metatomic-mpi-cpu-gcc`
  and `...-d3-mpi-cpu-gcc` (fork @ e0596a5, `gcc/13.2.0` + `openmpi/4.1.6`),
  linked against the torch 2.14.1+cu132 of the MLIP venv
  (`~/software/mlip/2026.10/mlip_env.sh`); the GPU record
  `...-d3-mpi-gpu-gcc` is the same `lmp_mpi` used with `device cuda` on
  `gpu_i` (H100). The build script of the D3 build is
  `~/agent/work/mlmd-uio66/a0-build-d3/build_lammps_cpu_d3.sh`: start a new
  build from it.
- **CUDA toolkit for torch's CMake:** CUDA 13.2 installed in home
  (`CUDAToolkit_ROOT`), because the venv's torch is a CUDA build.
- **Site flags:** `-mno-avx512fp16` (binutils 2.30 on the nodes), as for
  CP2K.
- **PLUMED:** `plumed-2.10.1-metatomic-cpu-gcc`, linked shared
  (`PKG_PLUMED=ON`, `PLUMED_KERNEL` set by `mlip_env.sh`).
- **Cost:** the D3 build took 7.5 min on 14 cores.
- `mlip_env.sh` puts `lammps-cpu/bin` on PATH: call other builds by their
  full path.
