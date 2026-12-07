# Building LAMMPS with pair_style metatomic (any version)

A procedure for building LAMMPS with the ML-METATOMIC package (metatomic
models: MACE exported through metatrain, and any other metatomic `.pt`)
on a cluster or workstation, for CPU MD and for GPU MD through
`pair_style metatomic <model.pt> device cuda`. Follow the steps in order.

Read alongside it:
- the facility notes at the end of `SKILL.md`: compiler, MPI, the CUDA
  toolkit torch's CMake uses, build size, failures seen on this site;
- `versions.md`: what is known about fork commits, torch and
  metatensor/metatomic releases, and the test references.

**Why a procedure.** ML-METATOMIC ties three version lines together: the
LAMMPS fork, the metatensor/metatomic C++ libraries and libtorch, and the
torch that exports the models must agree with all of them. A command
copied from an older build silently picks other versions. This file fixes
only the method; read versions from the tree and from the package index.

History: HOKUSAI (2026-10/11): fork @ e0596a5 ("4 Jul 2026") against the
torch 2.14.1+cu132 of the MLIP venv, CPU, then +EXTRA-PAIR (D3), then the
same binary used with `device cuda` on H100. verlet (2026-12): fork @
6adbe09 ("30 Sep 2026") against conda torch 2.6.0+cu126 on P100 (sm_60).

Contents: 0 decide the torch · 1 Python side · 2 source · 3 C++ libs ·
4 CUDA for torch's CMake · 5 CMake line · 6 build job · 7 failures ·
8 tests · 9 record.

## Step 0. Decide the torch (and the route)

The model file LAMMPS loads is TorchScript written by the export
environment's torch. LAMMPS must link a libtorch of the **same
major.minor**. So first find the export environment: the recorded MACE
build (`records_query(facility=..., record_type="software_registry",
filters={"code": "mace"})`, its `env_script`), and read its torch:

```bash
source <mace env_script>
python -c "import torch; print(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI); print(torch.utils.cmake_prefix_path)"
```

- `torch.version.cuda` not `None`: a CUDA torch, usable with `device
  cuda` if the GPU's `sm_XX` is in torch's CUDA arch list (the
  `torch.cuda` arch-list call prints it). Its CMake config needs a
  CUDA toolkit (step 4).
- The CXX11-ABI flag decides whether prebuilt metatensor wheels load
  (step 3).

Routes:
- **Source build against that torch** (default, below).
- **conda-forge `lammps-metatomic`**: a separate conda env, no compiling.
  Allowed only when `conda search -c conda-forge lammps-metatomic` shows a
  build whose `libtorch`/`pytorch` dependency has the export torch's
  major.minor and (GPU) whose CUDA arch list has this GPU. Check the arch
  list in the installed env before trusting it. Otherwise models would
  have to be exported in that env, which is a second MACE stack to keep.

## Step 1. Python side of the export environment

Needed for exporting and checking models (`{{SLUG}}-lammps-mlmd` step 1)
and for the C++ libraries' CMake prefixes:
`metatensor-torch`, `metatomic-torch`, `metatrain` (architecture
`experimental.mace`), `metatomic-ase`, `vesin`, and their deps.

1. Pick versions that accept the export torch: read `requires_dist` on the
   package index (`https://pypi.org/pypi/<name>/json`) and resolve once with
   `python -m pip install --dry-run --report r.json <pins>` with a
   constraint `torch==<the installed version>`: the report must not list
   torch. metatrain pins its metatensor-learn/operations ranges; the newest
   metatomic-torch may conflict with them (`versions.md`).
2. Install only through `env_check(facility=..., packages=[...], code="mace",
   why=...)`, the user's yes, then `env_install(facility=..., plan=...)`.
   Do not add `metatrain[mace]`: its extra pins a mace-torch range and
   would replace the recorded MACE.
3. Check: `python -c "import metatensor.torch, metatomic.torch"`. If it
   fails with `undefined symbol` (e.g. `_ZN5torch6detail10class_base...Ss...`,
   the old std::string ABI), the wheel's per-torch library was built for the
   other C++ ABI of the same torch version: go to step 3.

## Step 2. Get the source

```bash
mkdir -p <build folder>/src
git clone --branch metatomic --single-branch https://github.com/metatensor/lammps.git <build folder>/src/lammps
git -C <build folder>/src/lammps log -1 --format='%H %s'
grep LAMMPS_VERSION <build folder>/src/lammps/src/version.h
```

Record the commit. To reproduce an older build, `git checkout <commit>`
(the branch keeps them). Read the versions ML-METATOMIC wants:
`grep -n VERSION cmake/Modules/Packages/ML-METATOMIC.cmake` (minimum
metatensor-torch and metatomic-torch; with `DOWNLOAD_*=ON` it fetches
exactly these).

## Step 3. The metatensor-torch and metatomic-torch C++ libraries

LAMMPS links `libmetatensor_torch` and `libmetatomic_torch`. Use the ones
of the export environment (same versions on both sides): their CMake
prefixes are `metatensor.torch.utils.cmake_prefix_path` and
`metatomic.torch.utils.cmake_prefix_path`, and the libraries sit in
`torch-<major>.<minor>/lib/` of each package.

If step 1's import check failed (ABI mismatch), rebuild both from their
sdists **in the build job** against the export torch, as wheels:

```bash
python -m venv --system-site-packages <build folder>/pyenv     # overlay on the export env
<build folder>/pyenv/bin/python -m pip wheel --no-build-isolation --no-deps -w wheels <sdist folder of metatensor-torch>
<build folder>/pyenv/bin/python -m pip install --no-deps --no-index --force-reinstall wheels/metatensor_torch-*.whl
# then the same for metatomic-torch (its setup.py imports metatensor.torch)
```

- Fetch the sdists from the package index's JSON (`urls[]`, `packagetype`
  `sdist`) and check their sha256.
- `--no-build-isolation` is essential: with isolation pip installs the
  newest torch into a temporary env and builds against that.
- The overlay venv keeps the recorded environment untouched; the env
  script of the LAMMPS build puts the overlay first, so export and LAMMPS
  use the same libraries. Fixing the export environment itself is the
  user's decision (`env_install` installs from the index only).
- Set `CMAKE_BUILD_PARALLEL_LEVEL` to the job's cores: the packages' setup
  runs `cmake --build --parallel` with no number.

## Step 4. A CUDA toolkit for torch's CMake (CUDA torch only)

The CMake config of a CUDA torch (package `Torch`) requires the
`CUDAToolkit` package and needs nvcc, `cuda_runtime.h`, cudart, nvrtc, cuBLAS & co.
LAMMPS itself compiles no CUDA. Any toolkit of the same CUDA major is
enough (a minor older than torch's is fine). Point CMake at it:
`CUDAToolkit_ROOT=<toolkit> CUDACXX=<toolkit>/bin/nvcc`. Prefer one that
exists (a module, a conda env with `cuda-nvcc`, used read-only); create a
new prefix only if none works (several GB).

## Step 5. The CMake line

```bash
PY=<python of the export env, or the pyenv overlay>
PREFIX="$($PY -c 'import torch;print(torch.utils.cmake_prefix_path)');$($PY -c 'import metatensor;print(metatensor.utils.cmake_prefix_path)');$($PY -c 'import metatensor.torch as m;print(m.utils.cmake_prefix_path)');$($PY -c 'import metatomic.torch as m;print(m.utils.cmake_prefix_path)')"
cmake -S src/lammps/cmake -B build-lammps \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DCMAKE_INSTALL_PREFIX=<build folder> \
  -DCMAKE_PREFIX_PATH="$PREFIX" -DCUDAToolkit_ROOT=<toolkit> \
  -DBUILD_MPI=ON -DBUILD_OMP=ON -DLAMMPS_MACHINE=mpi \
  -DPKG_ML-METATOMIC=ON -DDOWNLOAD_METATENSOR=OFF -DDOWNLOAD_METATOMIC=OFF \
  -DPKG_KSPACE=ON -DFFT=KISS -DPKG_OPENMP=ON -DPKG_MOLECULE=ON -DPKG_RIGID=ON -DPKG_MC=ON \
  -DPKG_EXTRA-FIX=ON -DPKG_EXTRA-COMPUTE=ON -DPKG_EXTRA-DUMP=ON -DPKG_EXTRA-PAIR=ON \
  -DPKG_PLUMED=OFF -DPKG_GPU=OFF -DPKG_KOKKOS=OFF \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
```

- `DOWNLOAD_*=OFF` with the prefixes: LAMMPS uses the export env's
  libraries. With `ON` it fetches the versions pinned in the fork, which
  then differ from the Python side.
- PLUMED: `-DPKG_PLUMED=ON` links an installed PLUMED (a metatomic-enabled
  PLUMED is its own build against the same libtorch, HOKUSAI
  `plumed-2.10.1-metatomic-cpu-gcc`); leave it off until that exists.
- KOKKOS is not needed for `device cuda`: the model runs on the GPU
  through libtorch, the neighbour list and integration on the CPU.
- Site flags (e.g. an extra `-mno-...`) go into `CMAKE_CXX_FLAGS`.

## Step 6. Build job

Request: 1 node, 1 task, the cores and walltime of the facility notes, no
GPU. Inside the job: steps 3 (if needed), 5, then

```bash
cmake --build build-lammps --parallel <N> > make.log 2>&1 || { echo FAILED; exit 1; }
cmake --install build-lammps
<build folder>/bin/lmp_mpi -h | grep -i metatomic
ldd <build folder>/bin/lmp_mpi | grep -E 'torch|metat|not found'
```

Follow every command with `|| { echo FAILED; exit 1; }`. Before
submitting: `bash -n`, state cores × walltime, wait for the go-ahead.

Write `<build folder>/lammps_env.sh`: the export env's PATH (the overlay
first if step 3 made one), `<build folder>/bin` on PATH, and
`LD_LIBRARY_PATH` only if `ldd` in a fresh shell shows something missing
(the install RPATH normally covers libtorch, metatensor and metatomic).

## Step 7. When the job fails

| Message | Cause and fix |
|---|---|
| `undefined symbol: _ZN5torch...` at `import metatensor.torch` | prebuilt wheel for the other C++ ABI of this torch: step 3 |
| `Could NOT find CUDAToolkit` / `Failed to find nvcc` in torch's config | CUDA torch without a toolkit: step 4 |
| `Could not find a configuration file for package "metatensor_torch"` | a prefix missing in `CMAKE_PREFIX_PATH`, or its version below the fork's minimum (step 2) |
| `Unrecognized pair style 'metatomic'` at run time | another `lmp` on PATH, or ML-METATOMIC off: check `lmp_mpi -h` |
| `libtorch_cpu.so` / `libc10.so` not found at run time | the env script does not reach the torch it was built with |
| model load fails with an unknown op or file-format error | the `.pt` was exported with another torch major.minor than the libtorch (step 0) |

Fix the cause and resubmit once; the CMake build continues where it
stopped. A failure in neither table: stop, report it with the log lines,
and add a row here (general) or to the facility notes (site).

## Step 8. Tests

Each a short job (CPU tests with a few cores, GPU tests with one GPU).

1. **Binary:** `lmp_mpi -h` lists ML-METATOMIC and `metatomic` among the
   pair styles; `ldd` shows one copy each of libtorch_cpu,
   libmetatensor_torch and libmetatomic_torch and no `not found`.
   `lammps_check_build(facility=..., build_id=...)` once recorded.
2. **Melt:** `examples/melt/in.melt` on 1 rank; the step-250 line must
   equal `examples/melt/log.8Apr21.melt.g++.1`.
3. **Export:** the foundation model to a float32 metatomic `.pt` with
   `{{SLUG}}-lammps-mlmd`'s scripts (`options-f32.yaml` through `mtt train`,
   0 epochs; `select_head_cpu.py` only for a multihead file) and
   `check_export.py` against the MACE model's own predictions. Gate:
   spread of the energy offset < 0.1 meV/atom, max |dF| < 5 meV/Å.
4. **LAMMPS = ASE:** one structure (a few hundred atoms of the target
   system, or a 64-atom Si/water cell), `run 0` with `device cuda` (GPU
   build) and `device cpu`, energy and forces against the ASE
   `MetatomicCalculator` of the same `.pt` and against `MACECalculator`.
   Expect ≲ 1e-4 eV/atom and ≲ 1e-4 eV/Å for float32.
5. **Short MD:** NVT then NVE of a few ps with 0.5–1 fs steps; report
   the NVE drift (meV/atom/ps) and s/step. The timings feed the
   benchmark records (`lammps_bench_records`), not this record.

## Step 9. Record the result

The skill's step 3. Put the export `.pt` sha256, the test numbers and the
job IDs in `test_status.detail`. Mark anything not yet confirmed by a job
as *unconfirmed*.
