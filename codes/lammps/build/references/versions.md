# LAMMPS-metatomic: what differs between versions

Facts that hold on any machine. Per-build results are `software_registry`
records; site facts are in the facility notes of `SKILL.md`.

## The fork (github.com/metatensor/lammps, branch `metatomic`)

| commit | LAMMPS_VERSION | ML-METATOMIC minimums (metatensor-core / -torch / metatomic-torch) | built where |
|---|---|---|---|
| e0596a5 | 4 Jul 2026 | | HOKUSAI 2026-10 (CPU, then `device cuda` on H100) |
| 6adbe09 (head 2026-12-05) | 30 Sep 2026 | 0.2.3 / 0.10.0 / 0.1.15 | verlet 2026-12 |

The branch merges the LAMMPS stable releases; older commits stay
reachable for a rebuild. `cmake/Modules/Packages/ML-METATOMIC.cmake` holds
the minimum versions (and, with `DOWNLOAD_*=ON`, the exact ones fetched).

## Python stacks that worked

| torch | metatensor-torch | metatomic-torch | metatrain | metatomic-ase | vesin | mace-torch | note |
|---|---|---|---|---|---|---|---|
| 2.14.1+cu132 (pip, venv) | 0.10.7 | 0.1.19 | 2026.4.1 | 0.1.4 | | 0.3.14 | HOKUSAI; wheels load as they are |
| 2.6.0+cu126 (pip, conda env) | 0.10.8 | 0.1.19 | 2026.4.1 | 0.1.4 | 0.6.2 | 0.3.15 | verlet; metatensor/metatomic-torch must be built from sdist (below) |

- **metatomic-torch 0.1.20 vs metatrain 2026.4.1:** 0.1.20 needs
  metatensor-learn ≥ 0.6, metatrain 2026.4.1 needs < 0.6: stay on 0.1.19.
- **metatrain `[mace]` extra** pins mace-torch ≥ 0.3.14, < 0.3.15. Install
  metatrain without the extra when the MACE build has another mace-torch.
  With mace-torch 0.3.15, `mtt train` stops at the optimizer
  (`AttributeError: 'Namespace' object has no attribute
  'lr_params_factors'`): run it as `python mtt_mace_compat.py train ...`
  (`{{SLUG}}-lammps-mlmd` scripts), which fills in mace's CLI defaults.
  verlet 2026-12-05: MACE-matpes-r2scan-0 exported that way passed
  check_export (spread 0.0006 meV/atom, max |dF| 0.03 meV/Å, 64-atom Si).
- **vesin-torch** ≥ 0.6 needs torch ≥ 2.7; metatomic-ase uses `vesin`
  (no torch), which is enough for the export and ASE checks.

## C++ ABI of the torch wheel

The metatensor-torch and metatomic-torch wheels carry one library per torch
minor (`torch-2.x/lib/`), built against the default PyPI torch of that
minor. torch ≤ 2.6 on the default index is a pre-CXX11-ABI build; the
`+cu126` (and other CUDA-index) builds of 2.6 are CXX11-ABI
(`torch._C._GLIBCXX_USE_CXX11_ABI` True). With such a torch,
`import metatensor.torch` fails with
`undefined symbol: _ZN5torch6detail10class_baseC2ERKSsS3_SsRKSt9type_infoS6_`
(`Ss` = old std::string). torch ≥ 2.7 wheels are CXX11-ABI everywhere.
Fix: procedure step 3 (sdist build against the installed torch).

## CUDA toolkit for torch's CMake config

torch 2.6 runs the old `FindCUDA` first (needs `CUDA_TOOLKIT_ROOT_DIR` or
`CUDA_PATH` with `include/cuda_runtime.h` directly under it) and then
enables the CUDA language (nvcc must compile a test file). A conda `cuda-nvcc` env keeps headers and libs
under `<env>/targets/x86_64-linux/`: set `CUDA_PATH` and `CUDAToolkit_ROOT`
there, but `CUDACXX=<env>/bin/nvcc` (the one beside `nvcc.profile`; the
copy under `targets/.../bin` cannot find its headers), and
`CUDAHOSTCXX=/usr/bin/g++`. Do not put the env's `bin/` on PATH: its
`c++` would become the compiler. A CUDA 12.4 nvcc satisfies a cu126 torch.
NVTX3 missing is only a warning (torch falls back to old NVTX).

## Test references

- Melt (`examples/melt/in.melt`): the step-250 thermo line must equal the
  one in `log.8Apr21.melt.g++.1` (both builds so far).
- HOKUSAI GPU (H100, f32 export of a fine-tuned MACE, 456 atoms): cuda vs
  cpu |dE| 8.6e-5 eV/atom, max|dF| 2.0e-5 eV/Å; NVE drift +0.016
  meV/atom/ps.
