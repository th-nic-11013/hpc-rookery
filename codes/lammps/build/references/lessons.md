# LAMMPS-metatomic: lessons from real builds

Sources: [I] machine-prep inventory 2026-12-07 §2; [VL] verlet LAMMPS hand-over
2026-12-05; [GL] GPU LAMMPS build status 2026-11-30; [K] S0 knowledge audit 2026-11-28.

## HOKUSAI

- Built by an ad hoc job script; only the registry records kept it [I].
- libtorch is the venv's torch (`torch.utils.cmake_prefix_path`), with the metatensor,
  metatensor-torch and metatomic-torch cmake prefixes; `CUDAToolkit_ROOT` is needed [I], [VL].
- The cmake line: `-S src/cmake`, `CMAKE_CXX_STANDARD=20`, `PKG_ML-METATOMIC=ON`,
  `DOWNLOAD_METATENSOR=OFF`, `DOWNLOAD_METATOMIC=OFF`, `CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON`;
  source: the metatensor/lammps fork, branch `metatomic` [VL].
- The CPU-built `lmp_mpi` links CUDA libtorch, so `pair_style metatomic ... device cuda`
  already runs on an H100, without Kokkos [I], [GL].
- A cuEquivariance overlay venv was installed outside the registry (a hidden install);
  cueq in LAMMPS needs a Kokkos, ML-IAP and Python build [I], [GL].

## verlet (2 x P100, no scheduler)

- torch 2.6+cu126 from the `mace-basic` env, so the build matches the torch that exports the model [I], [VL].
- No `nvcc`: a CUDA 12.6 toolkit through conda, in its own prefix [I], [VL].
- conda-forge `lammps-metatomic` is the fallback. It brings its own libtorch, so the export
  environment must match it, and its P100 (sm_60) support is unchecked [I], [VL].
- No `-mno-avx512fp16` and no libevent shim there [VL].
- The build passes the check tools; its records and `values.json` exist only on verlet [I].

## Rudra (D3 + PLUMED, GPU)

NVHPC 24.3 with sequential MKL on the login node, Spack Open MPI and CUDA 12.6 [I].
`/usr/bin/cmake` is broken on login03 (use Spack's), only some login nodes have internet,
and runs need `ulimit -s unlimited` [I], [K].
