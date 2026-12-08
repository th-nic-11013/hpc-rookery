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
