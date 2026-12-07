# CP2K install routes: lessons from real builds

`prep_plan` picks a route from `hpc_codes/routes/cp2k.yaml`. The route scripts are
starting points that have not been run on a real machine; `procedure.md` is the
tested method. These are the lessons each route must keep.

Sources: [I] machine-prep inventory 2026-12-07 §2; [VC] verlet CP2K hand-over
2026-12-05; [SP] kairo Seva probe.

## toolchain-script

| Where | Lesson | Source |
|---|---|---|
| HOKUSAI (CP2K 2026.2, GCC) | Four submissions, one per site fix: a libevent link-name shim; PLUMED `--disable-python`; `-mno-avx512fp16` (old binutils); `MKLROOT` in the run-time env. | [I] |
| HOKUSAI | Compute nodes are offline: a build that fetches needs the proxy `${SLURM_SUBMIT_HOST}:3128`. | [I] |
| HOKUSAI | About 44 minutes; regtest smoke 465/465 (2.8 core-h); full regtest 14.7 core-h. The facility notes say 28 to 38 minutes: measure, do not promise. | [I] |
| HOKUSAI | Intel builds need an ELPA threading fix. | [I] |
| verlet (no scheduler, vq) | Toolchain script with system gcc, Open MPI and OpenBLAS, `-j 32`, about 1 hour as a vq job; no site fix. | [I], [VC] |
| verlet | `ulimit -s unlimited` in the job for r2SCAN (the default 8192 KiB is too small). | [I], [VC] |
| verlet | 2026.2 installers use `retrieve_package`, not `download_pkg` (procedure step 4). | [I], [VC] |
| PARAM Seva | Compute nodes lack the glibc headers: build on the login node. The facility fact is `"prep": {"build_target": "login"}`. | [I], [SP] |
| PARAM Seva | Open MPI 5 has no PMI2: start CP2K with `mpirun`, not `srun`. | [I], [SP] |
| PARAM Seva | The system Python is 3.9; rookery's remote scripts need 3.10 or newer (`CP2K_PYTHON`). | [I], [SP] |

## cmake-homebrew (Mac)

Homebrew and CMake, 30 to 60 minutes or more [I].

- One gfortran for everything (DBCSR and CP2K together).
- An active conda env puts its old `ld` first and linking fails at the end: take conda off `PATH`.
- DBCSR 2.10 or newer; `libwignernj` is required.
- Set `TMPDIR=/tmp`.

## conda-forge, spack

No CP2K build by these routes is recorded in the notes: treat the first one as untested.
