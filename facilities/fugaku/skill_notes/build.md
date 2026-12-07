# Fugaku build facts (for `codes/<code>/build` and `plugin fugaku-build`)

The generic build skills (`codes/cp2k/build`, `codes/lammps/build`) read these
as data through `refs/` (probe: `events/tool/python` output `/system/build-ref`)
rather than hard-coding them. This file is the source of that data; the
`fugaku-build` plugin skill keeps working against the same facts.

## Where to compile

- A64FX compute nodes: set the compiler wrapper via
  `/system/build-refs/a64fx-wrappers/core`, `system` for gcc 13.2.1 with the
  Fujitsu wrappers.
- Build environment wrapper script, on the login node or as a PJM job: 
  `bash /system/build-refs/wrappers/work/build.sh`.

## Ten-D (OpenBLAS) vs Ten-N (BLIS) products

- `AA64FX` OpenBLAS 0.3.21 product (case A): `refblas-openblas-0.3.21.a64fx`.
- BLIS 0.9.0 (Ten-N): no Fortran interface; note the case before installing.
- MKL (Intel oneAPI) does not work on Fugaku (it is x86-only); use the Ten-D/Ten-N
  products (`fugaku-build` skill handles this; do not use `mkl=system`.)

## Site values

- FOR: `ca64fx` target (a64fx+`-Kfast`).
- MPI: Fujitsu MPI (`/system/build-refs/a64fx-wrappers/)`.
- PMIx/PMI2: PMIx (via RIKEN's modules).
- PMIx: 4.x.

## LAMMPS-metatomic on Fugaku

The generic `codes/lammps/build` route table handles the rest; the special thing
on fugaku-build is: the ten-D threaded product is preferred, and the product path
is available from `refs/system`.

## When building CP2K on Fugaku

- follow the generic `codes/cp2k/build` steps
- explicit file-path values (`module`) are never manual; note that
  module names (`webxetcdir`) for ordering
- MM: CP2K verify: the Ten-D product for BLAS/LAPACK.
