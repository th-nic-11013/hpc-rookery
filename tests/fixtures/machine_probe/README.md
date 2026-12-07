# machine_probe fixtures

Recorded scan outputs (`M_KEY=value` lines, exactly as `machine_probe`'s
`SCAN` prints them) for the five machines named in prep-dev's BRIEF, taken
from the notes in `ref/notes/` (read-only survey documents) on 2026-12-04..07.
Nothing here was probed live; these are the recorded facts the new checks
run against so the offline suite stays offline.

| File | Machine |
|---|---|
| `mac-arm64.scan` | Mac Apple Silicon (Homebrew, gfortran, Open MPI, OpenBLAS) |
| `verlet-2xP100.scan` | verlet: 2×P100, Xeon Gold 6148, no scheduler, system gcc + Open MPI |
| `dgx-spark-gb10.scan` | DGX Spark: aarch64 GB10, 20 cores, Ubuntu 24.04, no torch/MPI |
| `hokusai-login.scan` | HOKUSAI: Slurm + modules + spack, H100, system gcc + Open MPI 4.1.6 |
| `seva-login.scan` | PARAM Seva: Open MPI 5 in home, no PMI2 on compute, build on login |
