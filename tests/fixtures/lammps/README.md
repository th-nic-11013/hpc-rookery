# LAMMPS fixtures

Copies of runs that happened, for `tests/conformance.py`
(`hyogo_lammps_and_plumed_match_the_runs`, `yagura_lammps_data_and_fes_match_the_scripts`).

- `hokusai_bench/`: HOKUSAI `~/software/mlip/2026.10/bench/` (MLMD benchmark of
  MACE-MP-0 medium through LAMMPS `pair_style metatomic`), copied 2026-11-07:
  `inputs/*.in`, `parse_mlmd.py`, `prep_structures.py`, `run_lmp.sh`, `refs.tsv`,
  the uio66-prim and h2o-64 structure files, and two logs of job 9619420 stage 3
  (`h2o-64_f32_1x56_valid_r1`, `_time_r1`) with that stage's `status.tsv`.
  `structures/uio66_prim_114.xyz` is the source structure,
  `~/software/cp2k/bench/mof_structures/uio66_prim_114.xyz`.
- `hokusai_smoke/`: HOKUSAI `~/software/mlip/2026.10/tests/smoke/`: the LAMMPS–PLUMED
  coupling smoke test (`in.melt_plumed`, `plumed.dat`, its log and COLVAR).
- `lugano-6a/`: `~/Downloads/research/plumed_tutorial/lugano-6a/` (PLUMED masterclass
  LJ mixture with a moving restraint, run locally): inputs and `log.lammps`.
- `uio66_d3/`: the hand-written MACE + D3(BJ) inputs of the UiO-66 MLMD runs on
  HOKUSAI (`~/agent/work/mlmd-uio66/`): A2 `npt.in` and `pair_both.in` (jobs
  9748357/9748358, run with `-var func pbe -var rc 10.5835442 -var rcn 10.5835442`)
  and A3 `prod.in` (chunked production from a restart). `lammps_make_input`'s
  `dispersion` option (gap G41) must write the same pair and neighbour lines.
- `gpu_mlmd_bench/logs.tgz`: the 16 timing logs of the GPU/CPU MLMD benchmark on HOKUSAI
  (2026-11-29/30, `~/agent/work/gpu-mlmd-bench/stage2-logs.tgz`; round-3 UiO-66 MACE export,
  f32): `cpu-layouts/runs/<1x56|1x28|2x1x56>/<case>[/a|b]/log.lammps` (one exclusive mpc node,
  run by the hand-written run_layouts.sh) and `stage2/matrix/<case>/log.lammps` (one H100 on
  gpu_i, matrix.sh). The 13 lammps records of notebook 2026-11-30-83f9 came from them by hand;
  `lammps_bench_records_reproduces_the_gpu_cpu_benchmark` replays them through bench_mlmd.sh
  (MLMD benchmark gap 1).
