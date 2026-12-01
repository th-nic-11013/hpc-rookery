## HOKUSAI notes

- **Build:** RASPA3 3.0.30 (`software_registry`
  `raspa3-3.0.30-other-cpu-prebuilt`); `source
  ~/software/mlip/2026.10/raspa3/raspa3_env.sh`.
- **Run script:** rookery `notes/gcmc-uio66-water/tmmc/run_windows.sh`
  runs the window folders it is given (default every `w*/`) one core each,
  and copies `tmmc/tmmc_statistics.txt` to `tmmc/snap/<unix time>.txt`
  whenever it changes (the analysis subtracts an early snapshot). One
  window per job: `bash run_windows.sh <window folder>`, 1 core, about
  0.5 GB (16 GB for 36 windows). All windows in one job only when the
  user asks for packing.
- **Measured (UiO-66 water, 2×2×2 box):** ~2.5 ms per MC step at
  N ≈ 500-1000 (CBMC swap is half the moves; test job 9987057). Production
  job 10001962 (packed, before the one-run-per-job rule): 36 windows of 30 molecules (0-1080) on one 36-core `mpc`
  node, 16 GB, 24 h ≈ 860 core-h, 3.2×10⁷ steps per window (~30 bias
  updates).
- Analysis: rookery `notes/gcmc-uio66-water/tmmc/analyze_tmmc.py`
  (stitch, recompute ln Π from CM, reweight, equal-area pressure).
