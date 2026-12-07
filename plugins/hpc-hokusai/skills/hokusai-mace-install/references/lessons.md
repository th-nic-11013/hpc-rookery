# MACE environments: lessons from real installs

Sources: [I] machine-prep inventory 2026-12-07 §2 and §5.

| Where | Lesson | Source |
|---|---|---|
| HOKUSAI (`mace-0.3.14-venv-gpu-uv`) | Without fpsample, selection silently fell back to random: it is a required package. | [I] |
| HOKUSAI | The cuEquivariance overlay and fpsample were installed outside `env_install`: install through a signed plan, and record the env. | [I] |
| leapfrog | A user-installed conda env, `mace-0.3.16-conda-gpu`; no CP2K there. | [I] |
| DGX Spark (aarch64, GB10) | Only uv and server venvs: no torch, MACE or nvcc, and about 5 GiB free because another user's models fill the disk. Check free space first. | [I] |
| verlet | `env_install` refused a plan after a number changed from `0.0` to `0` on the way back (fixed on rookery branch `claude/env-plan-sign`, not in this one); an interrupted pip install left the outcome unknown, so check the env before re-planning. | [I] |
