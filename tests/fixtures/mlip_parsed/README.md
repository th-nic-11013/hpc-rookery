# mlip_parsed: real MLIP run parses for mlip_record_from_run (VL-1)

| file | what | from |
|---|---|---|
| `mace-train-r1-s2.json` | hyogo `mace_parse_log` of the round-1 committee member s2 training log (multihead, 100 epochs, 104 train frames) | densho `uio66-active-learning/round1-finetune/committee/uio66-r1-mh-f32-s2/logs/` |
| `lammps-md-r2-e1-600.json` | hyogo `lammps_parse_log` of the round-2 MLMD matrix run e1-600-a (456 atoms, 1x56 on HOKUSAI mpc) | densho `uio66-active-learning/round2-md/matrix/e1-600-a/log.lammps` |
| `r1m0-valid.predictions.json` | predict.py output for r1m0 on the round-1 validation frames, **trimmed**: each frame keeps index, config_type and natoms (energies, forces and stress dropped; the tool reads only wall_s, the model block and natoms) | densho `uio66-active-learning/round1-eval/valid/` |

Home-directory paths are rewritten to `~/` and the host name is replaced.
