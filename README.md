# HPC Rookery

**hpc-rookery** lets an AI coding agent work on supercomputers from your own computer. One MCP
server, `hpc-mcp`, reaches every onboarded facility through the same tools, and every tool takes
the facility slug as its first argument (`submit_job(facility="hokusai", ...)`). There is no
default facility: the agent calls `get_facilities()` when it does not know which one you mean.
It works in any MCP-capable harness (Claude Code, Codex, OpenCode, Cline).

https://github.com/user-attachments/assets/770e1f11-01c7-48f3-8c89-70efc3722e95

| Tool group | Tools (examples) |
|---|---|
| Facility and accounts | `get_facilities`, `get_facility`, `get_resources`, `get_node_availability`, `get_projects`, `get_user_allocations` |
| Files | `fs_ls`, `fs_view`, `fs_head`, `fs_tail`, `fs_upload`, `fs_download`, `fs_cp`, `fs_mv`, `fs_rm`, ... |
| Jobs | `render_job_script`, `submit_job`, `get_job_status`, `get_job_statuses`, `wait_for_jobs`, `update_job`, `cancel_job`, `run_command_on_cluster` |
| Docs | `search_docs`, `list_doc_sections`, `read_doc_section` |
| Software and environments | `cp2k_check_build`, `lammps_check_build`, `mace_check_build`, `raspa_check_build`, `*_smoke_build`, `env_check`, `env_install`, `prep_plan`, `prep_install`, `facility_probe`, `machine_probe` |
| Inputs and benchmarks | `cp2k_check_input`, `cp2k_kinds`, `cp2k_bench_input`, `cp2k_bench_dryrun`, `cp2k_bench_parse`, `raspa_check_input` |
| Records | `records_query`, `records_append`, `records_check`, `records_summarise_timings`, `records_from_build`, `cp2k_record_from_run`, `*_bench_records` |
| Launch and campaigns | `launch_plan`, `cp2k_pack_jobs`, `campaign_status` |

Structures and analysis live in [yagura](https://github.com/th-nic-11013/yagura), and simulation
inputs in [hyogo](https://github.com/th-nic-11013/hyogo). Each runs its own MCP server; the three
meet through tools, never imports.

Developer rules are in [AGENTS.md](AGENTS.md), onboarding a facility in [PORTING.md](PORTING.md),
terms in [GLOSSARY.md](GLOSSARY.md), and IRI Facility API coverage in
[IRI_CHECKLIST.md](IRI_CHECKLIST.md).

## Facilities

<!-- FACILITY_TABLE:START -->
### Live-tested facilities

These integrations have been exercised against their real scheduler.

| slug | facility | scheduler | description |
|---|---|---|---|
| `crux` | Crux (ALCF) | pbs | Argonne ALCF Crux: 256-node HPE Cray EX AMD Rome CPU system, PBS Professional with sbank accounting, mandatory project and filesystems directives; reached over a multiplexed SSH connection the user authenticates once with a one-time passcode. |
| `fugaku` | Fugaku | pjm | 158,976-node A64FX (Arm SVE) system, Fujitsu PJM scheduler, no GPUs; a project group is mandatory on every job. |
| `hokusai` | HOKUSAI BigWaterfall2 (HBW2) | slurm | CPU-first Slurm cluster (312-node MPC, large-memory, H100 GPU subsystems); a project account is mandatory on every job. |
| `miyabi` | Miyabi (JCAHPC) | pbs | JCAHPC CPU/GH200 system with PBS Professional, full-GPU and MIG queues; reached over a multiplexed SSH connection the user authenticates once with a one-time code. |
| `rccs-cloud` | R-CCS Cloud | slurm | Heterogeneous ~20-partition cluster (CPU/NVIDIA/AMD/Intel GPU), Slurm with accounting. |
| `rikyu` | RIKYU (RIKEN AI4S / GB200) | slurm | RIKEN AI4S GB200 GPU cluster, Slurm with accounting, job-total GPU request. |

### Awaiting live validation

These ports register and pass the offline test suite, but have not yet
completed an end-to-end check against the current live system.

| slug | facility | scheduler | description |
|---|---|---|---|
| `cell2026` | cell2026 (Shinobu Lab) | gridengine + slurm | Dual-scheduler GPU cluster: Grid Engine on helix/kinase with managed RTX A4000s and durable qacct, plus no-accounting Slurm on beta/serine with unmanaged RTX 4000 Ada/RTX 5090 GPUs. |
| `irene` | Irene (CEA TGCC) | bridge | CEA TGCC CPU-first system with AMD Rome, large-memory, and NVIDIA GPU partitions, accessed through the Bridge #MSUB/ccc_* scheduler interface. |
| `octopus` | Octopus (RIKEN R-CCS) | slurm | Four-node, dual-vendor GPU cluster: three NVIDIA H200 nodes and one AMD MI300X node, Slurm accounting, and vendor-specific container passthrough. |
| `tsubame` | TSUBAME4.0 (Science Tokyo) | gridengine | Science Tokyo's GPU-first H100 system, scheduled by Altair Grid Engine using fixed resource-type slices and TSUBAME group points. |
<!-- FACILITY_TABLE:END -->

## Install

Install the base plugin once, then one skill pack per facility you use.

**Agent instruction:** before installing any facility skills, ask the user which facility slugs
they want. Do not install all facility packs by default, and do not infer access from the
facility table.

| Package | Holds |
|---|---|
| `hpc` (`plugins/hpc/`) | the `hpc-mcp` server and the `hpc-facilities` discovery skill |
| `hpc-<slug>` (`plugins/hpc-<slug>/`) | that facility's skills only, no server |
| `yagura`, `hyogo` | their own repositories, listed in the Claude Code marketplace |

Claude Code (marketplace `.claude-plugin/marketplace.json`):

```sh
claude plugin install hpc@hpc-marketplace
claude plugin install hpc-hokusai@hpc-marketplace
claude plugin install yagura@hpc-marketplace
claude plugin install hyogo@hpc-marketplace
```

Codex (marketplace `.agents/plugins/marketplace.json`):

```sh
codex plugin add hpc@hpc-marketplace
codex plugin add hpc-hokusai@hpc-marketplace
```

Other harnesses: register `.venv/bin/hpc-mcp` from an editable checkout as a stdio MCP server
(and `yagura-mcp`, `hyogo-mcp` from their checkouts), then copy `plugins/hpc/skills/` and the
chosen `plugins/hpc-<selected-slug>/skills/`. Python 3.10 or newer; the plugin launcher uses
[`uv`](https://docs.astral.sh/uv/).

## Configure

Each facility has one settings file, `~/.hpc-agent/<slug>.json`. The minimum is an SSH host:

```json
{"ssh": {"host": "hokusai"}}
```

- `ssh.host` is a `~/.ssh/config` alias, a `user@hostname`, or `"localhost"` on the facility's
  own login node. Use an alias with OpenSSH multiplexing (`ControlMaster auto`, `ControlPersist`).
- Some facilities need more (a project account or group). A tool call that cannot reach a
  facility replies with its own setup instructions.
- `"embedding": {"api_key": "..."}` turns on semantic docs search; without it, search falls
  back to keywords.
- The `<slug>-configuring` skill walks through this and writes the file.

Check the setup with the doctor; every line should read `✓` (the embedding line is optional):

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/hpc-doctor hokusai
```

To keep a workflow, ask for the `<slug>-reproducing` skill: it writes a Jupyter notebook that
replays the same tool calls, with results cached in `.hpc_cache/` so it can rerun offline.

## Add a facility

Give a coding agent the facility's documentation and [PORTING.md](PORTING.md). A facility PR adds
exactly one `facilities/<slug>/` folder. A facility that must stay private lives outside the repo
and is loaded through `HPC_ROOKERY_FACILITY_PATH`
([PORTING.md §4a](PORTING.md#4a-a-facility-that-stays-private)).

## Development

```bash
python3 scripts/check                                # every required check, failures only
.venv/bin/python tests/conformance.py                # offline checks, every facility
.venv/bin/python tests/live_smoke.py                 # read-only, needs SSH
.venv/bin/python tests/live_smoke.py --job rikyu     # also submits a real job
```

| Generator | Run after editing |
|---|---|
| `scripts/render_facility_tables.py` | a `facility.json` (the tables above) |
| `scripts/render_skills.py` | `skill_notes/`, `templates/skills/` or a code pack |
| `scripts/render_plugins.py` | adding a facility |
| `scripts/render_glossary.py` | `glossary/` |
| `scripts/sibling_sync.py` | a synced file in yagura or hyogo |

Generated files are re-rendered, never edited by hand. This repo is never published to PyPI
([docs/no-pypi.md](docs/no-pypi.md)).

## License

AGPL-3.0-or-later; see [LICENSE](LICENSE).
