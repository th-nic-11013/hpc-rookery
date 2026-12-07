---
name: hokusai-cp2k-build
description: Find, build, and test CP2K (cp2k.psmp, MPI + OpenMP) on HOKUSAI BigWaterfall2 (HBW2), and record the build. Use whenever the user wants CP2K installed, rebuilt, upgraded, or checked on HOKUSAI BigWaterfall2 (HBW2), asks which CP2K builds exist there or which one the run skills use, or a CP2K job fails with missing shared libraries (libcp2k.so, libmkl_*), a toolchain or link error while building, or cp2k.psmp not found.
---

# CP2K on HOKUSAI BigWaterfall2 (HBW2): find a build, or build one

Every tool call uses `facility="hokusai"`. Preview each command and job
spec and wait for the user's permission (`hokusai-remote-command`). A
build job spends the project's core time, so state its cost first.

This file is the entry point. The method is in four references:
- `references/procedure.md`: the build procedure, steps 1 to 9, for any
  CP2K release on any Slurm machine. **Read it in full before building.**
- `references/versions.md`: what differs between CP2K releases (build
  system, toolchain defaults, test reference energies).
- `references/routes.md`: lessons per install route and machine.
- `references/facility.md`: the HOKUSAI BigWaterfall2 (HBW2) values: modules, flags,
  the site fixes, failures seen here, build times.

Builds are `software_registry` records, read and written through
`hokusai-records`. The run skills take the build to use from there.

## Contract

- **Reads:** `software_registry` (which builds exist, which is the default,
  which job script to start from), `machine_probe` (the machine's facts).
- **Writes:** `software_registry`, one record per finished build (user
  scope: install paths are personal).
- **Tools:** `machine_probe`, `prep_plan`, `prep_install`, `cp2k_check_build`,
  `run_command_on_cluster` (read files, `--dry-run`, downloads), `fs_view`,
  `submit_job`, `get_job_status`, `fs_tail`, and `hokusai-records` locally.
- **Preconditions:** the user's go-ahead for each job, with its cost.
- **Done when:** `cp2k_check_build` returns `ok`, the tests of procedure step 8
  pass, and the build is appended to `software_registry`; or the failure is
  reported with its log lines.

## The method (same for every code and machine)

**1. Probe the machine** — `machine_probe(facility="hokusai")`: read-only
hardware/toolchain/scheduler facts + offline records.

**2. Plan the install route** — `prep_plan(facility="hokusai", code="cp2k",
machine=<the machine dict>)`. A route table (data, not facility code) chooses
conda-forge or a toolchain-script or cmake or spack, and writes a signed plan
(the command, where to run it, cores, time, disk, download size, why). Show the
plan's notice to the user and wait for their one yes.

**3. Only on the user's yes**: a plan whose `target` is `local` or `login` runs
with `prep_install(facility="hokusai", plan=<that plan>)`, once (edited, old and
used plans are refused). A `job` plan is not run by `prep_install`: build in a
job (step 4). **Kairo E0 never calls `prep_install` (D1: builds are the human's
decision).**

**4. Build** — follow `references/procedure.md` (conda-forge: one env). Fix site
bugs as they come (step 5 of procedure.md); every fix is a line in
`facility.md`, not in the procedure.

**5. Check** — `cp2k_check_build(facility="hokusai")` (env script, binary
path from the record's `exe_path`, ldd, version, cp2kflags), then the
procedure's tests (step 8: H2O-32 smoke, the regtest levels in
records_from_build's test_status.level).

**6. Record** — `records_from_build` (build log + check result) appends one
`software_registry` record: build_id, facility, code, version, variant (the
record follows the proposed widened schema), toolchain, install_path, exe_path,
env_script, test_status, default, date — the only way later steps find the
binary.

## 1. Look for an existing build first

Ask the registry:

```text
records_query(facility="hokusai", record_type="software_registry", filters={"code": "cp2k"},
              fields=["version", "variant.exe", "toolchain", "env_script", "data_dir",
                      "build_system", "test_status.level", "test_status.result",
                      "default", "removed"])
```

(See `hokusai-records`.) The record with `default: true` is the build the run skills use when
the user names none. Skip any record with `removed` set: its folder is
gone. Prefer a GCC build that passed a regression or
two-node test; a build tested only by a smoke run is a fallback.

If no record matches but the user says a build exists, look on the
cluster (`ls -d ~/software/*/`; a case A build may have only
`<source>/install/cp2k_env`) and, if it checks out, record it (step 3
below) instead of rebuilding. A recorded build whose folder is gone gets
`removed: <date>`; tell the user, since that is an edit to their file.

If a suitable build exists, stop here. Confirm it still works before
relying on it:

```text
cp2k_check_build(facility="hokusai", build_id="<build_id>")   # omit build_id for the default
```

`ok: true` means the env script exists, `cp2k.psmp` is found, no library
is missing, the version matches the record and the data folder exists.
Otherwise the fields say which part failed; a build whose folder is gone
gets `removed` (below).

## 2. Build a new version (only when needed)

Follow `references/procedure.md`. In short:

1. **Source:** the release tarball, checked, unpacked into a new folder.
   Never unpack over an existing build.
2. **Build system:** case A (`tools/toolchain/build_cp2k.sh`), B
   (`Makefile` + `arch/`) or C (CMake only). `references/versions.md`
   lists the case of each release seen so far.
3. **Package plan:** `--dry-run` first, then turn off what isn't wanted.
4. **Pre-download every tarball on the login node**, checking each sha256.
5. **Site fixes:** the ones `references/facility.md` lists.
6. **Build job:** `mpc`, 1 node, 28
   cores, `-j 20`, `02:00:00`.
7. **Failures:** the tables map each message to its fix. Resubmit once at
   most.
8. **Run-time environment and tests:** `cp2k_env.sh`, the `ldd` check, a
   2-node H2O-32 test, the regression smoke pass.
9. **Record it** (step 3 below).

Rules the procedure enforces:
- Login nodes are for reading files, `--dry-run` and downloads only.
  Compiling and running CP2K happen in a job.
- Start a new build job from a tested job script of the same case: the
  `build_cp2k_job.sh` in the `install_path` of a registry build whose
  `build_system` matches (`toolchain-script` = case A, `make` = case B)
  and no `removed`. `fs_view` it, copy it, and change paths and flags. If
  no such build is left, write the script from procedure step 6.

Submitting that job script through `submit_job`: the script carries its own
`#SBATCH` lines for manual use, but under `submit_job` the job spec sets the
resources, and the script runs as a plain bash script.

```json
{
  "name": "cp2k-build-<version>",
  "directory": "<absolute path of the new build folder>",
  "executable": "bash build_cp2k_job.sh",
  "resources": {"node_count": 1, "processes_per_node": 1, "cpu_cores_per_process": 28},
  "attributes": {"queue_name": "mpc", "duration": "02:00:00"}
}
```

`bash -n build_cp2k_job.sh` before submitting. Anything the job needs from
the environment (a proxy, for instance) is exported inside the script:
values in the job spec's `environment` are quoted, so `$VAR` there is
never expanded.

## 3. Record the build

Append one `software_registry` record through `hokusai-records`:
- `build_id` `<code>-<version>-<exe>-<target>-<toolchain-short>`, e.g.
  `cp2k-2026.2-psmp-cpu-gcc`;
- `variant.libs` from the `cp2kflags` line of `cp2k.psmp --version`;
- `install_path`, `env_script`, `data_dir` (case A:
  `<source folder>/data`), `build_system`;
- `build_job_id`, and `test_status` with the highest test that ran, its
  result and job IDs;
- `default: false`. Moving the default to the new build means changing
  the old record too, which an append can't do (`build_id` is the record's
  id). If the user wants the switch, say so and leave that edit to them;
  `hokusai-records` says where the file is.

Then add what this build taught about the procedure: a CP2K-version fact
goes in `references/versions.md`, a site fact in `references/facility.md`,
and a wrong step is fixed in `references/procedure.md` itself. Those are
repository files: tell the user the change, so it reaches the repo.

## Running any build

```bash
source <env_script>
srun --mpi=pmix --cpus-per-task=<threads> cp2k.psmp -i in.inp -o out.out
```

For the layout (ranks × threads) and job specs, see
`hokusai-cp2k-single-point`; for measured timings, see
`hokusai-cp2k-benchmark`.

### On HOKUSAI BigWaterfall2 (HBW2)

- **No CP2K, libxc, libint or ELPA modules:** every build is made with
  CP2K's toolchain script, on `gcc/13.2.0` + `openmpi/4.1.6` + MKL 2025.3
  from `MKLROOT` (`references/facility.md` has the exact lines).
- **Four site fixes**, needed by every GCC build: a libevent link-name
  shim (`cannot find -levent_core`), PLUMED `--disable-python`
  (`Python.h`), `-mno-avx512fp16` (`no such instruction: vmovw`, binutils
  2.30), and `MKLROOT` in the run-time `cp2k_env.sh` (`libmkl_*` /
  `libcp2k.so` not found).
- **Proxy:** compute nodes have no internet; a build that clones
  subprojects exports `${SLURM_SUBMIT_HOST}:3128` inside the job script.
- **Cost:** a build is 28–38 minutes on 28 cores (worst case 56
  core-hours); a full regression suite about 15 core-hours.
