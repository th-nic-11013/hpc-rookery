"""SlurmBackend — config-driven across the dialects seen so far.

Independent knobs, each backed by real evidence from an existing or
documented port rather than guessed:

- has_accounting (bool): whether sacct/sacctmgr are available.
  * True  (Rikyu, RCCS-Cloud): status comes from sacct; get_recent_statuses
    can look back by --starttime.
  * False (Banyan, Dgx1 — per the porting knowledge-transfer reports; not
    live-verified in this repo, see the warning below): status comes from
    squeue (live jobs) falling back to `scontrol show job` (jobs that just
    finished — Slurm keeps these for a short time, MinJobAge, after which
    they're simply gone; there is no longer-term history without sacct).
    get_recent_statuses degrades to "the current user's live queue" — no
    multi-day lookback is possible.
- gpu_request_style ("gpus_total" | "gres"): which flag requests GPUs.
  * "gpus_total" (Rikyu, HOKUSAI, RCCS-Cloud): --gpus=N is a job-wide count.
  * "gres" (Octopus, and per the KT reports, Banyan/Dgx1): --gres=gpu:N,
    untyped.
- nodes_always_explicit (bool | None): whether Slurm derives node count from
  the GPU count (so --nodes is only emitted when the caller overrides the
  default of 1) or --nodes is always emitted. **Independent of
  gpu_request_style** — RCCS-Cloud uses the "gpus_total" flag but always
  emits --nodes explicitly, a combination the two of these together (not
  one enum) are needed to express. Defaults to True for "gres", False for
  "gpus_total" when not given explicitly, matching every dialect seen so
  far without an override; RCCS-Cloud is the one that needs to override it.
- no_gpu_flag_prefixes (frozenset[str]): partition-name prefixes that get NO
  GPU flag at all, e.g. RCCS-Cloud's unified CPU+GPU superchip partitions
  ("qc-gh200", "ng-dgx-m") where the GPU is implicit and --gpus/--gres would
  be wrong to emit.
- gpu_vendor_map (dict[str, str]): partition-name-prefix -> container GPU
  flag, e.g. {"h200": "--nv", "mi300x": "--rocm"} for a dual-vendor cluster.
  Empty (the default) means single-vendor — every GPU job gets
  default_gpu_vendor_flag, no branching, matching Rikyu/RCCS-Cloud.

IMPORTANT — has_accounting=False is not live-verified here: it's implemented
directly from the Banyan-port knowledge-transfer report's specific command
recommendations (squeue/scontrol field names, the "no sacct read-back on
cancel" rule), but no no-accounting facility is registered here yet. Confirm
this path against a real job before trusting it — don't assume doctor
passing is enough.

Extending further: a facility with a dialect these knobs don't cover should
subclass SlurmBackend in its own facilities/<slug>/facility.py and override
just the one method that differs, rather than editing this file (see
RCCS-Cloud's CloudSlurmBackend, which overrides only render_script to inject
`source /etc/profile`).
"""
from __future__ import annotations

import posixpath
import re
import shlex
import time

from hpc_agent_core.middleware import norm_path, run_command, write_remote_file
from hpc_agent_core.models import Job, JobSpec, JobState, JobStatus, map_slurm_state
from . import availability
from .base import (
    SchedulerBackend,
    duration_to_hms,
    home_relative,
    parse_exit_code,
    render_body,
    to_epoch,
)

_SACCT_FIELDS = "JobID,JobName,Partition,State,Elapsed,Start,End,ExitCode,NodeList,WorkDir"
#: Appended when the facility's sacct knows them (SubmitLine is Slurm >= 23.02;
#: an older sacct refuses the whole query, so get_statuses retries without).
#: They answer "why was it OOM-killed" (ReqMem vs the steps' peak MaxRSS) and
#: "which script ran" (the sbatch line's script path), which agents otherwise
#: dug out with run_command (G-AL18 follow-up, UiO-66 campaign 2026-11).
#: SubmitLine stays last: it is a command line and may itself contain "|".
_SACCT_USAGE_FIELDS = "ReqMem,MaxRSS,SubmitLine"
#: Job ids per sacct call, and run_command's mark of a cut answer (TG-AL28a,
#: see SlurmBackend._sacct_jobs).
_SACCT_CHUNK = 100
_TRUNCATED = "[output truncated at "
_MEM_RE = re.compile(r"(\d+(?:\.\d+)?)([KMGTP]?)")
_SQUEUE_FIELDS = "%i|%T|%R|%P|%Z|%S|%E"  # id|state|reason|partition|workdir(cwd at submit)|start|dependency
_DEP_RE = re.compile(r"(after\w*):(\d+)[^,?(]*\(([a-z]+)\)")


def _dependency(raw: str) -> dict:
    """squeue's %E (or scontrol's Dependency=) for a waiting job: the
    dependencies still in the way, e.g. "afterok:10093253(failed)". A job
    held DependencyNeverSatisfied waits forever behind a failed one (Slurm
    does not cancel it): `dependency_failed` names those job ids, so the
    agent can say why and cancel or resubmit with the user's OK (MLMD
    benchmark gap 5). Empty when there is nothing to report."""
    raw = (raw or "").strip()
    if not raw or raw in ("(null)", "None"):
        return {}
    out = {"dependency": raw}
    failed = [m[1] for m in _DEP_RE.findall(raw) if m[2] == "failed"]
    if failed:
        out["dependency_failed"] = failed
    return out


def _expected_start(raw: str) -> str | None:
    """squeue's %S for a waiting job: the backfill scheduler's estimated
    start (ISO, local time), or N/A / Unknown when it has none yet. None
    unless it parses as a time, so a placeholder never reads as an estimate."""
    raw = raw.strip()
    return raw if to_epoch(raw) else None

_GPU_REQUEST_STYLES = ("gpus_total", "gres")


def _mem_bytes(raw: str) -> int | None:
    """sacct memory ("581456K", "56G", "1.50G"; binary units) -> bytes."""
    m = _MEM_RE.fullmatch(raw.strip())
    if not m:
        return None
    return int(float(m[1]) * 1024 ** " KMGTP".index(m[2] or " "))


def _human_bytes(n: int) -> str:
    for unit, size in (("T", 1024 ** 4), ("G", 1024 ** 3), ("M", 1024 ** 2)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return f"{n / 1024:.0f}K"


def _script_from_submit_line(line: str) -> str | None:
    """The batch script of an `sbatch ... <script>` submit line, or None."""
    try:
        words = shlex.split(line)
    except ValueError:
        return None
    if not words or not words[0].endswith("sbatch") or words[-1].startswith("-") or len(words) < 2:
        return None
    return words[-1]


def _parse_sacct(output: str) -> list[Job]:
    jobs = []
    peak: dict[str, int] = {}
    lines = [line.split("|") for line in output.strip().splitlines()]
    for parts in lines:   # job steps (15614.batch, 15614.0) carry MaxRSS
        if len(parts) >= 13 and "." in parts[0]:
            rss = _mem_bytes(parts[11])
            if rss is not None:
                job = parts[0].split(".", 1)[0]
                peak[job] = max(peak.get(job, 0), rss)
    for parts in lines:
        if len(parts) < 10 or parts[0] == "JobID":
            continue
        if "." in parts[0]:  # skip job steps (e.g. 15614.batch)
            continue
        native_state = parts[3]
        state = map_slurm_state(native_state)
        start_epoch = to_epoch(parts[5])
        end_epoch = to_epoch(parts[6])
        status_time = end_epoch if end_epoch else start_epoch
        jobs.append(Job(
            id=parts[0],
            status=JobStatus(
                state=state,
                time=status_time,
                exit_code=parse_exit_code(parts[7]),
                meta_data={
                    "native_state": native_state,
                    "name": parts[1],
                    "partition": parts[2],
                    "elapsed": parts[4],
                    "start_time": parts[5],
                    "end_time": parts[6],
                    "nodes": parts[8],
                    "workdir": parts[9],
                    **({"req_mem": parts[10] or None,
                        "max_rss": _human_bytes(peak[parts[0]]) if parts[0] in peak else None,
                        "script_path": _script_from_submit_line("|".join(parts[12:]))}
                       if len(parts) >= 13 else {}),
                },
            ),
        ))
    return jobs


def _parse_squeue(output: str) -> list[Job]:
    """Parse `squeue --format='{_SQUEUE_FIELDS}'` output (live jobs only —
    finished jobs simply disappear from squeue)."""
    jobs = []
    for line in output.strip().splitlines():
        parts = line.split("|")
        if len(parts) < 5:
            continue
        job_id, native_state, reason, partition, workdir = parts[:5]
        reason = reason.strip()
        state = map_slurm_state(native_state)
        meta = {"native_state": native_state, "partition": partition, "workdir": workdir}
        # %R is a wait reason for QUEUED/HELD jobs but the *node list* for an
        # ACTIVE job — only surface it as `message` where it's actually a
        # reason, so message doesn't hold a node name for a running job.
        message = None
        if state in (JobState.QUEUED, JobState.HELD):
            if reason and reason not in ("None", "(null)"):
                message = reason
            expected = _expected_start(parts[5]) if len(parts) > 5 else None
            if expected:
                meta["expected_start"] = expected
            meta.update(_dependency(parts[6]) if len(parts) > 6 else {})
        jobs.append(Job(
            id=job_id,
            status=JobStatus(state=state, message=message, meta_data=meta),
        ))
    return jobs


def _parse_scontrol_show_job(output: str) -> Job | None:
    """Parse `scontrol show job <id>` — the has_accounting=False fallback for
    a job that just left the queue. Returns None if scontrol no longer knows
    about it (it ages out ~MinJobAge, default 300s, after completion; past
    that there is simply no record without sacct).
    """
    text = output.strip()
    if not text or "invalid job id" in text.lower():
        return None
    fields: dict[str, str] = {}
    for token in text.split():
        if "=" in token:
            key, _, val = token.partition("=")
            fields[key] = val
    job_id = fields.get("JobId")
    if not job_id:
        return None
    native_state = fields.get("JobState", "")
    end_epoch = to_epoch(fields.get("EndTime", ""))
    start_epoch = to_epoch(fields.get("StartTime", ""))
    state = map_slurm_state(native_state)
    meta = {
        "native_state": native_state,
        "partition": fields.get("Partition", ""),
        "workdir": fields.get("WorkDir", ""),
        "nodes": fields.get("NodeList", ""),
    }
    if state in (JobState.QUEUED, JobState.HELD):
        # a waiting job's StartTime is the scheduler's estimate (Unknown when none)
        expected = _expected_start(fields.get("StartTime", ""))
        if expected:
            meta["expected_start"] = expected
        meta.update(_dependency(fields.get("Dependency", "")))
    return Job(
        id=job_id,
        status=JobStatus(
            state=state,
            time=end_epoch if end_epoch else start_epoch,
            exit_code=parse_exit_code(fields.get("ExitCode", "")),
            meta_data=meta,
        ),
    )


def _from_run_directory(path: str, directory: str | None) -> str:
    """A spec's stdin/stdout/stderr path as an #SBATCH directive must spell it.

    A relative path in a spec means $HOME-relative, as everywhere else in
    these tools (norm_path). Slurm, however, resolves a relative --input,
    --output or --error against the job's working directory, which --chdir
    sets to spec.directory. So once a directory is set, a $HOME-relative
    path is respelled relative to that directory: with directory ~/a/b,
    ~/c/x.out becomes ../../c/x.out and ~/a/b/x.out becomes x.out (gap G71).
    That keeps the saved script right when it is resubmitted by hand from
    $HOME, where the header's own --chdir=a/b resolves the same way.

    The '..' steps are resolved by the filesystem, so they miss when a
    component of the run directory is a symlink, and a directory that is
    absolute or climbs out of $HOME leaves no relative spelling at all
    (the path is left as norm_path gives it). submit() therefore also
    passes every $HOME-relative path as "$HOME"/<path> on the sbatch
    command line, which overrides the header.
    """
    normalized = home_relative(path)
    if not directory or normalized is None:
        return norm_path(path)
    run_dir = posixpath.normpath(norm_path(directory))
    if run_dir.startswith("/") or run_dir == ".." or run_dir.startswith("../"):
        return normalized
    target = posixpath.normpath(normalized)
    if target == ".." or target.startswith("../"):
        # above $HOME: climb out of the run directory, then follow the path
        depth = 0 if run_dir == "." else run_dir.count("/") + 1
        return posixpath.normpath("../" * depth + target)
    return posixpath.relpath("/" + target, "/" + run_dir)


def _absolute_directives(script: str, spec: JobSpec, home: str) -> str:
    """The script with --chdir and $HOME-relative --input/--output/--error absolute.

    A relative --chdir resolves against wherever sbatch runs, so a saved
    script submitted from inside the run directory doubled it (gap TG-AL30).
    home is the login node's absolute $HOME; the lines are rewritten, not
    re-rendered, so facility headers keep their own spelling otherwise.
    """
    def absolute(path: str) -> str:
        return posixpath.normpath(posixpath.join(home, path))

    wanted = {"chdir": norm_path(spec.directory) if spec.directory else None}
    for flag, path in (("input", spec.stdin_path), ("output", spec.stdout_path),
                       ("error", spec.stderr_path)):
        wanted[flag] = home_relative(path) if spec.directory else None
    out = []
    for line in script.splitlines(keepends=True):
        m = re.match(r"#SBATCH --(chdir|input|output|error)=(\S+)", line)
        if m and wanted.get(m.group(1)) and not m.group(2).startswith("/"):
            line = f"#SBATCH --{m.group(1)}={absolute(wanted[m.group(1)])}" + line[m.end():]
        out.append(line)
    return "".join(out)


class SlurmBackend(SchedulerBackend):
    def __init__(self, facility: str, name: str = "slurm", jobs_dir: str = "agent/jobs",
                 has_accounting: bool = True,
                 gpu_request_style: str = "gpus_total",
                 nodes_always_explicit: bool | None = None,
                 no_gpu_flag_prefixes: frozenset[str] | None = None,
                 gpu_vendor_map: dict[str, str] | None = None,
                 default_gpu_vendor_flag: str = "--nv"):
        """
        gpu_request_style / nodes_always_explicit are deliberately two
        independent knobs (RCCS-Cloud uses "gpus_total"'s flag but "gres"'s
        always-explicit --nodes, a combination a single conflated enum
        couldn't express):
        - gpu_request_style: "gpus_total" (--gpus=N) | "gres" (--gres=gpu:N).
        - nodes_always_explicit: when False, --nodes is omitted unless the
          caller sets node_count != 1, letting Slurm derive placement from
          the GPU count (Rikyu). When True, --nodes is always emitted
          (RCCS-Cloud). Defaults to True for "gres" and False for
          "gpus_total" if not given explicitly.
        no_gpu_flag_prefixes: partition-name prefixes that need NO GPU flag
          at all, e.g. RCCS-Cloud's unified CPU+GPU superchip partitions
          ("qc-gh200", "ng-dgx-m") where --gpus/--gres would be wrong to emit.
        """
        if gpu_request_style not in _GPU_REQUEST_STYLES:
            raise ValueError(f"gpu_request_style must be one of {_GPU_REQUEST_STYLES}, got {gpu_request_style!r}")
        super().__init__(facility=facility, name=name)
        self._jobs_dir = jobs_dir
        self.has_accounting = has_accounting
        self.gpu_request_style = gpu_request_style
        self.nodes_always_explicit = (
            (gpu_request_style == "gres") if nodes_always_explicit is None else nodes_always_explicit
        )
        self.no_gpu_flag_prefixes = frozenset(no_gpu_flag_prefixes or ())
        self.gpu_vendor_map = dict(gpu_vendor_map or {})
        self.default_gpu_vendor_flag = default_gpu_vendor_flag

    def _resolve_gpu_vendor_flag(self, queue_name: str) -> str:
        """partition-name prefix -> container GPU flag, e.g.
        {"h200": "--nv", "mi300x": "--rocm"}. Falls back to
        default_gpu_vendor_flag when gpu_vendor_map is empty (single-vendor
        facilities like Rikyu) or the partition matches no prefix."""
        for prefix, flag in self.gpu_vendor_map.items():
            if queue_name.startswith(prefix):
                return flag
        return self.default_gpu_vendor_flag

    def _gpu_flag_suppressed(self, queue_name: str) -> bool:
        """True for a partition where no --gpus/--gres flag should be
        emitted at all (e.g. a unified CPU+GPU superchip partition)."""
        return any(queue_name.startswith(p) for p in self.no_gpu_flag_prefixes)

    def _attach_reasons(self, jobs: list[Job]) -> list[Job]:
        """For queued/held jobs, attach the squeue wait reason as
        status.message and, when Slurm has one, its estimated start time as
        meta_data["expected_start"], and what it still depends on (dependency,
        dependency_failed). Only used on the has_accounting=True
        path — sacct has neither (its Start is "Unknown" until the job runs),
        so this is a follow-up squeue call. The has_accounting=False path
        gets both "for free" as part of its primary squeue query instead."""
        waiting = [j for j in jobs if j.status and j.status.state in (JobState.QUEUED, JobState.HELD)]
        if not waiting:
            return jobs
        ids = ",".join(j.id for j in waiting)
        output = run_command(self.facility, f"squeue --jobs={ids} --format='%i|%R|%S|%E' --noheader")
        rows = {}
        for line in output.strip().splitlines():
            parts = line.split("|")
            if len(parts) >= 2:
                rows[parts[0].strip()] = parts[1:]
        for job in jobs:
            if not (job.status and job.id in rows):
                continue
            row = rows[job.id]
            job.status.message = row[0].strip()
            expected = _expected_start(row[1]) if len(row) > 1 else None
            extra = {**({"expected_start": expected} if expected else {}),
                     **(_dependency(row[2]) if len(row) > 2 else {})}
            if extra:
                job.status.meta_data = {**(job.status.meta_data or {}), **extra}
        return jobs

    def _header(self, spec: JobSpec) -> list[str]:
        res = spec.resources
        attr = spec.attributes
        # gpus takes precedence over PSI/J gpu_cores_per_process
        gpus = res.gpus if res.gpus else res.gpu_cores_per_process

        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name={spec.name}",
            f"#SBATCH --partition={attr.queue_name}",
            f"#SBATCH --time={duration_to_hms(attr.duration)}",
        ]
        if gpus and not self._gpu_flag_suppressed(attr.queue_name):
            if self.gpu_request_style == "gpus_total":
                lines.append(f"#SBATCH --gpus={gpus}")
            else:  # "gres"
                lines.append(f"#SBATCH --gres=gpu:{gpus}")

        if self.nodes_always_explicit or res.node_count != 1:
            lines.append(f"#SBATCH --nodes={res.node_count}")

        if res.process_count:
            lines.append(f"#SBATCH --ntasks={res.process_count}")
            # process_count is the PSI/J alternative to node_count ×
            # processes_per_node. Only constrain both when the caller
            # explicitly supplied both; otherwise the default ppn=1 would
            # contradict requests such as process_count=8 on one node.
            if "processes_per_node" in res.model_fields_set:
                lines.append(f"#SBATCH --ntasks-per-node={res.processes_per_node}")
        else:
            lines.append(f"#SBATCH --ntasks-per-node={res.processes_per_node}")
        if res.cpu_cores_per_process:
            lines.append(f"#SBATCH --cpus-per-task={res.cpu_cores_per_process}")
        if res.exclusive_node_use:
            lines.append("#SBATCH --exclusive")
        if res.memory:
            mb = max(1, res.memory // (1024 * 1024))
            lines.append(f"#SBATCH --mem={mb}M")
        if attr.account:
            lines.append(f"#SBATCH --account={attr.account}")
        if attr.reservation_id:
            lines.append(f"#SBATCH --reservation={attr.reservation_id}")
        if spec.directory:
            # Slurm directives are not shell-evaluated.  norm_path turns
            # home shorthands into a relative path because submission starts
            # in $HOME, avoiding a literal tilde or dollar sign here. submit()
            # runs sbatch from this directory instead and overrides this line
            # with an absolute --chdir; it stays for anyone who resubmits the
            # saved script by hand from $HOME.
            lines.append(f"#SBATCH --chdir={norm_path(spec.directory)}")
        # Slurm resolves a relative --input/--output/--error against the
        # job's working directory (--chdir), not $HOME; see
        # _from_run_directory and submit().
        for flag, path in (("input", spec.stdin_path), ("output", spec.stdout_path),
                           ("error", spec.stderr_path)):
            if path:
                lines.append(f"#SBATCH --{flag}={_from_run_directory(path, spec.directory)}")
        for key, val in attr.custom_attributes.items():
            lines.append(f"#SBATCH --{key}={val}")
        return lines

    def render_script(self, spec: JobSpec) -> str:
        """Render a JobSpec as an sbatch script."""
        res = spec.resources
        gpu_requested = bool(res.gpus or res.gpu_cores_per_process)
        vendor_flag = self._resolve_gpu_vendor_flag(spec.attributes.queue_name)
        return "\n".join(self._header(spec)) + render_body(spec, gpu_requested, vendor_flag)

    def submit(self, spec: JobSpec) -> dict:
        """Write the rendered script on the cluster and sbatch it.

        With spec.directory set, sbatch runs from that directory: Slurm sets
        SLURM_SUBMIT_DIR to where sbatch ran, not to --chdir, and
        `cd "$SLURM_SUBMIT_DIR"` is the usual first line of an existing
        driver script. The header's --chdir is $HOME-relative (see
        _header) and would resolve against the run directory once sbatch
        runs there, so the command line overrides it with the same
        directory made absolute. A directory that does not exist fails
        here, before anything is queued, instead of the job running
        somewhere else. For the same reason a $HOME-relative stdin, stdout
        or stderr path is passed as an absolute path on the command line
        (gap G71).
        """
        stamp = time.strftime("%Y%m%d-%H%M%S")
        script = self.render_script(spec)
        if spec.directory:
            # The saved script gets absolute paths (gap TG-AL30); a login
            # node that does not answer with one keeps the relative spelling.
            home = run_command(self.facility, 'printf %s "$HOME"').strip()
            if home.startswith("/"):
                script = _absolute_directives(script, spec, home)
        script_path = write_remote_file(
            self.facility, f"{self._jobs_dir}/{spec.name}-{stamp}.sh", script
        )
        command = f"sbatch --parsable {shlex.quote(script_path)}"
        if spec.directory:
            directory = norm_path(spec.directory)
            missing = (f"run directory {directory} does not exist on the cluster; "
                       "create it with fs_mkdir first, or fix spec.directory")
            # A $HOME-relative path goes on the command line too, anchored
            # at the login node's $HOME, so it holds where the header's
            # spelling cannot (see _from_run_directory).
            anchored = "".join(
                f' --{flag}="$HOME"/{shlex.quote(home_relative(path))}'
                for flag, path in (("input", spec.stdin_path), ("output", spec.stdout_path),
                                   ("error", spec.stderr_path))
                if home_relative(path) is not None
            )
            command = (
                f"cd {shlex.quote(directory)} 2>/dev/null || "
                f"{{ echo {shlex.quote(missing)} >&2; exit 1; }}; "
                f'sbatch --parsable --chdir="$PWD"{anchored} {shlex.quote(script_path)}'
            )
        output = run_command(self.facility, command)
        # --parsable prints "<job_id>" or "<job_id>;<cluster>"
        job_id = output.strip().splitlines()[-1].split(";")[0] if output.strip() else ""
        if not job_id.isdigit():
            raise RuntimeError(f"sbatch failed: {output}")
        return {"job_id": job_id, "script_path": script_path}

    def _scontrol_fallback(self, job_id: str) -> Job:
        """`scontrol show job <id>` for a job the primary query didn't find.

        Used on both paths: as the has_accounting=False fallback after
        squeue, and on the accounting path to cover sacct's lag behind
        sbatch (see get_statuses). scontrol errors rather than printing
        "invalid job id" on some Slurm builds, so the call itself is
        guarded.
        """
        try:
            scontrol_out = run_command(self.facility, f"scontrol show job {shlex.quote(job_id)}")
        except RuntimeError:
            scontrol_out = ""
        job = _parse_scontrol_show_job(scontrol_out)
        if job:
            return job
        detail = (
            "Slurm keeps a finished job in scontrol only briefly (~MinJobAge), "
            "and this facility has no accounting database behind it, so there "
            "is no further history."
            if not self.has_accounting else
            "It is in neither the accounting database nor scontrol's "
            "short-lived record — check the job id."
        )
        return Job(id=job_id, status=JobStatus(
            state=JobState.UNKNOWN,
            message=f"Job {job_id} not found. {detail}",
        ))

    def _get_status_no_accounting(self, job_id: str) -> Job:
        """squeue (live) falling back to scontrol (just-finished), for a
        single job_id — used by cancel(). get_statuses() batches the squeue
        call across every requested id instead of calling this per-id."""
        try:
            squeue_out = run_command(
                self.facility,
                f"squeue --jobs={shlex.quote(job_id)} --format='{_SQUEUE_FIELDS}' --noheader",
            )
        except RuntimeError:
            squeue_out = ""  # squeue can error on an id it no longer knows about
        live = _parse_squeue(squeue_out)
        return live[0] if live else self._scontrol_fallback(job_id)

    def _get_statuses_no_accounting(self, job_ids: list[str]) -> list[Job]:
        """One batched squeue call for every requested id (live jobs), then
        scontrol only for whichever ids weren't found live — cuts SSH
        round-trips substantially versus querying each id independently."""
        if not job_ids:
            return []
        ids = ",".join(shlex.quote(j) for j in job_ids)
        try:
            squeue_out = run_command(
                self.facility, f"squeue --jobs={ids} --format='{_SQUEUE_FIELDS}' --noheader"
            )
        except RuntimeError:
            squeue_out = ""  # squeue can error if the whole batch has an id it doesn't know
        live = {j.id: j for j in _parse_squeue(squeue_out)}
        return [live[jid] if jid in live else self._scontrol_fallback(jid) for jid in job_ids]

    def _sacct(self, selection: str) -> str:
        """sacct for `selection` with the usage fields (req_mem, max_rss,
        script_path in meta_data) when this facility's sacct knows them. An
        older sacct refuses an unknown field for the whole query ("Invalid
        field requested"), so that answer is remembered and the query re-run
        with the base fields: status never breaks over the extras."""
        base = f"sacct {selection} --parsable2 --noheader --format={_SACCT_FIELDS}"
        if getattr(self, "_sacct_usage_ok", True):
            try:
                return run_command(self.facility, f"{base},{_SACCT_USAGE_FIELDS}")
            except RuntimeError as exc:
                if "invalid field" not in str(exc).lower():
                    raise
                self._sacct_usage_ok = False
        return run_command(self.facility, base)

    def _sacct_jobs(self, job_ids: list[str]) -> dict[str, Job]:
        """sacct for `job_ids`, _SACCT_CHUNK ids per call (TG-AL28a).

        One sacct over every id returns a row per job step too (~750 bytes a
        job on HOKUSAI), so 324 ids passed run_command's output limit: the
        answer was cut after ~264 jobs and the rest fell through to
        scontrol, which has forgotten finished jobs, and came back "unknown"
        though sacct knew them. A chunk whose answer is still cut (jobs with
        many steps) is split in half and asked again; a single id's job row
        comes first, so its answer is read even when its steps are cut.
        """
        found: dict[str, Job] = {}
        todo = [job_ids[i:i + _SACCT_CHUNK] for i in range(0, len(job_ids), _SACCT_CHUNK)]
        while todo:
            chunk = todo.pop(0)
            output = self._sacct(f"--jobs={','.join(shlex.quote(j) for j in chunk)}")
            if _TRUNCATED in output and len(chunk) > 1:
                half = len(chunk) // 2
                todo[:0] = [chunk[:half], chunk[half:]]
                continue
            found.update((j.id, j) for j in _parse_sacct(output))
        return found

    def get_statuses(self, job_ids: list[str]) -> list[Job]:
        """Fetch normalized statuses for one or more jobs.

        On an accounting facility, any requested id sacct doesn't know about
        falls back to `scontrol show job` before being reported missing.
        This is not a niche path: **sacct trails sbatch by a second or two**,
        so a `get_job_status` fired immediately after `submit_job` — the most
        natural thing an agent does — can otherwise fail with "job not found"
        for a job that definitively exists and whose id sbatch just returned.
        Observed live on HBW2 (job 9041526: absent from sacct at submit+~0s,
        present as PENDING moments later) and independently documented as a
        known quirk on the R-CCS Cloud. scontrol knows a queued job
        immediately, so it closes the window; a genuinely unknown id still
        ends up reported as UNKNOWN by _scontrol_fallback rather than
        silently dropped.
        """
        if not self.has_accounting:
            return self._get_statuses_no_accounting(job_ids)
        found = self._sacct_jobs(job_ids)
        missing = [jid for jid in job_ids if jid not in found]
        for jid in missing:
            found[jid] = self._scontrol_fallback(jid)
        # Preserve the caller's requested order; include anything sacct
        # returned that wasn't explicitly asked for (job steps are already
        # filtered out by _parse_sacct) only if job_ids was empty.
        ordered = [found[jid] for jid in job_ids if jid in found] if job_ids else list(found.values())
        return self._attach_reasons(ordered)

    def get_recent_statuses(self, since: str = "now-2days") -> list[Job]:
        """Statuses of the current user's jobs since the given time.

        On a has_accounting=False facility, `since` is ignored: without
        sacct there is no history to look back through, so this degrades to
        the current user's live queue only (matches the Banyan/Dgx1 KT
        reports' documented limitation).
        """
        if not self.has_accounting:
            output = run_command(self.facility, f"squeue -u $USER --format='{_SQUEUE_FIELDS}' --noheader")
            return _parse_squeue(output)
        output = self._sacct(f"--starttime={shlex.quote(since)}")
        return self._attach_reasons(_parse_sacct(output))

    def cancel(self, job_id: str) -> Job | str:
        """scancel, then report the job's state.

        On a has_accounting=False facility, the state is re-read via
        squeue/scontrol rather than sacct (which doesn't exist there) —
        per the Banyan KT report's explicit recommendation not to read the
        final state back via sacct on this dialect.
        """
        run_command(self.facility, f"scancel {shlex.quote(job_id)}")
        if not self.has_accounting:
            return self._get_status_no_accounting(job_id)
        jobs = self.get_statuses([job_id])
        return jobs[0] if jobs else f"scancel sent; job {job_id} not found in sacct"

    def get_projects(self) -> list[dict]:
        """Slurm accounts the current user may charge, with the partitions
        and QOS each association allows, via `sacctmgr show associations`.

        Requires accounting — a has_accounting=False facility has no
        sacctmgr to ask, so this raises rather than returning a misleading
        empty list. A facility that exposes more than the associations
        (e.g. HBW2 adds `sshare` fair-share standing) overrides this and
        can call super().get_projects() for this base result.
        """
        if not self.has_accounting:
            raise NotImplementedError(
                f"Facility {self.facility!r} has no Slurm accounting, so there "
                "are no per-project accounts to list."
            )
        output = run_command(
            self.facility,
            "sacctmgr --noheader --parsable2 show associations "
            "where user=$USER format=Account,Partition,QOS",
        )
        projects: dict[str, dict] = {}
        for line in output.strip().splitlines():
            parts = line.split("|")
            if not parts or not parts[0]:
                continue
            entry = projects.setdefault(
                parts[0], {"account": parts[0], "partitions": set(), "qos": set()}
            )
            if len(parts) > 1 and parts[1]:
                entry["partitions"].add(parts[1])
            if len(parts) > 2 and parts[2]:
                entry["qos"].update(q for q in parts[2].split(",") if q)
        return [
            {"account": acct, "partitions": sorted(e["partitions"]), "qos": sorted(e["qos"])}
            for acct, e in sorted(projects.items())
        ]

    def update(self, job_id: str, spec: JobSpec) -> Job:
        """Apply a JobSpec to a queued/running job via `scontrol update`.

        IRI models this as a PUT taking a whole JobSpec, but a scheduler
        can only change a handful of attributes after submission — the
        spec itself says as much ("only some attributes of a scheduled job
        can be updated"). This maps the ones Slurm accepts:

            name              -> JobName
            attributes.duration      -> TimeLimit
            attributes.queue_name    -> Partition
            attributes.account       -> Account
            attributes.reservation_id-> Reservation
            resources.node_count     -> NumNodes

        **Only fields the caller actually set are applied.** A JobSpec has
        defaults for most of these, so applying it wholesale would mean a
        caller bumping the wall time also silently resetting the job to one
        node — pydantic's `model_fields_set` distinguishes "the caller
        asked for node_count=1" from "node_count defaulted to 1". Anything
        the caller sets that Slurm cannot change after submission (the
        executable, environment, container, ...) is reported rather than
        silently ignored, so nobody believes a change took effect when it
        didn't.
        """
        assignments: list[str] = []
        unsupported: list[str] = []

        top_level = spec.model_fields_set
        if "name" in top_level:
            assignments.append(f"JobName={shlex.quote(spec.name)}")
        for field in sorted(top_level - {"name", "resources", "attributes", "executable"}):
            unsupported.append(field)

        attr_set = spec.attributes.model_fields_set
        if "duration" in attr_set:
            assignments.append(f"TimeLimit={shlex.quote(duration_to_hms(spec.attributes.duration))}")
        if "queue_name" in attr_set and spec.attributes.queue_name:
            assignments.append(f"Partition={shlex.quote(spec.attributes.queue_name)}")
        if "account" in attr_set and spec.attributes.account:
            assignments.append(f"Account={shlex.quote(spec.attributes.account)}")
        if "reservation_id" in attr_set and spec.attributes.reservation_id:
            assignments.append(f"Reservation={shlex.quote(spec.attributes.reservation_id)}")
        unsupported += [f"attributes.{f}" for f in
                        sorted(attr_set - {"duration", "queue_name", "account", "reservation_id"})]

        res_set = spec.resources.model_fields_set
        if "node_count" in res_set:
            assignments.append(f"NumNodes={int(spec.resources.node_count)}")
        unsupported += [f"resources.{f}" for f in sorted(res_set - {"node_count"})]

        if not assignments:
            raise ValueError(
                "Nothing updatable in this spec. Slurm can change JobName, "
                "TimeLimit, Partition, Account, Reservation and NumNodes on an "
                "already-submitted job; set one of those on the spec you pass."
                + (f" Ignored: {', '.join(unsupported)}." if unsupported else "")
            )

        run_command(self.facility,
                    f"scontrol update JobId={shlex.quote(job_id)} " + " ".join(assignments))
        jobs = self.get_statuses([job_id])
        job = jobs[0] if jobs else Job(id=job_id, status=JobStatus(state=JobState.UNKNOWN))
        if unsupported and job.status:
            note = ("Not applied (a scheduler cannot change these after submission): "
                    + ", ".join(unsupported))
            job.status.message = f"{job.status.message} — {note}" if job.status.message else note
        return job

    def check_scheduler(self) -> bool:
        """`sinfo --version` prints "slurm <version>"."""
        from hpc_agent_core.doctor import check_ssh_scheduler_probe
        return check_ssh_scheduler_probe(self.facility, "sinfo --version", "slurm")

    def _allocation(self, scope: str, project_id: str, missing: str) -> dict:
        """One `sacctmgr show assoc` row as an IRI-style allocation dict.

        `scope` is the extra selector ("" for the whole account, or
        "user=$USER") — the account-wide ceiling and the current user's
        slice of it are the same query at two scopes.
        """
        if not self.has_accounting:
            raise NotImplementedError(
                f"Facility {self.facility!r} has no Slurm accounting, so there "
                "are no allocations to report."
            )
        output = run_command(
            self.facility,
            f"sacctmgr show assoc {scope} account={shlex.quote(project_id)} "
            "format=Account,GrpTRESMins,GrpTRESRunMins,QOS --parsable2 --noheader",
        )
        for line in output.strip().splitlines():
            parts = line.split("|")
            if len(parts) < 4 or not parts[0] or parts[0] == "Account":
                continue
            return {
                "project_id": parts[0],
                "grp_tres_mins": parts[1] or None,
                "grp_tres_run_mins": parts[2] or None,
                "qos": parts[3] or None,
            }
        raise ValueError(missing)

    def get_project_allocations(self, project_id: str) -> dict:
        """A project's account-wide allocation ceilings.

        GrpTRESMins caps cumulative core-time for everyone under the
        account; GrpTRESRunMins caps concurrently-running core-time. Both
        are empty on a site that doesn't enforce those limits, which is not
        an error — the association still exists.
        """
        return self._allocation(
            "", project_id, f"No allocation found for project {project_id!r}"
        )

    def get_user_allocations(self, project_id: str) -> dict:
        """The current user's slice of a project's allocation — the same
        query scoped to $USER under that account."""
        return self._allocation(
            "user=$USER", project_id,
            f"No allocation found for the current user under project {project_id!r}",
        )

    def get_live_resources(self) -> list[dict]:
        """Live per-partition node occupancy via `sinfo --summarize`.
        Generic across every Slurm facility — not specific to any dialect
        knob on this class, so no facility needs to reimplement this."""
        output = run_command(self.facility, "sinfo --summarize --format='%P|%a|%l|%F'")
        partitions = []
        for line in output.strip().splitlines():
            parts = line.split("|")
            if len(parts) != 4 or parts[0] == "PARTITION":
                continue
            alloc, idle, other, total = parts[3].split("/")
            partitions.append({
                "partition": parts[0].rstrip("*"),
                "available": parts[1],
                "time_limit": parts[2],
                "nodes": {"allocated": int(alloc), "idle": int(idle),
                          "other": int(other), "total": int(total)},
            })
        return partitions

    def get_drained_nodes(self) -> list[dict]:
        """Nodes currently drained/down and why, via `sinfo -R`."""
        output = run_command(self.facility, "sinfo -R --format='%N|%T|%E' --noheader")
        drained = []
        for line in output.strip().splitlines():
            parts = line.split("|", 2)
            if len(parts) == 3:
                drained.append({"nodes": parts[0], "state": parts[1], "reason": parts[2]})
        return drained

    def get_node_availability(self, partition: str, min_free_cores: int = 0,
                              min_free_memory_gb: float = 0, max_nodes: int = 30) -> dict:
        """Per-node idle cores and allocatable memory for one partition, and
        which nodes can take a job of the given size (see
        availability.summarise). Two read-only queries in one SSH call:
        `scontrol show partition -o` for the sharing policy (OverSubscribe,
        ExclusiveUser, MaxMemPerNode, DefMemPerCPU) and `sinfo -N -O` for one
        row per node (Slurm >= 20.11 for AllocMem in -O)."""
        if not isinstance(partition, str) or not _PARTITION_RE.fullmatch(partition):
            raise ValueError(
                f"Invalid partition name {partition!r}: use one name exactly as get_resources "
                "lists it (letters, digits, '_', '-', '.').")
        q = shlex.quote(partition)
        cmd = (f"scontrol show partition -o {q} && echo {_NODES_MARK} && "
               f"sinfo -N -p {q} --noheader -O '{_SINFO_NODE_FIELDS}'")
        try:
            output = run_command(self.facility, cmd)
        except RuntimeError as e:
            if "not found" in str(e).lower():
                raise ValueError(f"No partition named {partition!r} on facility "
                                 f"{self.facility!r}; see get_resources.") from e
            raise
        head, _, rows = output.partition(_NODES_MARK)
        policy = _parse_partition_policy(head)
        nodes = _parse_sinfo_nodes(rows)
        if not nodes:
            raise ValueError(f"Partition {partition!r} on facility {self.facility!r} lists no nodes.")
        return availability.summarise(partition, policy, nodes, min_free_cores=min_free_cores,
                                      min_free_memory_gb=min_free_memory_gb, max_nodes=max_nodes)


_PARTITION_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_NODES_MARK = "@@ROOKERY_NODES@@"
#: ":|" = no padding, "|" after each value; field order is what _parse_sinfo_nodes reads.
_SINFO_NODE_FIELDS = "NodeList:|,StateLong:|,CPUsState:|,Memory:|,AllocMem:|,FreeMem:|"


def _mb(raw: str) -> int | None:
    raw = raw.strip()
    return int(raw) if raw.isdigit() else None


def _parse_partition_policy(text: str) -> dict:
    """The sharing facts from one `scontrol show partition -o` line."""
    kv = dict(tok.split("=", 1) for tok in text.split() if "=" in tok)
    oversubscribe = kv.get("OverSubscribe", "")
    return {
        "oversubscribe": oversubscribe or None,
        "whole_node": oversubscribe.upper().startswith("EXCLUSIVE"),
        "exclusive_user": kv.get("ExclusiveUser", "NO").upper() == "YES",
        "max_mem_per_node_mb": _mb(kv.get("MaxMemPerNode", "")),
        "default_mem_per_cpu_mb": _mb(kv.get("DefMemPerCPU", "")),
        "source": "scontrol show partition (live)",
    }


def _parse_sinfo_nodes(text: str) -> list[dict]:
    """One dict per node from `sinfo -N -O` rows; a node listed twice (in
    several partitions, or repeated) is kept once."""
    nodes, seen = [], set()
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 6 or parts[0] in seen or not parts[0]:
            continue
        cpus = parts[2].split("/")
        if len(cpus) != 4 or not all(x.isdigit() for x in cpus):
            continue
        alloc, idle, other, total = (int(x) for x in cpus)
        seen.add(parts[0])
        nodes.append({
            "node": parts[0],
            "state": parts[1].lower(),
            "cores": {"allocated": alloc, "idle": idle, "other": other, "total": total},
            "memory_mb": {"total": _mb(parts[3]) or 0, "allocated": _mb(parts[4]) or 0,
                          "os_free": _mb(parts[5])},
        })
    return nodes
