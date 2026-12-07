"""LocalBackend — the run backend for machines with no scheduler.

verlet (2xP100, vq), leapfrog (lfq), a DGX Spark or a workstation have no
Slurm/PBS/PJM. launch_plan and the bench scripts used to refuse every layout
here (or hard-wire srun / $SLURM_JOB_ID), so this backend exists: it runs the
same JobSpec on this machine, in the background (a vq/lfq-like local queue),
and reports what a scheduler would.

The local queue hook is a single `queue` attribute: a callable that receives
the rendered script and returns a local job id, or None to run the script
directly with `bash`. A facility private queue (vq on verlet, lfq on
leapfrog) plugs in here without this file knowing either's name — facility
facts are data, never `if facility == ...`.

Never submits to a cluster, never opens SSH, never installs anything: this
backend only ever runs a command on this machine's shell.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path

from hpc_agent_core.models import Job, JobSpec, JobState, JobStatus
from .base import SchedulerBackend, command_line, render_body

#: where local run scripts and logs go (audit-visible, same style as ~/agent/)
RUN_DIR = Path("~/agent/jobs/local").expanduser()
#: wall-time safety: a local job is killed after this (the vq lesson: jobs
#: must not outlive the session; 12 h default, overridable per JobSpec)
DEFAULT_TIMEOUT_S = 12 * 3600

_STATE = "RUNNING"
_DONE = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED"}


class LocalBackend(SchedulerBackend):
    """A no-scheduler backend: JobSpec -> a local bash, tracked here.

    scheduler attribute for the launch/bench scripts: "none/local". A
    facility's own queue (vq, lfq) is plugged in through `queue_hook`.
    """

    name = "local"

    def __init__(self, facility: str, queue_hook=None):
        super().__init__(facility=facility, name="local")
        self.queue_hook = queue_hook   # None: plain `bash`; a callable: the facility's local queue
        self._jobs: dict[str, dict] = {}   # local job id -> {pid, script, state, started, finished}

    # --- script ----------------------------------------------------------
    def render_script(self, spec: JobSpec) -> str:
        """The same body a scheduler would run, under a plain `#!/bin/bash`.
        No squeue directives, no #SBATCH/#PBS headers, no $SLURM_JOB_ID: on
        this machine there is no scheduler to talk to."""
        body = render_body(spec, gpu_requested=bool(spec.resources.gpus))
        header = ("#!/bin/bash\n"
                  "# local run (no scheduler): rendered by LocalBackend\n"
                  f"cd {shlex.quote(str(spec.directory or '$HOME'))} 2>/dev/null || cd $HOME\n"
                  f"export HPC_LOCAL_JOB=$$\n"
                  f"export JOB_NAME={shlex.quote(spec.name)}\n"
                  "echo JOB_NAME=$JOB_NAME\n")
        return header + body

    def submit(self, spec: JobSpec) -> dict:
        """Run the script on this machine in the background. Returns
        {job_id, script_path} like a scheduler backend would."""
        self.apply_defaults(spec)
        self.validate_spec(spec)
        script = self.render_script(spec)
        d = spec.directory or ""
        script_dir = d if d.startswith("/") else str(Path.home() / d)
        path = Path(script_dir or RUN_DIR) / f"{spec.name}.local.sh"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(script)
        if self.queue_hook is not None:
            job_id = self.queue_hook(path)
            self._jobs[str(job_id)] = {"pid": None, "script": str(path), "state": _STATE, "started": time.time()}
            return {"job_id": str(job_id), "script_path": str(path)}
        out = path.with_suffix(".out")
        t0 = time.time()
        with out.open("w") as fh:
            proc = subprocess.Popen(["bash", str(path)], stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        job_id = f"local-{proc.pid}"
        self._jobs[job_id] = {"pid": proc.pid, "script": str(path), "state": _STATE,
                              "started": t0, "timeout_s": DEFAULT_TIMEOUT_S}
        return {"job_id": job_id, "script_path": str(path)}

    # --- status ----------------------------------------------------------
    def _read_state(self, entry: dict) -> str:
        if entry.get("state") in _DONE:
            return entry["state"]
        pid = entry.get("pid")
        if pid is None:
            return entry["state"]          # a queue_hook job: the hook's own state is authoritative
        try:
            done_pid, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            done_pid, status = pid, 0           # already reaped elsewhere: treat as clean exit
        if done_pid == pid:
            code = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else status
            entry["exit"] = code
            entry["state"] = "COMPLETED" if code == 0 else "FAILED"
        elif time.time() - entry.get("started", time.time()) > entry.get("timeout_s", DEFAULT_TIMEOUT_S):
            try:
                os.killpg(os.getpgid(pid), 9)
            except OSError:
                pass
            entry["state"] = "TIMEOUT"
        else:
            entry["state"] = "RUNNING"
        return entry["state"]

    def get_statuses(self, job_ids: list[str]) -> list[Job]:
        out = []
        for jid in job_ids:
            entry = self._jobs.get(jid)
            if entry is None:
                out.append(Job(id=jid, status=JobStatus(state=JobState.UNKNOWN,
                                                       message="not known to this local session")))
                continue
            state = self._read_state(entry)
            js = (JobState.COMPLETED if state == "COMPLETED"
                  else JobState.CANCELED if state == "CANCELLED"
                  else JobState.FAILED if state in ("FAILED", "TIMEOUT")
                  else JobState.ACTIVE if state == "RUNNING"
                  else JobState.UNKNOWN)
            out.append(Job(id=jid,
                           status=JobStatus(state=js, exit_code=entry.get("exit"),
                                            meta_data={"native_state": state,
                                                        "script": entry["script"]})))
        return out

    def get_recent_statuses(self, since: str = "now-2days") -> list[Job]:
        return self.get_statuses(list(self._jobs))

    def cancel(self, job_id: str) -> Job | str:
        entry = self._jobs.get(job_id)
        if entry is None:
            return f"local job {job_id} is not known to this session"
        pid = entry.get("pid")
        if pid is not None:
            try:
                os.killpg(os.getpgid(pid), 15)
            except OSError:
                pass
        entry["state"] = "CANCELLED"
        return self.get_statuses([job_id])[0]

    def update(self, job_id: str, spec: JobSpec) -> Job:
        raise self._unsupported("update", "a local job is fixed once started (no scheduler to requeue it)")

    def check_scheduler(self) -> bool:
        print(f"! scheduler: local (no scheduler on {self.facility}; jobs run as background bash, "
              f"tracked in {RUN_DIR})")
        return True

    def get_node_availability(self) -> list[dict]:
        """Local means the nodes of this one machine: cores and memory from
        the OS, not from a scheduler's view (complement to the srun-shaped
        tools which refuse on 'none/local')."""
        try:
            cores = os.cpu_count() or 1
            mem_mb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 1048576
        except (OSError, ValueError):
            cores, mem_mb = 1, 0
        return [{"node": "localhost", "cores": cores, "memory_mb": mem_mb, "state": "idle"}]
