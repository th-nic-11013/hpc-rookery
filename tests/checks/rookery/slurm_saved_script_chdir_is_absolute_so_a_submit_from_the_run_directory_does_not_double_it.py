import os
import pathlib
import subprocess
import tempfile
from unittest.mock import patch

from hpc_agent_core.models import JobSpec

LABEL = 'Slurm saved script has an absolute --chdir, so sbatch from the run directory does not double it'


def slurm_saved_script_chdir_is_absolute_so_a_submit_from_the_run_directory_does_not_double_it():
    """submit_job rendered directory ~/runs/fleet as --chdir=runs/fleet. A
    saved script submitted from inside the run directory (a chain script
    does this) resolved it there: <home>/runs/fleet/runs/fleet, the doubled
    path of the 12-09 wc/wd-r5 jobs (gap TG-AL30). submit() now asks the
    login node for $HOME and writes --chdir, and a $HOME-relative --output,
    absolute. Without a known home the spelling stays relative.
    """
    from hpc_agent_core.compute.slurm import SlurmBackend

    with tempfile.TemporaryDirectory() as tmp:
        home = pathlib.Path(tmp).resolve() / "home"
        (home / "runs" / "fleet").mkdir(parents=True)
        (home / "agent" / "jobs").mkdir(parents=True)
        bin_dir = home / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "sbatch"
        fake.write_text('#!/bin/bash\necho 4242\n')
        fake.chmod(0o755)
        env = {**os.environ, "HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}"}

        def run_here(facility, cmd, timeout=None):
            out = subprocess.run(["bash", "-c", 'cd "$HOME" && ' + cmd], env=env,
                                 capture_output=True, text=True, timeout=60)
            if out.returncode:
                raise RuntimeError(out.stderr or out.stdout)
            return out.stdout

        def save(facility, path, content):
            saved = home / path
            saved.write_text(content)
            return str(saved)

        backend = SlurmBackend("test", nodes_always_explicit=True)
        spec = JobSpec(name="fleet", executable="true", directory="~/runs/fleet",
                       stdout_path="~/runs/fleet/fleet.out", attributes={"queue_name": "test"})
        with patch("hpc_agent_core.compute.slurm.write_remote_file", side_effect=save), \
                patch("hpc_agent_core.compute.slurm.run_command", side_effect=run_here):
            result = backend.submit(spec)
        saved = pathlib.Path(result["script_path"]).read_text()
        run_dir = home / "runs" / "fleet"
        assert f"#SBATCH --chdir={run_dir}" in saved, saved
        assert f"#SBATCH --output={run_dir}/fleet.out" in saved, saved
        # Resolved from inside the run directory, as Slurm does for a relative path:
        chdir = [ln.split("=", 1)[1] for ln in saved.splitlines() if ln.startswith("#SBATCH --chdir=")][0]
        assert os.path.join(str(run_dir), chdir) == str(run_dir), chdir

        # Home unknown (not absolute): the relative spelling is kept.
        assert "#SBATCH --chdir=runs/fleet" in backend.render_script(spec)
