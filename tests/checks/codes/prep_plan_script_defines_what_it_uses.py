import pathlib
import re
import subprocess
import tempfile
from checks._common import ROOT

LABEL = 'a prep plan script sets its own JOBS and PREFIX and stops at the first failure'


def prep_plan_script_defines_what_it_uses():
    """The routes use $JOBS, $PREFIX and $INSTALL, which nothing set: `make -j
    $JOBS` ran with no limit, and a failed step did not stop the next. The
    signed script now begins by setting them (so the notice shows them) and
    with `set -eu`, which also stops on a variable only the site can give."""
    from hpc_codes import machine_probe, server

    for name in ("verlet-2xP100", "hokusai-login", "mac-arm64", "dgx-spark-gb10"):
        machine = machine_probe.parse((ROOT / "tests" / "fixtures" / "machine_probe" / f"{name}.scan")
                                      .read_text().splitlines())
        for code in ("cp2k", "lammps", "mace"):
            p = server.prep_plan("test", code, machine)
            if not p["script"]:
                continue
            head = p["script"].splitlines()[:4]
            assert head[0] == "set -eu" and head[1] == f"JOBS={p['cores']}", (name, code, head)
            assert head[2] == f'PREFIX="$HOME/software/{code}-{p["version"]}"', head
            assert head[3] == 'INSTALL="$PREFIX"' and p["script"].rstrip("\n") in p["notice"], head
            # in a real bash: the header alone leaves every common variable set
            with tempfile.TemporaryDirectory() as tmp:
                body = "\n".join(head) + '\necho "$JOBS $PREFIX $INSTALL"\nfalse\ntouch ran-on\n'
                done = subprocess.run(["bash", "-c", body], cwd=tmp, env={"HOME": tmp}, capture_output=True,
                                      text=True)
                assert done.returncode != 0 and str(p["cores"]) in done.stdout, (done.stdout, done.stderr)
                assert not (pathlib.Path(tmp) / "ran-on").exists()
            assert not re.search(r"\{(JOBS|version)\}", p["script"]), p["script"]
