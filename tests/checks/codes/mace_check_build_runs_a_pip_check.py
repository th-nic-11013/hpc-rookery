import os
import pathlib
import shutil
import sys
import tempfile
from unittest.mock import patch

LABEL = "mace_check_build runs a pip check of the venv: metatrain[mace] pinning mace-torch below the installed one fails (L7-PIN)"


def _dist(site: pathlib.Path, name: str, version: str, requires=(), extras=()) -> None:
    d = site / f"{name.replace('-', '_')}-{version}.dist-info"
    d.mkdir()
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    lines += [f"Provides-Extra: {e}" for e in extras] + [f"Requires-Dist: {r}" for r in requires]
    (d / "METADATA").write_text("\n".join(lines) + "\n")


def mace_check_build_runs_a_pip_check():
    """L7-PIN (Spark, 2026-12-09): mace-torch 0.3.15 imported at S0, but metatrain 2026.4.1 pins
    mace-torch <0.3.15 in its mace extra, and L2's metatomic exports failed after a 13 h fine-tune.
    A fake venv: python is this interpreter with -S over a site folder of dist-info metadata (the
    Spark venv's versions) and a copy of packaging; the real shell command runs locally."""
    import packaging
    from hpc_codes import server
    from hpc_codes.mace import tools
    from checks.codes.mace_check_build_checks_the_venv_and_models import _local_run_with_exit
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(tools, "_run_with_exit", _local_run_with_exit), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOKUSAI_HOST": "localhost"}):
        tmp = pathlib.Path(tmp)
        site = tmp / "site"
        site.mkdir()
        shutil.copytree(pathlib.Path(packaging.__file__).parent, site / "packaging")
        bin_dir = tmp / "venv" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "python").write_text(
            '#!/bin/bash\ncase "$*" in *"import mace, torch"*) '
            'echo MACE=0.3.14; echo TORCH=2.14.1+cu132; echo CUDA=13.2; exit 0;; esac\n'
            f'PYTHONPATH={site} exec {sys.executable} -S "$@"\n')
        (bin_dir / "python").chmod(0o755)
        env = tmp / "venv" / "env.sh"
        env.write_text(f'export PATH={bin_dir}:$PATH\n')
        server.records_append("hokusai", "software_registry", {
            "build_id": "mace-0.3.14-fake", "facility": "hokusai", "code": "mace", "version": "0.3.14",
            "variant": {"exe": "other", "target": "gpu"}, "toolchain": "fake",
            "install_path": str(tmp / "venv"), "env_script": str(env), "data_dir": str(tmp),
            "test_status": {"level": "smoke", "result": "pass"}, "default": True, "date": "2026-12-10"})
        # the Spark venv's metadata (metatrain 2026.4.1's mace extra); a soap extra whose package is absent is
        # not installed, so its pin is not checked
        _dist(site, "metatrain", "2026.4.1", extras=("mace", "soap"),
              requires=('mace-torch<0.3.15,>=0.3.14; extra == "mace"', 'e3nn; extra == "mace"',
                        'featomic<0.7; extra == "soap"', 'torch>=2.1'))
        _dist(site, "e3nn", "0.4.4")
        _dist(site, "torch", "2.14.1")
        mace_dir = site / "mace_torch-0.3.15.dist-info"
        _dist(site, "mace-torch", "0.3.15")
        with patch.object(tools.packs, "pack_values", lambda f, code: {"MACE_MODELS": {}}):
            r = server.mace_check_build("hokusai", "mace-0.3.14-fake")
            assert not r["ok"] and r["deps_ok"] is False, r
            assert r["dependency_conflicts"] == [
                'metatrain 2026.4.1 requires mace-torch<0.3.15,>=0.3.14; extra == "mace", has 0.3.15'], r
            assert any(p.startswith("dependency conflicts in the venv") for p in r["problems"]), r["problems"]
            # pinned to 0.3.14 by hand (12-10): clean
            shutil.rmtree(mace_dir)
            _dist(site, "mace-torch", "0.3.14")
            r = server.mace_check_build("hokusai", "mace-0.3.14-fake")
            assert r["ok"] and r["deps_ok"] is True and r["dependency_conflicts"] == [], r
            # a base requirement not installed is a conflict, as in pip check
            shutil.rmtree(site / "torch-2.14.1.dist-info")
            r = server.mace_check_build("hokusai", "mace-0.3.14-fake")
            assert not r["ok"] and "requires torch>=2.1, not installed" in r["dependency_conflicts"][0], r
            _dist(site, "torch", "2.14.1")
            # no packaging in the venv: not checked, reported as null, not a problem
            shutil.rmtree(site / "packaging")
            r = server.mace_check_build("hokusai", "mace-0.3.14-fake")
            assert r["ok"] and r["deps_ok"] is None, r
