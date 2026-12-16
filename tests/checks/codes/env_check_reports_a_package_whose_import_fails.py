import os
import pathlib
import stat
import sys
import tempfile

LABEL = "env_check imports each installed package in the env's interpreter; one whose library does not load is not ok (VL-10)"


def env_check_reports_a_package_whose_import_fails():
    """VL-10 (mace-basic): metatensor-torch was reported ok from its metadata alone while
    libmetatensor_torch.so did not load against torch 2.6.0+cu126. The check now runs a real
    `import` in a child of the checked interpreter: a failing import makes the package and the whole
    check not ok, with the loader error, and no install plan (a reinstall would not fix it)."""
    from hpc_codes import env

    with tempfile.TemporaryDirectory() as t:
        site = pathlib.Path(t) / "site"
        for name, body in (("goodpkg", "X = 1\n"),
                           ("badpkg", "raise ImportError('libmetatensor_torch.so: cannot open shared object file')\n")):
            (site / name).mkdir(parents=True)
            (site / name / "__init__.py").write_text(body)
            di = site / f"{name}-1.0.dist-info"
            di.mkdir()
            (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
            (di / "RECORD").write_text(f"{name}/__init__.py,,\n")
        py = pathlib.Path(t) / "python"
        py.write_text(f'#!/bin/bash\nPYTHONPATH={site} exec {sys.executable} "$@"\n')
        py.chmod(py.stat().st_mode | stat.S_IEXEC)
        old = os.environ.get("HPC_ENV_NO_INDEX")
        os.environ["HPC_ENV_NO_INDEX"] = "1"
        try:
            r = env.check("x", ["goodpkg==1.0", "badpkg==1.0"], target="local", python=str(py))
        finally:
            if old is None:
                os.environ.pop("HPC_ENV_NO_INDEX", None)
            else:
                os.environ["HPC_ENV_NO_INDEX"] = old
    rows = {p["dist"]: p for p in r["packages"]}
    assert rows["goodpkg"]["ok"] and rows["goodpkg"]["import_ok"] is True, rows
    bad = rows["badpkg"]
    assert not bad["ok"] and bad["import_ok"] is False, bad
    assert "libmetatensor_torch.so" in bad["import_error"], bad
    assert r["ok"] is False and r["broken"] == ["badpkg==1.0"] and r["plan"] is None, r
