import subprocess
from unittest.mock import patch
from checks._common import ROOT

LABEL = 'lammps_check_build and raspa_check_build read HOKUSAI builds as they are'

FIX = ROOT / "tests" / "fixtures" / "build_check"
LAMMPS = {"build_id": "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc", "code": "lammps",
          "version": "4 Jul 2026", "install_path": "~/software/mlip/2026.10/lammps-cpu-d3",
          "env_script": "~/software/mlip/2026.10/mlip_env.sh",
          "variant": {"exe": "other", "target": "cpu",
                      "libs": ["EXTRA-PAIR", "KSPACE", "ML-METATOMIC", "OPENMP", "PLUMED"]}}
RASPA = {"build_id": "raspa3-3.0.30-other-cpu-rpm", "code": "raspa", "version": "3.0.30",
         "install_path": "~/software/mlip/2026.10/raspa3/root/usr",
         "env_script": "~/software/mlip/2026.10/raspa3/raspa3_env.sh"}


def build_checks_read_lammps_and_raspa_builds():
    """kairo's E0 needs a build check per code (it had cp2k only). On the
    login-node output recorded live (2026-11-30), the D3 LAMMPS build and
    RASPA 3.0.30 pass; a recorded package the binary lacks (e.g. MC for a
    MACE GCMC), an unresolved library, another version, a binary without
    pair_style metatomic, or a RASPA without its RPM version each fail.
    The probe is valid shell, and the tools are served."""
    from hpc_codes import build_check as b
    lines = (FIX / "hokusai_lammps_cpu_d3.txt").read_text().splitlines()
    r = b.lammps_verdict(LAMMPS, lines)
    assert r["ok"] and r["version"] == "4 Jul 2026" and r["pair_metatomic"], r
    assert "MC" not in r["packages"] and "EXTRA-PAIR" in r["packages"], r["packages"]
    bad = dict(LAMMPS, variant=dict(LAMMPS["variant"], libs=LAMMPS["variant"]["libs"] + ["MC"]))
    r = b.lammps_verdict(bad, lines)
    assert not r["ok"] and r["missing_packages"] == ["MC"], r
    r = b.lammps_verdict(LAMMPS, lines + ["MISSING=libtorch_cpu.so => not found"])
    assert not r["ok"] and r["missing_libs"] == ["libtorch_cpu.so"], r
    r = b.lammps_verdict(dict(LAMMPS, version="2 Aug 2023"), lines)
    assert not r["ok"] and r["warnings"], r
    r = b.lammps_verdict(LAMMPS, [l.replace("metatomic", "lj/cut") for l in lines])
    assert not r["ok"] and not r["pair_metatomic"], r

    # LAMMPS 30 Sep 2026 renamed the line after the package list ("Lists of
    # individual styles ..."): the list must stop there, not run into the styles
    h = b.parse_lammps_help((FIX / "verlet_lammps_30sep2026_help.txt").read_text().splitlines())
    assert h["version"] == "30 Sep 2026" and "metatomic" in h["pair_styles"], h["version"]
    assert h["packages"] == ["EXTRA-COMPUTE", "EXTRA-DUMP", "EXTRA-FIX", "EXTRA-PAIR", "KSPACE", "MC",
                             "ML-METATOMIC", "MOLECULE", "OPENMP", "RIGID"], h["packages"]

    lines = (FIX / "hokusai_raspa3.txt").read_text().splitlines()
    r = b.raspa_verdict(RASPA, lines)
    assert r["ok"] and r["version"] == "3.0.30" and r["raspa_dir_ok"], r
    r = b.raspa_verdict(RASPA, [l for l in lines if not l.startswith("RPMVER=")])
    assert not r["ok"] and r["warnings"], r
    r = b.raspa_verdict(RASPA, [l.replace("SHARE=ok", "SHARE=missing") for l in lines])
    assert not r["ok"], r

    # the probe the tools send is valid shell
    for build, cmd in ((LAMMPS, '"$b" -h | head -400'), (RASPA, "true")):
        body = b._probe_body(b._home_path(build["env_script"]),
                             b._home_path(build["install_path"] + "/bin/x"), cmd)
        subprocess.run(["bash", "-n", "-c", body], check=True)
    # and served, with a facility argument first
    from hpc_codes import mcp_tools
    names = {f.__name__ for f in mcp_tools.TOOLS} if mcp_tools.TOOLS else set()
    if not names:
        mcp_tools.load()
        names = {f.__name__ for f in mcp_tools.TOOLS}
    assert {"lammps_check_build", "raspa_check_build"} <= names, names
