import json
import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT, local_run_command

LABEL = 'build tests are tools and binary paths come from the record (no hard-wired bin/lmp_mpi)'


def build_tests_are_tools_and_exe_path_from_the_record():
    """T4 of the machine-prep inventory: prose test conventions become tools
    (cp2k_smoke_build, lammps_smoke_build, mace_smoke_build), records_from_build
    writes one software_registry record from a build log + check result, and
    the fixed binary path comes from the record's exe_path (or the check
    result's binary), never a hard-wired bin/lmp_mpi / bin/raspa3 (the verlet
    lesson). The record uses the widened test_status.level enum (PROPOSAL)."""
    from hpc_codes import build_check, records, server

    # _binary_path: exe_path from the record, else the conventional name
    anon = {"install_path": "~/software/x/y", "env_script": "~/e.sh"}
    assert build_check._binary_path(anon, "lmp_mpi").endswith("/bin/lmp_mpi")
    rec = dict(anon, exe_path="~/weird/bin/lmp")
    assert build_check._binary_path(rec, "lmp_mpi").endswith("/weird/bin/lmp"), build_check._binary_path(rec, "lmp_mpi")

    # lammps_check_build and raspa_check_build use it, not the hard-coded path
    build = {"build_id": "lammps-9jul2026-metatomic-mpi-gpu-gcc", "code": "lammps",
             "version": "9 Jul 2026", "install_path": "~/software/mlip/2026.12/lammps-metatomic",
             "env_script": "~/software/mlip/2026.12/mlip_env.sh",
             "exe_path": "~/software/mlip/2026.12/bin/lmp_custom",
             "variant": {"exe": "other", "target": "gpu", "libs": ["ML-METATOMIC", "KSPACE"]}}
    with patch.object(build_check, "packs") as packs, \
            patch.object(build_check, "config") as cfg, \
            patch.object(build_check, "_run", lambda facility, body, timeout=120: [
                "ENV=ok", "BIN=" + str(pathlib.Path.home() / "software/mlip/2026.12/bin/lmp_custom"),
                "Simulator - 9 Jul 2026",
                "Installed packages:", "KSPACE ML-METATOMIC", "* Pair styles:", "metatomic"]):
        packs.resolve_build.return_value = build
        cfg.require_facility_configuration.return_value = None
        r = build_check.lammps_check_build("hokusai")
    assert r["ok"] and r["binary"].endswith("lmp_custom"), r

    # the smoke tools are served and built on the same _binary_path
    with patch.object(build_check, "config") as cfg, \
            patch.object(build_check, "packs") as packs, \
            patch.object(build_check, "_run", lambda facility, body, timeout=120: ["BIN=/x/lmp", "SMOKE=pass"]):
        packs.resolve_build.return_value = build
        cfg.require_facility_configuration.return_value = None
        s = build_check.smoke("hokusai", "lammps")
    assert s["passed"] and s["level"] == "smoke" and s["code"] == "lammps", s
    for code, want_level in (("cp2k", "smoke"), ("mace", "import"), ("raspa", "smoke")):
        with patch.object(build_check, "config") as cfg, \
                patch.object(build_check, "packs") as packs, \
                patch.object(build_check, "_run", lambda facility, body, timeout=120: ["BIN=/x", "SMOKE=pass"]):
            packs.resolve_build.return_value = dict(build, **{"code": code})
            cfg.require_facility_configuration.return_value = None
            s = build_check.smoke("hokusai", code)
        assert s["passed"] and s["level"] == want_level, s
    try:
        build_check.smoke("hokusai", "vasp")
    except ValueError:
        pass
    else:
        raise AssertionError("smoke() ran for a code without a smoke shape")

    # records_from_build: exe_path from the check result's binary
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HPC_RECORDS_USER_DIR"] = tmp
        try:
            cr = {"ok": True, "binary": "~/software/x/bin/lmp_custom", "version": "9 Jul 2026"}
            dry = server.records_from_build(
                "hokusai", "lammps-9jul2026-metatomic-mpi-gpu-gcc", "lammps", "9 Jul 2026",
                log_tail=["make ok", "Installed"], check_result=cr, toolchain="gcc 11.4, Open MPI",
                install_path="~/software/x", env_script="~/e.sh", test_level="smoke", dry_run=True)
            assert dry["dry_run"] and not dry["appended"] and dry["record"]["exe_path"].endswith("lmp_custom")
            assert dry["record"]["test_status"] == {"level": "smoke", "result": "pass",
                                                     "detail": "check_build passed; build log tail: 2 line(s)"}
            assert dry["record"]["default"] is False
            out = server.records_from_build(
                "hokusai", "lammps-9jul2026-metatomic-mpi-gpu-gcc", "lammps", "9 Jul 2026",
                log_tail=["make ok"], check_result=cr, toolchain="gcc 11.4, Open MPI",
                install_path="~/software/x", env_script="~/e.sh", test_level="smoke")
            assert out["build_id"] == "lammps-9jul2026-metatomic-mpi-gpu-gcc" or out.get("record")
            rows = records.query("hokusai", "software_registry", {"build_id": "lammps-9jul2026-metatomic-mpi-gpu-gcc"})
            assert rows and rows[0]["exe_path"].endswith("lmp_custom"), rows
            assert "smoke" == rows[0]["test_status"]["level"]
            # the record never uses the hard-coded paths
            assert "lmp_mpi" not in rows[0]["exe_path"]
            # no exe_path anywhere -> refuse (nothing is invented)
            try:
                server.records_from_build("hokusai", "b2", "lammps", "1", check_result={"ok": True})
            except ValueError as e:
                assert "exe_path" in str(e) or "binary" in str(e), e
            else:
                raise AssertionError("records_from_build invented a binary path")
            # bad test level -> refuse
            try:
                server.records_from_build("hokusai", "b3", "lammps", "1", check_result=cr,
                                          test_level="full-regression")
            except ValueError as e:
                assert "test_level" in str(e), e
            else:
                raise AssertionError("records_from_build accepted an unknown test level")
            # dry_run appends nothing
            before = records.query("hokusai", "software_registry", {})
            server.records_from_build("hokusai", "b4", "lammps", "1", check_result=cr, dry_run=True)
            assert records.query("hokusai", "software_registry", {}) == before
        finally:
            os.environ.pop("HPC_RECORDS_USER_DIR", None)

    # the smoke tools are served
    from hpc_codes.mcp_tools.testing import cp2k_smoke_build, lammps_smoke_build, mace_smoke_build
    for fn in (cp2k_smoke_build, lammps_smoke_build, mace_smoke_build):
        assert callable(fn) and fn.__doc__ and "never" in fn.__doc__.lower(), fn
