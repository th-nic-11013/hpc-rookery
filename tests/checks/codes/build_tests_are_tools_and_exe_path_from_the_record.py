import json
import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT, linux_shims, local_run_command

LABEL = 'build tests are tools and binary paths come from the record (no hard-wired bin/lmp_mpi)'


def build_tests_are_tools_and_exe_path_from_the_record():
    """T4 of the machine-prep inventory: prose test conventions become tools
    (cp2k_smoke_build, lammps_smoke_build, mace_smoke_build), records_from_build
    writes one software_registry record from a build log + check result, and
    the fixed binary path comes from the record's exe_path (or the check
    result's binary), never a hard-wired bin/lmp_mpi / bin/raspa3 (the verlet
    lesson). The record uses the schema's test_status.level enum."""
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

    # the smoke tools, in a real bash against stand-in binaries: a pass only when
    # the program did the thing, at the level that thing is worth
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "env.sh").write_text(f"export PATH={tmp}:$PATH\n")

        def exe(name, text):
            (tmp / name).write_text("#!/bin/bash\n" + text)
            (tmp / name).chmod(0o755)
            return str(tmp / name)

        good = {
            "cp2k": ('[ "$1" = --version ] && echo " CP2K version 2026.2"\n', "version"),
            "lammps": (f'grep -q "pair_style lj/cut" "$2" && echo ran >> {tmp}/ran && pwd > {tmp}/cwd && '
                       'echo "Loop time of 0.1" > log.lammps\n', "smoke"),
            "mace": (f'[ "$1" = -c ] && echo "$2" > {tmp}/imported\n', "import"),
            "raspa": ("exit 1\n", "none"),
        }
        tool = {"cp2k": server.cp2k_smoke_build, "lammps": server.lammps_smoke_build,
                "mace": server.mace_smoke_build, "raspa": lambda f: build_check.smoke(f, "raspa")}
        shims = linux_shims(tmp / "shims")      # timeout on macOS
        with patch.dict(os.environ, {"PATH": shims + os.pathsep + os.environ["PATH"]}), \
                patch.object(build_check, "config"), patch.object(build_check, "packs") as packs, \
                patch.object(build_check, "run_command", local_run_command):
            for code, (script, level) in good.items():
                name = "python" if code == "mace" else f"{code}-bin"
                made = {"build_id": f"{code}-x", "env_script": str(tmp / "env.sh"), "install_path": str(tmp)}
                if code != "mace":                    # mace: the env's own python
                    made["exe_path"] = str(tmp / name)
                packs.resolve_build.return_value = made
                path = exe(name, script)
                s = tool[code]("hokusai")
                assert s["passed"] and s["level"] == level and s["binary"] == path, (code, s)
                if code == "raspa":
                    continue                          # nothing is run for it
                exe(name, "exit 0\n" if code != "mace" else "exit 1\n")
                s = tool[code]("hokusai")             # starts but does not do the thing
                assert not s["passed"] and s["warnings"], (code, s)
                (tmp / name).unlink()
                if code != "mace":
                    s = tool[code]("hokusai")
                    assert not s["passed"] and s["binary"] is None, (code, s)
        assert (tmp / "ran").is_file() and "torch, mace" in (tmp / "imported").read_text()
        assert not pathlib.Path((tmp / "cwd").read_text().strip()).exists(), "the scratch folder was left behind"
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
                install_path="~/software/x", env_script="~/e.sh", test_level="smoke", dry_run=True, target="gpu")
            assert dry["dry_run"] and not dry["appended"] and dry["record"]["exe_path"].endswith("lmp_custom")
            assert dry["record"]["test_status"] == {"level": "smoke", "result": "pass",
                                                     "detail": "check_build passed; build log tail: 2 line(s)"}
            assert dry["record"]["default"] is False and dry["record"]["variant"]["target"] == "gpu"
            # no level said and none shown: not tested. A smoke result keeps its own level.
            unsaid = server.records_from_build("hokusai", "b0", "lammps", "1", check_result=cr, dry_run=True,
                                               target="cpu")
            assert unsaid["record"]["test_status"]["level"] == "none", unsaid
            shown = {**cr, "level": "version"}
            kept = server.records_from_build("hokusai", "b0", "cp2k", "1", check_result=shown, dry_run=True,
                                             target="cpu")
            assert kept["record"]["test_status"]["level"] == "version", kept
            for bad, why in (({"check_result": shown, "test_level": "h2o-32", "target": "cpu"}, "check showed"),
                             ({"check_result": cr}, "target must")):
                try:
                    server.records_from_build("hokusai", "b5", "cp2k", "1", **bad)
                except ValueError as e:
                    assert why in str(e), e
                else:
                    raise AssertionError(f"records_from_build accepted {bad}")
            out = server.records_from_build(
                "hokusai", "lammps-9jul2026-metatomic-mpi-gpu-gcc", "lammps", "9 Jul 2026",
                log_tail=["make ok"], check_result=cr, toolchain="gcc 11.4, Open MPI",
                install_path="~/software/x", env_script="~/e.sh", test_level="smoke", target="gpu")
            assert out["build_id"] == "lammps-9jul2026-metatomic-mpi-gpu-gcc" or out.get("record")
            rows = records.query("hokusai", "software_registry", {"build_id": "lammps-9jul2026-metatomic-mpi-gpu-gcc"})
            assert rows and rows[0]["exe_path"].endswith("lmp_custom"), rows
            assert "smoke" == rows[0]["test_status"]["level"]
            # the record never uses the hard-coded paths
            assert "lmp_mpi" not in rows[0]["exe_path"]
            # no exe_path anywhere -> refuse (nothing is invented)
            try:
                server.records_from_build("hokusai", "b2", "lammps", "1", check_result={"ok": True}, target="cpu")
            except ValueError as e:
                assert "exe_path" in str(e) or "binary" in str(e), e
            else:
                raise AssertionError("records_from_build invented a binary path")
            # bad test level -> refuse
            try:
                server.records_from_build("hokusai", "b3", "lammps", "1", check_result=cr,
                                          test_level="full-regression", target="cpu")
            except ValueError as e:
                assert "test_level" in str(e), e
            else:
                raise AssertionError("records_from_build accepted an unknown test level")
            # dry_run appends nothing
            before = records.query("hokusai", "software_registry", {})
            server.records_from_build("hokusai", "b4", "lammps", "1", check_result=cr, dry_run=True, target="cpu")
            assert records.query("hokusai", "software_registry", {}) == before
        finally:
            os.environ.pop("HPC_RECORDS_USER_DIR", None)

    # the smoke tools are served
    from hpc_codes.mcp_tools.testing import cp2k_smoke_build, lammps_smoke_build, mace_smoke_build
    for fn in (cp2k_smoke_build, lammps_smoke_build, mace_smoke_build):
        assert callable(fn) and fn.__doc__ and "never" in fn.__doc__.lower(), fn
