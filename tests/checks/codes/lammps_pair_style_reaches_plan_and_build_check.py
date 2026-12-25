import json
import os
import pathlib
import tempfile
from unittest.mock import patch
from checks._common import ROOT, linux_shims, local_run_command, no_user_config

LABEL = 'the lammps pack names its pair style; launch_plan returns it and the build checks require it'

FIX = ROOT / "tests" / "fixtures" / "build_check"

#: `lmp -h` of a KOKKOS CUDA + ML-IAP + PYTHON build, cut to what parse_lammps_help reads
MLIAP_HELP = ["Large-scale Atomic/Molecular Massively Parallel Simulator - 22 Jul 2025 - Update 1",
              "KOKKOS package API: CUDA Serial",
              "Installed packages:", "", "EXTRA-COMPUTE EXTRA-FIX KOKKOS KSPACE MANYBODY ML-IAP MOLECULE",
              "PYTHON RIGID", "",
              "List of individual style options included in this LAMMPS executable", "",
              "* Pair styles:", "", "lj/cut lj/cut/kk mliap mliap/kk python", "",
              "* Fix styles:", "", "nve"]


def lammps_pair_style_reaches_plan_and_build_check():
    """A facility runs MACE in LAMMPS with pair_style metatomic or with pair_style
    mliap unified (KOKKOS + ML-IAP + PYTHON). The lammps pack declares
    LAMMPS_PAIR_STYLE and LAMMPS_RUN_ARGS and every facility with a lammps pack
    sets them; launch_plan returns `pair_style` for code lammps and mace (null
    without a lammps pack) and puts LAMMPS_RUN_ARGS in job_spec.arguments; a
    pack whose runs live on its GPU partition plans the GPU run by default;
    lammps_check_build and lammps_smoke_build require the facility's pair style
    (mliap: the pair style and its three packages), and the smoke skips the LJ
    melt, at level "version", when KOKKOS has only the CUDA backend."""
    from hpc_codes import build_check, launch, packs, server

    # the pack declares both names and every public facility with a lammps pack sets a known style
    declared = json.loads((ROOT / "codes" / "lammps" / "pack.json").read_text())["values"]
    assert {"LAMMPS_PAIR_STYLE", "LAMMPS_RUN_ARGS"} <= set(declared), sorted(declared)
    seen = []
    for values in sorted((ROOT / "facilities").glob("*/codes/lammps/values.json")):
        v = json.loads(values.read_text())
        assert v.get("LAMMPS_PAIR_STYLE") in build_check.PAIR_STYLES, (values, v.get("LAMMPS_PAIR_STYLE"))
        assert "LAMMPS_RUN_ARGS" in v, values
        seen.append(values.parts[-4])
    assert "hokusai" in seen, seen
    hok = packs.pack_values("hokusai", "lammps")
    assert hok["LAMMPS_PAIR_STYLE"] == "metatomic" and hok["LAMMPS_RUN_ARGS"] is None, hok

    env = {k: v for k, v in os.environ.items()
           if k not in ("HOKUSAI_HOST", "HPC_RECORDS_ROOT", "HPC_SUBMIT_GUARD")}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp, "HOME": tmp}):
        base = {"facility": "hokusai", "toolchain": "gcc", "install_path": "~/software/mlip/2026.10",
                "env_script": "~/software/mlip/2026.10/mlip_env.sh", "default": True, "date": "2026-10-15",
                "test_status": {"level": "none", "result": "pass"}}
        server.records_append("hokusai", "software_registry", [
            {**base, "build_id": "lammps-4jul2026-metatomic-mpi-cpu-gcc", "code": "lammps",
             "version": "4 Jul 2026", "variant": {"exe": "other", "target": "cpu"}},
            {**base, "build_id": "lammps-22jul2025-kokkos-mliap-cuda", "code": "lammps", "default": False,
             "version": "22 Jul 2025", "variant": {"exe": "other", "target": "gpu"}},
            {**base, "build_id": "mace-0.3.14-venv-gpu-uv", "code": "mace", "version": "0.3.14",
             "variant": {"exe": "other", "target": "gpu"}}])
        water = {"label": "H2O-32", "atoms": 96}

        # HOKUSAI: metatomic, no run switches, the CPU plan unless device="gpu"
        p = server.launch_plan("hokusai", "lammps", "md_step", water)
        assert p["pair_style"] == "metatomic" and "arguments" not in p["job_spec"], p
        assert "gpus" not in p["job_spec"]["resources"], p["job_spec"]
        m = server.launch_plan("hokusai", "mace", "train", {"atoms": 96})
        assert m["pair_style"] == "metatomic", m.get("pair_style")

        # an mliap facility: KOKKOS switches in the arguments, its lammps partition is its GPU one
        real = packs.pack_values

        def mliap_values(facility, code):
            v = dict(real(facility, code))
            if code == "lammps":
                v.update(LAMMPS_PAIR_STYLE="mliap", LAMMPS_RUN_ARGS="-k on g 1 -sf kk -pk kokkos newton on neigh half",
                         LAMMPS_PARTITION="gpu_i", LAMMPS_GPU={**v["LAMMPS_GPU"], "partition": "gpu_i",
                                                                "build_id": "lammps-22jul2025-kokkos-mliap-cuda"},
                         LAMMPS_EXE={"lammps-22jul2025-kokkos-mliap-cuda": "~/software/mlip/2026.10/bin/lmp"})
            return v
        with patch.object(packs, "pack_values", mliap_values):
            g = server.launch_plan("hokusai", "lammps", "md_step", water)
            assert g["pair_style"] == "mliap", g.get("pair_style")
            assert g["job_spec"]["arguments"] == ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos",
                                                  "newton", "on", "neigh", "half"], g["job_spec"]
            assert g["layout"].get("device") == "gpu" and g["job_spec"]["resources"]["gpus"] == 1, g["layout"]
            assert g["build"]["build_id"] == "lammps-22jul2025-kokkos-mliap-cuda", g["build"]
            assert server.launch_plan("hokusai", "mace", "train", {"atoms": 96})["pair_style"] == "mliap"
            assert build_check.lammps_pair_style("hokusai") == "mliap"

        def no_lammps(facility, code):
            if code == "lammps":
                raise ValueError("hokusai has not opted into the lammps code pack")
            return real(facility, code)
        with patch.object(packs, "pack_values", no_lammps):
            assert server.launch_plan("hokusai", "mace", "train", {"atoms": 96})["pair_style"] is None
            assert launch.pair_style("hokusai") is None

    # lammps_verdict per pair style
    build = {"build_id": "lammps-22jul2025-kokkos-mliap-cuda", "version": "22 Jul 2025",
             "variant": {"libs": ["KOKKOS", "ML-IAP", "PYTHON"]}}
    lines = ["ENV=ok", "BIN=/home/u/.conda/envs/mace/bin/lmp"] + MLIAP_HELP
    r = build_check.lammps_verdict(build, lines, "mliap")
    assert r["ok"] and r["pair_style"] == "mliap" and r["pair_style_ok"], r
    assert not r["pair_metatomic"], r                       # kept for old callers, and honest
    r = build_check.lammps_verdict(dict(build, variant={}), [l.replace("PYTHON RIGID", "RIGID") for l in lines],
                                   "mliap")
    assert not r["ok"] and not r["pair_style_ok"] and "PYTHON" in " ".join(r["warnings"]), r
    r = build_check.lammps_verdict(build, [l.replace(" mliap mliap/kk", "") for l in lines], "mliap")
    assert not r["ok"] and not r["pair_style_ok"], r
    r = build_check.lammps_verdict(build, lines, "metatomic")
    assert not r["ok"] and not r["pair_style_ok"], r       # the metatomic facility's build must have metatomic
    meta = (FIX / "hokusai_lammps_cpu_d3.txt").read_text().splitlines()
    mbuild = {"build_id": "lammps-4jul2026-metatomic-d3-mpi-cpu-gcc", "version": "4 Jul 2026", "variant": {}}
    assert build_check.lammps_verdict(mbuild, meta)["pair_style_ok"]
    r = build_check.lammps_verdict(mbuild, meta, "mliap")
    assert not r["ok"] and not r["pair_style_ok"], r

    # lammps_smoke_build in a real bash, against a stand-in `lmp`
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "env.sh").write_text(f"export PATH={tmp}:$PATH\n")
        (tmp / "help.txt").write_text("\n".join(MLIAP_HELP) + "\n")
        lmp = tmp / "lmp"

        def stand_in(api):
            lmp.write_text("#!/bin/bash\n"
                           f'if [ "$1" = -h ]; then sed "s/^KOKKOS package API:.*/KOKKOS package API: {api}/" '
                           f'{tmp}/help.txt; exit 0; fi\n'
                           f'echo ran >> {tmp}/ran; echo "Loop time of 0.1" > log.lammps\n')
            lmp.chmod(0o755)
        made = {"build_id": "lammps-x", "env_script": str(tmp / "env.sh"), "install_path": str(tmp),
                "exe_path": str(lmp)}
        shims = linux_shims(tmp / "shims")
        with patch.dict(os.environ, {"PATH": shims + os.pathsep + os.environ["PATH"]}), \
                patch.object(build_check, "config"), patch.object(build_check, "packs") as bp, \
                patch.object(build_check, "run_command", local_run_command):
            bp.resolve_build.return_value = made
            bp.pack_values.return_value = {"LAMMPS_PAIR_STYLE": "mliap"}
            stand_in("CUDA")                                   # CUDA only: no LJ, level version
            s = server.lammps_smoke_build("anywhere")
            assert s["passed"] and s["level"] == "version" and s["pair_style_ok"], s
            assert "skipped" in " ".join(s["warnings"]) and not (tmp / "ran").exists(), s
            stand_in("CUDA Serial")                            # a host backend: the LJ melt runs
            s = server.lammps_smoke_build("anywhere")
            assert s["passed"] and s["level"] == "smoke" and (tmp / "ran").is_file(), s
            bp.pack_values.return_value = {"LAMMPS_PAIR_STYLE": "metatomic"}
            s = server.lammps_smoke_build("anywhere")          # ran, but this binary has no metatomic
            assert not s["passed"] and not s["pair_style_ok"] and s["warnings"], s
