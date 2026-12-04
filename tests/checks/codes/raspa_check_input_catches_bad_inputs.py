import json
import os
import pathlib
import shutil
import tempfile
from unittest.mock import patch
from checks._common import ROOT, local_run_command, no_user_config

LABEL = 'raspa_check_input catches bad RASPA3 inputs before submit'

FIX = ROOT / "tests" / "fixtures" / "raspa_input"


def _edit(folder: pathlib.Path, name: str, fn):
    p = folder / name
    data = json.loads(p.read_text())
    fn(data)
    p.write_text(json.dumps(data, indent=2))


def raspa_check_input_catches_bad_inputs():
    """kairo N6 (live-gcmc-1 S2): RASPA had no input check, so §10 rule 3
    ("dry run passes") could not pass. On three input folders that ran on
    HOKUSAI (GCMC 2x2x2, a 1x1x1 placement box at a 6 A cutoff, TMMC) the
    check passes clean; each planted fault fails it with its own message: bad
    JSON, an undefined pseudo atom in a molecule or a CIF, a box under twice
    the cutoff, a GCMC swap with no pressure, TMMC without its range, unusable
    cycles or moves, a missing molecule file. The dry run's real shell runs
    against a fake raspa3 build: it gets the 0+0+1-cycle copy, reports raspa3's
    own error, settles a file RASPA_DIR supplies, and leaves no scratch folder."""
    from hpc_codes import raspa_input, server
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)

        def case(name: str) -> pathlib.Path:
            d = tmp / f"{name}-{len(list(tmp.iterdir()))}"
            shutil.copytree(FIX / name, d)
            return d

        def check(d, **kw):
            return server.raspa_check_input("hokusai", str(d), local=True, **kw)

        def fails(d, *words):
            r = check(d)
            assert not r["ok"] and any(all(w in e for w in words) for e in r["errors"]), (words, r)
            return r

        # the inputs that ran: clean
        for name in ("gcmc", "placement", "tmmc"):
            r = check(FIX / name)
            assert r["ok"] and r["errors"] == [] and r["warnings"] == [], (name, r)
            assert r["dry_run"] is None and r["summary"]["components"] == ["water"], r
        r = check(FIX / "placement")
        assert r["summary"]["systems"][0]["min_width_A"] == 12.009, r   # rhombohedral prim cell, cut6
        assert r["summary"]["systems"][0]["atoms"] == 114, r
        assert check(FIX / "gcmc")["summary"]["systems"][0]["atoms"] == 3648

        # JSON syntax
        d = case("gcmc")
        (d / "simulation.json").write_text((d / "simulation.json").read_text().replace('"Systems"', 'Systems', 1))
        fails(d, "simulation.json: not valid JSON", "line")
        # a molecule atom the force field does not define
        d = case("gcmc")
        (d / "water.json").write_text((d / "water.json").read_text().replace('"Ow"', '"OW"'))
        fails(d, "water.json", "'OW'", "not in force_field.json")
        # a CIF label the force field does not define (trailing digits are dropped first)
        d = case("gcmc")
        cif = (d / "UiO-66.cif").read_text()
        (d / "UiO-66.cif").write_text(cif.replace("\nZr ", "\nZr1 ").replace("\nO_mu3 ", "\nOmu3 "))
        r = fails(d, "UiO-66.cif", "'Omu3'", "not a pseudo atom")
        assert not any("Zr1" in e for e in r["errors"]), r
        # minimum image: the 2x2x2 conventional box at 1x1x1 (20.8 A < 24 A)
        d = case("gcmc")
        _edit(d, "simulation.json", lambda s: s["Systems"][0].update(NumberOfUnitCells=[1, 1, 1]))
        fails(d, "20.80 A wide", "twice the cutoff (24 A)")
        # the placement box at a 12 A cutoff
        d = case("placement")
        _edit(d, "force_field.json", lambda f: f.update(CutOffVDW=12.0, CutOffCoulomb=12.0))
        fails(d, "12.01 A wide", "(24 A)")
        # GCMC swaps with no pressure
        d = case("gcmc")
        _edit(d, "simulation.json", lambda s: s["Systems"][0].pop("ExternalPressure"))
        fails(d, "CFCMC_CBMC_SwapProbability", "no positive ExternalPressure")
        # TMMC without its macrostate range
        d = case("tmmc")
        _edit(d, "simulation.json", lambda s: s["Systems"][0].pop("MacroStateMaximumNumberOfMolecules"))
        fails(d, "TMMC needs MacroStateMinimumNumberOfMolecules")
        # cycles, moves, molecules created
        d = case("gcmc")
        _edit(d, "simulation.json", lambda s: s.update(NumberOfCycles=0, PrintEvery=0))
        r = fails(d, "NumberOfCycles 0")
        assert any(e.startswith("PrintEvery 0") for e in r["errors"]), r
        d = case("placement")
        _edit(d, "simulation.json", lambda s: s["Components"][0].update(
            TranslationProbability=0, RotationProbability=0, ReinsertionProbability=-0.5,
            CreateNumberOfMolecules=2.5))
        r = fails(d, "no move has a probability above 0")
        assert any("ReinsertionProbability -0.5" in e for e in r["errors"]), r
        assert any("CreateNumberOfMolecules 2.5" in e for e in r["errors"]), r
        # a missing molecule file
        d = case("gcmc")
        (d / "water.json").unlink()
        r = fails(d, "water.json: not in the folder")
        # warnings only: a charged framework, a report past production
        d = case("gcmc")
        _edit(d, "force_field.json", lambda f: next(
            a for a in f["PseudoAtoms"] if a["name"] == "Zr").update(charge=2.5))
        _edit(d, "simulation.json", lambda s: s.update(PrintEvery=200000))
        r = check(d)
        assert r["ok"], r
        assert any("net charge is" in w for w in r["warnings"]), r
        assert any("PrintEvery 200000" in w for w in r["warnings"]), r

        # the dry run's copy: 0+0+1 cycles, few molecules
        sim = json.loads((FIX / "placement" / "simulation.json").read_text())
        dry = raspa_input.dry_simulation(sim)
        assert (dry["NumberOfInitializationCycles"], dry["NumberOfEquilibrationCycles"],
                dry["NumberOfCycles"], dry["PrintEvery"]) == (0, 0, 1, 1), dry
        assert dry["Components"][0]["CreateNumberOfMolecules"] == 8, dry
        sim["Components"][0]["CreateNumberOfMolecules"] = 950
        assert raspa_input.dry_simulation(sim)["Components"][0]["CreateNumberOfMolecules"] == 10

        try:
            check(FIX / "gcmc", dry_run=True)
        except ValueError as e:
            assert "upload" in str(e), e
        else:
            raise AssertionError("local + dry_run must refuse")

        # on the cluster (a local bash): the files read with one cat, the dry run with a fake raspa3
        install = tmp / "raspa3" / "root" / "usr"
        (install / "bin").mkdir(parents=True)
        (install / "bin" / "raspa3").write_text(
            '#!/bin/bash\n'
            # raspa3 reads simulation.json in the cwd; the check must hand it the cut copy
            'grep -q \'"NumberOfCycles": 1,\' simulation.json || { echo "not the dry-run copy" >&2; exit 9; }\n'
            '[ -f water.json ] || [ -f "$RASPA_DIR/molecules/water.json" ] || '
            '{ echo "terminate called after throwing an instance of \'std::runtime_error\'" >&2; '
            'echo "  what():  molecule file water.json not found" >&2; exit 134; }\n'
            'grep -q BADKEY simulation.json && { echo "terminate called after throwing" >&2; '
            'echo "  what():  unknown keyword BADKEY" >&2; exit 134; }\n'
            'mkdir -p output; echo "Simulation finished!" > output/output_298_0.txt; echo "RASPA 3.0.30"\n')
        (install / "bin" / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')   # not on macOS
        for f in (install / "bin").iterdir():
            f.chmod(0o755)
        share = tmp / "raspa3" / "share"
        (share / "molecules").mkdir(parents=True)
        env = tmp / "raspa3" / "raspa3_env.sh"
        env.write_text(f'export PATH={install / "bin"}:$PATH\nexport RASPA_DIR={share}\n')
        scratch = tmp / "scratch"
        scratch.mkdir()
        build = {"build_id": "raspa3-3.0.30-fake", "facility": "hokusai", "code": "raspa",
                 "version": "3.0.30", "variant": {"exe": "other", "target": "cpu"},
                 "toolchain": "fake", "install_path": str(install), "env_script": str(env),
                 "test_status": {"level": "none", "result": "pass"},
                 "default": True, "date": "2026-12-03"}
        with patch.object(raspa_input, "run_command", local_run_command), \
                patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": str(tmp / "records"),
                                        "HOKUSAI_HOST": "localhost", "TMPDIR": str(scratch)}):
            server.records_append("hokusai", "software_registry", build)
            run = tmp / "run dir"            # a space: every path must be quoted
            shutil.copytree(FIX / "gcmc", run)
            r = server.raspa_check_input("hokusai", str(run))
            assert r["ok"] and not r["local"] and r["dry_run"] is None, r
            assert r["files"] == ["UiO-66.cif", "force_field.json", "simulation.json", "water.json"], r
            assert r["summary"] == check(FIX / "gcmc")["summary"], r

            r = server.raspa_check_input("hokusai", str(run), dry_run=True)
            assert r["ok"] and r["build_id"] == "raspa3-3.0.30-fake", r
            assert r["dry_run"]["exit_code"] == 0 and r["dry_run"]["finished"], r
            assert json.loads((run / "simulation.json").read_text())["NumberOfCycles"] == 100000

            # raspa3's own error on what the static check cannot know
            _edit(run, "simulation.json", lambda s: s.update(BADKEY=1))
            r = server.raspa_check_input("hokusai", str(run), dry_run=True)
            assert not r["ok"] and r["dry_run"]["exit_code"] == 134, r
            assert any("unknown keyword BADKEY" in e for e in r["errors"]), r
            _edit(run, "simulation.json", lambda s: s.pop("BADKEY"))

            # a molecule file missing from the folder: an error unless raspa3 finds it in RASPA_DIR
            shutil.move(run / "water.json", tmp / "water.json")
            r = server.raspa_check_input("hokusai", str(run), dry_run=True)
            assert not r["ok"] and any("water.json not found" in e for e in r["errors"]), r
            shutil.copy(tmp / "water.json", share / "molecules" / "water.json")
            r = server.raspa_check_input("hokusai", str(run), dry_run=True)
            assert r["ok"] and any("raspa3 found them" in w for w in r["warnings"]), r

            # a static error skips the dry run
            _edit(run, "simulation.json", lambda s: s.update(NumberOfCycles=0))
            r = server.raspa_check_input("hokusai", str(run), dry_run=True)
            assert not r["ok"] and r["dry_run"] is None and "dry run skipped" in r["warnings"][-1], r
            assert list(scratch.iterdir()) == [], list(scratch.iterdir())   # every scratch copy removed

    # an unconfigured facility never reaches the cluster
    def must_not_run(*_a, **_k):
        raise AssertionError("an unconfigured facility reached run_command")
    env = {k: v for k, v in os.environ.items() if k != "HOKUSAI_HOST"}
    with patch.dict(os.environ, env, clear=True), no_user_config("hokusai"), \
            patch.object(raspa_input, "run_command", must_not_run):
        try:
            server.raspa_check_input("hokusai", "x")
        except RuntimeError as e:
            assert "not configured yet" in str(e), e
        else:
            raise AssertionError("an unconfigured facility must refuse")
