import json
import os
import tempfile
from unittest.mock import patch
from checks._common import ROOT

LABEL = 'cp2k_record_from_run takes the first call: block forms, default like, unique ids (kairo N2)'


def cp2k_record_from_run_takes_the_first_call():
    """kairo N2: the first call failed in every CP2K run that recorded.
    elements as a list and periodic as true are read in the schema's form
    (anything else is refused naming the form); without like or both blocks
    the one system and method recorded for the output's atoms is like=
    (several: the refusal lists them); a second run of one layout on one
    date gets its own id; a job is recorded once; the job id is reported as
    kept in benchmarks_provenance."""
    from hpc_codes import records, server
    sp = json.loads((ROOT / "tests" / "fixtures" / "cp2k_parsed" / "r2scan-sp.json").read_text())
    # a system no shipped record has (the shipped UiO-66-conv records would be candidates too)
    sp = {**sp, "natoms": 460, "electrons": 1940}
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(os.environ, {"HPC_RECORDS_USER_DIR": tmp}):
        env = {k: v for k, v in os.environ.items() if k != "HPC_RECORDS_ROOT"}
        with patch.dict(os.environ, env, clear=True):
            server.records_append("hokusai", "software_registry", {
                "build_id": "cp2k-2026.2-fake", "facility": "hokusai", "code": "cp2k",
                "version": "2026.2", "variant": {"exe": "psmp", "target": "cpu"},
                "toolchain": "fake", "install_path": tmp, "env_script": tmp + "/env.sh",
                "test_status": {"level": "none", "result": "pass"}, "default": True,
                "date": "2026-11-04"})
            elements = {"Zr": 24, "O": 132, "C": 192, "H": 112}
            method = {"functional": "PBE", "dispersion": "D3(BJ)", "basis": "DZVP",
                      "cutoff_ry": 1000, "hybrid": False, "scf": "OT DIIS"}
            basis = {"id": "hokusai-cp2k-2026-11-04-uio66conv-singlepoint-pbe-1n-16x7",
                     "facility": "hokusai", "partition": "mpc", "node_type": "MPC test",
                     "code": "cp2k", "version": "2026.2", "build_id": "cp2k-2026.2-fake",
                     "system": {"label": "UiO-66-conv", "atoms": 460, "elements": elements,
                                "periodic": "xyz", "kpoints": "gamma"},
                     "method": method, "run_type": "single_point", "nodes": 1,
                     "ranks_per_node": 16, "threads_per_rank": 7,
                     "metric": {"name": "wall_s", "value": 100.0}, "date": "2026-11-04", "valid": True}
            server.records_append("hokusai", "benchmarks", basis)
            # records of other systems or of a run without D3 are never the default; a record
            # whose scf is worded otherwise is the same method (the newest of the run type is like)
            server.records_append("hokusai", "benchmarks", [
                {**basis, "id": basis["id"] + "-md", "run_type": "aimd_step", "date": "2026-11-05",
                 "metric": {"name": "s_per_step", "value": 10.0},
                 "method": {**method, "scf": "OT DIIS + FULL_ALL"}},
                {**basis, "id": basis["id"] + "-other", "system": {**basis["system"], "atoms": 384}},
                {**basis, "id": basis["id"] + "-nod3", "method": {**method, "dispersion": None}},
                {**basis, "id": basis["id"] + "-bad", "valid": False, "reason": "test",
                 "method": {**method, "cutoff_ry": 600}}])

            # live-f11-opt-1 / live-rivault-1: no like, no blocks -> the one recorded system/method
            r = server.cp2k_record_from_run("hokusai", sp, 1, job_id="1001", date="2026-11-05",
                                            dry_run=True)
            assert r["like"] == basis["id"] and r["like_source"] == "default", r
            assert any("chosen by itself" in w for w in r["warnings"]), r["warnings"]
            assert r["record"]["method"] == method and r["record"]["system"]["elements"] == elements
            assert r["job_id_in"] == f"benchmarks_provenance {r['id']}", r
            assert r["record"]["job_id"] is None and r["provenance"]["job_ids"] == ["1001"]

            # live-3: elements as a list, periodic as true, with a whole method block
            sym = [a for a, n in elements.items() for _ in range(n)]
            # (symbols alone carry no counts: like's composition, so only with a like)
            for els, kw in ((sym, {}), ([[a, n] for a, n in elements.items()], {}),
                            (list(elements), {"like": basis["id"]})):
                r = server.cp2k_record_from_run(
                    "hokusai", sp, 1, job_id="1001", date="2026-11-05", dry_run=True, method=method,
                    system={"label": "UiO-66-conv", "elements": els, "periodic": True,
                            "kpoints": "gamma"}, **kw)
                assert r["record"]["system"]["elements"] == elements, (els[:3], r["record"]["system"])
                assert r["record"]["system"]["periodic"] == "xyz", r["record"]["system"]
            r = server.cp2k_record_from_run("hokusai", sp, 1, like=basis["id"], dry_run=True,
                                            system={"periodic": False})
            assert r["record"]["system"]["periodic"] == "none" and r["like_source"] == "argument"
            # a form it cannot read is refused naming the form, nothing appended
            for bad, msg in (({"elements": ["Zr", "O"]}, "mapping symbol -> count"),
                             ({"periodic": "3d"}, "xyz, xy, z or none")):
                try:
                    server.cp2k_record_from_run("hokusai", sp, 1, like=basis["id"], system=bad)
                except ValueError as e:
                    assert msg in str(e) and '"elements": {"H": 256' in str(e), str(e)
                else:
                    raise AssertionError(f"{bad} was taken")

            # live-4: a second run of one layout on one date gets its own id; a job records once
            first = server.cp2k_record_from_run("hokusai", sp, 1, job_id="1001", date="2026-11-05")
            assert first["appended"] and first["id"].endswith("-pbe-1n-16x7"), first["id"]
            r = server.cp2k_record_from_run("hokusai", sp, 1, job_id="1002", date="2026-11-05",
                                            dry_run=True)
            assert r["id"] == first["id"].replace("-pbe-", "-pbe-j1002-"), r["id"]
            assert any("exists" in w for w in r["warnings"]), r["warnings"]
            second = server.cp2k_record_from_run("hokusai", sp, 1, job_id="1002", date="2026-11-05")
            assert second["id"] == r["id"] and second["appended"], second
            third = server.cp2k_record_from_run("hokusai", sp, 1, date="2026-11-05")
            assert third["id"] == first["id"].replace("-pbe-", "-pbe-2-"), third["id"]
            assert third["job_id_in"] is None
            before = len(records.query("hokusai", "benchmarks", {}))
            for kw, msg in (({"job_id": "1001"}, "already recorded as " + first["id"]),
                            ({"job_id": "1003", "tag": "pbe"}, "already exists")):
                try:
                    server.cp2k_record_from_run("hokusai", sp, 1, date="2026-11-05", **kw)
                except ValueError as e:
                    assert msg in str(e), (msg, str(e))
                else:
                    raise AssertionError(f"expected a refusal naming {msg!r}")
            assert len(records.query("hokusai", "benchmarks", {})) == before

            # two methods recorded for these atoms: the refusal names both, with the block forms
            server.records_append("hokusai", "benchmarks", {
                **basis, "id": basis["id"] + "-600", "method": {**method, "cutoff_ry": 600}})
            try:
                server.cp2k_record_from_run("hokusai", sp, 1, date="2026-11-06", dry_run=True)
            except ValueError as e:
                assert basis["id"] in str(e) and basis["id"] + "-600" in str(e), str(e)
                assert "method={" in str(e) and "system={" in str(e), str(e)
            else:
                raise AssertionError("two methods recorded, yet a like= was chosen")
            # ... unless the method is given: then only the system has to be the one
            r = server.cp2k_record_from_run("hokusai", sp, 1, date="2026-11-06", dry_run=True,
                                            method={**method, "cutoff_ry": 600})
            assert r["like_source"] == "default" and r["record"]["method"]["cutoff_ry"] == 600, r
            assert not server.records_check("hokusai")["errors"]
