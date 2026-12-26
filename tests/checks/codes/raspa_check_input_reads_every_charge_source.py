import json
import pathlib
import shutil
import tempfile

from checks._common import ROOT

LABEL = "raspa_check_input reads every framework charge source: PseudoAtoms, CIF_File, ChargeEquilibration (TG-EL5)"

FIX = ROOT / "tests" / "fixtures" / "raspa_input" / "gcmc"


def raspa_check_input_reads_every_charge_source():
    """hyogo raspa_make_input (TG-EL1) now writes per-atom CIF charges (UseChargesFrom
    CIF_File), RASPA3 charge equilibration (ChargeEquilibration) and typing-file types, but
    the check summed force_field.json charges always: an EQeq folder read as neutral, a
    per-atom one as whatever the per-type means gave. Now: CIF_File sums the CIF's
    _atom_site_charge (a site without one fails, a charged sum warns), ChargeEquilibration
    warns that the total is RASPA3's to compute (and that pseudo-atom charges are replaced),
    an unknown UseChargesFrom fails, and a site whose type symbol is not its pseudo atom's
    element fails. The campaign folder stays clean."""
    from hpc_codes import server
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)

        def case(fn_sim=None, fn_cif=None):
            d = tmp / f"c{len(list(tmp.iterdir()))}"
            shutil.copytree(FIX, d)
            if fn_sim:
                sim = json.loads((d / "simulation.json").read_text())
                fn_sim(sim["Systems"][0])
                (d / "simulation.json").write_text(json.dumps(sim, indent=2))
            if fn_cif:
                (d / "UiO-66.cif").write_text(fn_cif((d / "UiO-66.cif").read_text()))
            return server.raspa_check_input("hokusai", str(d), local=True)

        r = server.raspa_check_input("hokusai", str(FIX), local=True)
        assert r["ok"] and r["warnings"] == [] and r["summary"]["systems"][0]["charges_from"] == "PseudoAtoms"
        q_pseudo = r["summary"]["framework_charge"]

        def set_q(text, extra=0.0):
            out, first = [], True
            for line in text.splitlines():
                w = line.split()
                if len(w) == 6 and w[0][0].isalpha() and not w[0].startswith("_"):
                    q = float(w[5]) + (extra if first else 0.0)
                    first = False
                    line = " ".join(w[:5] + [f"{q:.6f}"])
                out.append(line)
            return "\n".join(out) + "\n"

        # CIF_File, the same per-type charges in the CIF: same total, clean
        r = case(lambda s: s.update(UseChargesFrom="CIF_File"))
        assert r["ok"] and r["warnings"] == [], r
        assert r["summary"]["systems"][0]["charges_from"] == "CIF_File"
        assert abs(r["summary"]["framework_charge"] - q_pseudo) < 1e-3, r["summary"]
        # one site +0.5 e: charged, warned with the source named
        r = case(lambda s: s.update(UseChargesFrom="CIF_File"), lambda t: set_q(t, 0.5))
        assert r["ok"] and any("CIF charges, UseChargesFrom CIF_File" in w for w in r["warnings"]), r
        # a site without a charge column: fails
        r = case(lambda s: s.update(UseChargesFrom="CIF_File"),
                 lambda t: t.replace("_atom_site_charge\n", ""))
        assert not r["ok"] and any("no _atom_site_charge" in e for e in r["errors"]), r
        # ChargeEquilibration: not summed, warned (and the pseudo-atom charges it replaces)
        r = case(lambda s: s.update(UseChargesFrom="ChargeEquilibration"))
        assert r["ok"] and r["summary"]["framework_charge"] is None, r
        assert any("Wilmer-Snurr EQeq" in w for w in r["warnings"]), r["warnings"]
        assert any("ChargeEquilibration replaces" in w for w in r["warnings"]), r["warnings"]
        # unknown source
        r = case(lambda s: s.update(UseChargesFrom="DDEC"))
        assert not r["ok"] and any("UseChargesFrom 'DDEC'" in e for e in r["errors"]), r
        # a typing file's label on the wrong element
        ff = json.loads((FIX / "force_field.json").read_text())
        zr_type = next(p["name"] for p in ff["PseudoAtoms"] if p.get("element") == "Zr")

        def wrong(text):
            out = []
            for line in text.splitlines():
                w = line.split()
                if len(w) == 6 and w[0] == zr_type and w[1] == "Zr":
                    w[1] = "Zn"
                    line = " ".join(w)
                out.append(line)
            return "\n".join(out) + "\n"
        r = case(fn_cif=wrong)
        assert not r["ok"] and any("type symbol Zn" in e and "element Zr" in e for e in r["errors"]), r
