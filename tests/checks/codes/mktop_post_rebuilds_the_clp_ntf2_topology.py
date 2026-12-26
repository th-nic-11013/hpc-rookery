import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from checks._common import ROOT

LABEL = 'mktop-forcefield: mktop_post.py rebuilds the hand-made CL&P NTf2- topology from MKTOP output'

SKILL = ROOT / "codes" / "common" / "mktop-forcefield"
FIX = ROOT / "tests" / "fixtures" / "mktop"


def _run(*args, ok=True):
    r = subprocess.run([sys.executable, str(SKILL / "scripts" / "mktop_post.py"), *map(str, args)],
                       capture_output=True, text=True, timeout=60)
    assert (r.returncode == 0) == ok, (args, r.stdout[-1500:], r.stderr[-1500:])
    return r


def _sections(path):
    sec, d = None, {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\s*\[\s*(\w+)\s*\]", line)
        if m:
            sec = m.group(1)
            continue
        s = line.split(";")[0].split()
        if s and sec not in (None, "moleculetype"):
            d.setdefault(sec, []).append([float(x) if re.fullmatch(r"-?[\d.]+(e-?\d+)?", x) else x for x in s])
    return d


def mktop_post_rebuilds_the_clp_ntf2_topology():
    """MKTOP 2.0 (-ff opls) output for NTf2- plus references/clp_ntf2.json
    gives the LiTFSI project's hand-made ani.itp: the same charges, bonds,
    angles, RB dihedrals and pairs; the malformed N improper MKTOP writes is
    dropped (the project had commented it out); O and F get their own CL&P
    atom types instead of the project's edits to oplsaa.ff. Without params,
    the geometry-derived bonds/angles and the dihedrals OPLS has no type for
    are reported. A total charge off the net charge and a type column MKTOP
    left empty (its -ff amber output) are refused. prepare takes charges
    from a RESP .ac, elements from the PDB (columns 77-78), and refuses a fit
    whose charges don't sum to the net charge. Where gmx is installed, the
    rebuilt topology passes grompp with stock oplsaa.ff."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # charges zeroed (MKTOP run with no or bad charges): the params must restore them
        zeroed = re.sub(r"(opls_\d+\s+1\s+ANI\s+\w+\s+\d+\s+)-?[\d.]+", r"\g<1>0.00000",
                        (FIX / "ntf2_mktop_opls.top").read_text())
        assert zeroed.count(" 0.00000 ") == 15
        (d / "zeroed.top").write_text(zeroed)
        r = _run("finish", "--top", d / "zeroed.top", "--name", "ANI", "--net-charge", -1,
                 "--params", SKILL / "references" / "clp_ntf2.json", "--one-charge-group",
                 "--itp", d / "ani.itp")
        rep = json.loads(r.stdout)
        assert rep["mktop_bonds"] == rep["mktop_angles"] == rep["dihedrals_without_explicit_params"] == [], rep
        assert rep["dropped_malformed"] == ["3 2 1  1   improper_Z_N_X_Y"], rep
        assert rep["total_charge"] == -1.0 and rep["atoms"] == 15, rep
        got, want = _sections(d / "ani.itp"), _sections(FIX / "ani_lintf2.itp")
        rename = {"clp_OBT": "opls_475", "clp_F1": "opls_956"}
        assert [[rename.get(a[1], a[1]), a[6]] for a in got["atoms"]] == [[a[1], a[6]] for a in want["atoms"]]
        for sec in ("bonds", "angles", "dihedrals", "pairs"):
            assert got[sec] == want[sec], (sec, [(g, w) for g, w in zip(got[sec], want[sec]) if g != w][:3])
        at = (d / "ani_atomtypes.itp").read_text()
        assert "clp_OBT    OY     8" in at and "8.78640e-01" in at and "clp_F1" in at, at

        # no params: what still needs a source
        rep = json.loads(_run("finish", "--top", FIX / "ntf2_mktop_opls.top", "--name", "NTF",
                              "--net-charge", -1, "--itp", d / "raw.itp").stdout)
        assert "opls_480 opls_474" in rep["mktop_bonds"] and len(rep["mktop_angles"]) == 7, rep
        assert "opls_474 opls_480 opls_474 opls_960" in rep["dihedrals_without_explicit_params"], rep

        # refusals
        r = _run("finish", "--top", FIX / "ntf2_mktop_opls.top", "--name", "NTF", "--net-charge", 0,
                 "--itp", d / "x.itp", ok=False)
        assert "total charge" in r.stdout + r.stderr
        notype = re.sub(r"opls_480", "   ", (FIX / "ntf2_mktop_opls.top").read_text(), count=1)
        (d / "notype.top").write_text(notype)
        r = _run("finish", "--top", d / "notype.top", "--name", "NTF", "--net-charge", -1,
                 "--itp", d / "y.itp", ok=False)
        assert "no atom type" in r.stdout + r.stderr

        # prepare: RESP .ac -> MKTOP PDB + space-separated charges
        _run("prepare", "--ac", FIX / "ntf2_hf631gs_resp.ac", "--elements", FIX / "ntf2-anion.pdb",
             "--resname", "NTF", "--net-charge", -1, "--pdb", d / "in.pdb", "--crg", d / "in.crg")
        pdb = [l for l in (d / "in.pdb").read_text().splitlines() if l.startswith("ATOM")]
        assert [l[76:78] for l in pdb][:3] == [" N", " S", " S"] and len(pdb) == 15
        crg = (d / "in.crg").read_text().splitlines()
        assert all("\t" not in l and len(l.split(" ")) == 2 for l in crg)
        assert abs(sum(float(l.split()[1]) for l in crg) + 1) < 1e-3
        r = _run("prepare", "--ac", FIX / "ntf2_hf631gs_resp.ac", "--elements", FIX / "ntf2-anion.pdb",
                 "--net-charge", 1, "--pdb", d / "p.pdb", "--crg", d / "p.crg", ok=False)
        assert "wrong -nc" in r.stdout + r.stderr

        gmx = shutil.which("gmx")
        if gmx:
            subprocess.run([gmx, "editconf", "-f", FIX / "ntf2-anion.pdb", "-o", d / "box.gro",
                            "-box", "3", "3", "3", "-quiet"], capture_output=True, check=True)
            (d / "t.mdp").write_text("integrator=steep\nnsteps=0\ncutoff-scheme=Verlet\n")
            (d / "t.top").write_text('#include "oplsaa.ff/forcefield.itp"\n#include "ani_atomtypes.itp"\n'
                                     '#include "ani.itp"\n[ system ]\nt\n[ molecules ]\nANI 1\n')
            g = subprocess.run([gmx, "grompp", "-f", "t.mdp", "-c", "box.gro", "-p", "t.top",
                                "-o", "t.tpr", "-maxwarn", "2", "-quiet"],
                               cwd=d, capture_output=True, text=True, timeout=120)
            assert g.returncode == 0, g.stderr[-1500:]
