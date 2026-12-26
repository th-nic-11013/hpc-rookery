#!/usr/bin/env python3
"""The steps around MKTOP that were done by hand: build MKTOP's input from a
RESP .ac file, then turn MKTOP's topology into a GROMACS .itp to #include,
with published charges and bonded terms put in by atom type.

    # 1. MKTOP input from antechamber's RESP .ac + elements from the QM structure
    mktop_post.py prepare --ac input_resp.ac --elements optimized_structure.pdb \
        --resname NTF --net-charge -1 --pdb mktop_in.pdb --crg input.crg
    perl mktop.pl -i mktop_in.pdb -o mktop.top -c input.crg -ff opls -conect no
    # 2. .itp: sections cut by name, charges/bonded terms from a parameter file
    mktop_post.py finish --top mktop.top --name NTF --net-charge -1 \
        [--params clp_ntf2.json] [--one-charge-group] --itp ntf.itp

`prepare` replaces the cheat sheet's antechamber -c wc / awk / cut steps:
charges come straight from the .ac, written space-separated (MKTOP's
split_blank splits on single spaces only: a tab-separated charge file gives
those atoms charge 0 without a word), and the element goes in PDB columns
77-78 from the QM structure (taking the atom name's first letter turns Cl
into C, Li into L).

`finish` replaces `awk x=12 y=7` (fixed line counts that break with any
other MKTOP header) by keeping [ moleculetype ] to the end of [ pairs ],
renames the molecule, and with --params overwrites, by atom type:
atom types whose Lennard-Jones differ from the force field's (written under
new names to <name>_atomtypes.itp: never edit the shared oplsaa.ff, as
lintf2's copy was), charges, bonds (b0 nm, kb kJ/mol/nm2), angles (theta0 deg, ktheta
kJ/mol/rad2) and dihedrals (funct + parameters). Keys are space-separated
atom types, matched in either direction. It refuses empty atom types (MKTOP
could not type an atom: -ff amber does that for NTf2) and a total charge
off the net charge; it reports the bonds and angles still carrying MKTOP's
values (b0 and theta0 are the input geometry's, k a substituted analogue's)
and dihedrals with no parameters (grompp: "No default Ryckaert-Bell. types"),
and drops malformed dihedral rows (fewer than four distinct atoms, e.g. the
amide-N improper MKTOP writes on NTf2-'s two-coordinate N).
"""
import argparse
import json
import re
import sys


def _elements(path):
    els = []
    with open(path) as fh:
        lines = fh.read().splitlines()
    if path.lower().endswith(".pdb"):
        for l in lines:
            if l.startswith(("ATOM", "HETATM")):
                e = l[76:78].strip()
                if not e:
                    sys.exit(f"{path}: no element in columns 77-78 of\n{l}")
                els.append(e.capitalize())
    else:  # xyz / extxyz
        n = int(lines[0])
        els = [l.split()[0].capitalize() for l in lines[2:2 + n]]
    return els


def prepare(a):
    rows = [l for l in open(a.ac).read().splitlines() if l.startswith("ATOM")]
    els = _elements(a.elements)
    if len(rows) != len(els):
        sys.exit(f"{a.ac} has {len(rows)} atoms, {a.elements} has {len(els)}")
    out, crg, total = [], [], 0.0
    for i, (l, e) in enumerate(zip(rows, els), 1):
        f = l.split()
        # ATOM  i  name  res  resid  x  y  z  charge  type
        name, x, y, z, q = f[2], float(f[5]), float(f[6]), float(f[7]), float(f[8])
        out.append(f"ATOM  {i:5d} {name:<4s} {a.resname[:3]:>3s}     1    "
                   f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {e:>2s}")
        crg.append(f"{i} {q:.6f}")
        total += q
    if abs(total - a.net_charge) > 1e-3:
        sys.exit(f"RESP charges sum to {total:.4f}, not {a.net_charge}: wrong -nc in antechamber?")
    open(a.pdb, "w").write("\n".join(out) + "\nEND\n")
    open(a.crg, "w").write("\n".join(crg) + "\n")
    print(f"{a.pdb}: {len(out)} atoms, elements {sorted(set(els))}; {a.crg}: charges sum {total:.4f}")


SECTIONS = ("moleculetype", "atoms", "bonds", "angles", "dihedrals", "pairs")


def _parse(text):
    """[(section, [lines])] from [ moleculetype ] to the end of [ pairs ]."""
    blocks, cur = [], None
    for l in text.splitlines():
        m = re.match(r"\s*\[\s*(\w+)\s*\]", l)
        if m:
            name = m.group(1)
            cur = (name, []) if name in SECTIONS else None
            if cur:
                blocks.append(cur)
            continue
        if cur is not None:
            cur[1].append(l)
    if not blocks or blocks[0][0] != "moleculetype":
        sys.exit("no [ moleculetype ] in the MKTOP output")
    return blocks


def _key(types, idx):
    t = [types[i] for i in idx]
    return " ".join(t), " ".join(reversed(t))


def finish(a):
    blocks = _parse(open(a.top).read())
    p = json.load(open(a.params)) if a.params else {}
    types, report = {}, {"mktop_bonds": [], "mktop_angles": [], "dihedrals_without_explicit_params": [],
                           "dropped_malformed": []}
    out = []
    total = 0.0
    for name, lines in blocks:
        new = []
        for l in lines:
            s = l.split(";")[0].split()
            if not s:
                new.append(l)
                continue
            if name == "moleculetype":
                new.append(f"{a.name:<15s} {s[1]}")
            elif name == "atoms":
                if len(s) < 8 or s[1].lstrip("-").replace(".", "").isdigit():
                    sys.exit(f"atom {s[0]} has no atom type (MKTOP could not type it): {l.strip()}")
                nr, typ, resnr, res, atom, cgnr, q, mass = s[:8]
                q = float(q)
                if typ in p.get("charges_by_type", {}):
                    q = p["charges_by_type"][typ]
                types[int(nr)] = typ
                total += q
                out_typ = p.get("atomtypes", {}).get(typ, {}).get("name", typ)
                new.append(f"{int(nr):9d}  {out_typ:<9s} {resnr:>2s}   {a.name[:5]:<5s} {atom:>5s} "
                           f"{'1' if a.one_charge_group else cgnr:>4s} {q:11.5f} {float(mass):11.4f}")
            elif name in ("bonds", "angles", "dihedrals"):
                n = {"bonds": 2, "angles": 3, "dihedrals": 4}[name]
                lead = []
                for x in s:
                    if not re.fullmatch(r"\d+", x):
                        break
                    lead.append(int(x))
                if name == "dihedrals" and (len(lead) < 5 or len(set(lead[:4])) < 4):
                    # MKTOP writes an amide-N improper with 3 atoms + a macro on a
                    # two-coordinate N (NTf2-): grompp "Invalid dihedral type 180"
                    report["dropped_malformed"].append(l.strip())
                    new.append(f"; dropped by mktop_post.py (malformed): {l.strip()}")
                    continue
                idx = lead[:n]
                k1, k2 = _key(types, idx)
                table = p.get(name, {})
                par = table.get(k1, table.get(k2))
                if par is not None:
                    if name == "dihedrals":
                        new.append(" ".join(map(str, idx)) + " " + " ".join(map(str, par)) + f" ; {k1}")
                    else:
                        new.append(" ".join(map(str, idx)) + " 1 " + " ".join(map(str, par)) + f" ; {k1}")
                else:
                    new.append(l)
                    if name == "bonds":
                        report["mktop_bonds"].append(k1)
                    elif name == "angles":
                        report["mktop_angles"].append(k1)
                    elif len(s) <= n + 1 and s[n] in ("3", "9", "1"):
                        report["dihedrals_without_explicit_params"].append(k1)
            else:
                new.append(l)
        out.append(f"[ {name} ]")
        out += new
    if abs(total - a.net_charge) > 1e-4:
        sys.exit(f"total charge {total:.5f} is not {a.net_charge}: fix the charges before writing")
    at = p.get("atomtypes", {})
    if at:
        # new type names, so the force field's own types (and every other
        # molecule using them) stay as published
        need = ("name", "bond_type", "atnum", "mass", "sigma", "epsilon")
        rows = []
        for old, t in at.items():
            miss = [k for k in need if k not in t]
            if miss:
                sys.exit(f"atomtypes[{old}] lacks {miss}")
            rows.append(f" {t['name']:<10s} {t['bond_type']:<4s} {t['atnum']:3d} {t['mass']:10.5f}"
                        f"   0.000  A  {t['sigma']:.5e}  {t['epsilon']:.5e} ; was {old}")
        at_path = a.atomtypes_itp or re.sub(r"(\.itp)?$", "_atomtypes.itp", a.itp, count=1)
        open(at_path, "w").write(f"; {a.name}: atom types for {a.itp}, from {a.params}\n"
                                 "; #include right after the force field's forcefield.itp, before any [ moleculetype ]\n"
                                 "[ atomtypes ]\n" + "\n".join(rows) + "\n")
    open(a.itp, "w").write(f"; {a.name}: MKTOP topology finished by mktop_post.py"
                           + (f" with {a.params}" if a.params else "") + "\n\n" + "\n".join(out).rstrip() + "\n")
    rep = {k: sorted(set(v)) for k, v in report.items()}
    rep.update({"itp": a.itp, "atomtypes_itp": at_path if at else None, "atoms": len(types),
                "total_charge": round(total, 5)})
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--ac", required=True)
    p1.add_argument("--elements", required=True, help="the QM structure, .pdb (cols 77-78) or .xyz")
    p1.add_argument("--resname", default="MOL")
    p1.add_argument("--net-charge", type=int, required=True)
    p1.add_argument("--pdb", default="mktop_in.pdb")
    p1.add_argument("--crg", default="input.crg")
    p2 = sub.add_parser("finish")
    p2.add_argument("--top", required=True)
    p2.add_argument("--name", required=True)
    p2.add_argument("--net-charge", type=int, required=True)
    p2.add_argument("--params")
    p2.add_argument("--one-charge-group", action="store_true")
    p2.add_argument("--itp", required=True)
    p2.add_argument("--atomtypes-itp", help="default: <itp stem>_atomtypes.itp, when params has atomtypes")
    a = ap.parse_args()
    (prepare if a.cmd == "prepare" else finish)(a)


if __name__ == "__main__":
    main()
