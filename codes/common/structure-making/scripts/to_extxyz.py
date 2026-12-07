#!/usr/bin/env python3
"""Convert any structure ASE can read into extended XYZ with the cell on line 2,
the format every other tool in this skill reads (geomcheck.py, cp2k/make_subsys.py).

    python to_extxyz.py structure.cif out.xyz [--charge 0]
    python to_extxyz.py molecule.xyz out.xyz --vacuum 6      # isolated molecule: build a box

Needs ASE (pip install ase): run it on your own machine, then upload out.xyz.
It converts and reports. It does not fix anything: a CIF with partial
occupancies must be resolved first (references/crystal-to-cell.md), or every
partial site comes out as a full atom. yagura's structure_to_extxyz is
convert() below.
"""
import argparse
import sys

from ase.io import read, write


def lammps_data_header(path: str) -> dict | None:
    """The header facts of a LAMMPS data file, or None when `path` isn't one:
    {"types": n, "style": atom style from the `Atoms # <style>` comment (default
    atomic), "masses": {type: element from the `Masses` comments, as ASE and
    structure_to_lammps_data write them}}."""
    import re
    try:
        with open(path, errors="replace") as fh:
            lines = [fh.readline() for _ in range(4000)]
    except OSError:
        return None
    body = [l.split("#")[0].strip() for l in lines[1:]]
    if not any(re.fullmatch(r"\d+\s+atoms", b) for b in body[:30]):
        return None
    head = {"types": None, "style": "atomic", "masses": {}}
    for b in body[:30]:
        m = re.fullmatch(r"(\d+)\s+atom types", b)
        if m:
            head["types"] = int(m.group(1))
    section = None
    for line in lines[1:]:
        word = line.split("#")[0].strip()
        if word in ("Masses", "Atoms", "Velocities", "Bonds", "Pair Coeffs"):
            section = word
            if word == "Atoms" and "#" in line:
                head["style"] = line.split("#", 1)[1].strip() or "atomic"
            if word == "Atoms":
                break
            continue
        if section == "Masses" and word and "#" in line:
            t, comment = word.split()[0], line.split("#", 1)[1].strip()
            if t.isdigit() and comment:
                head["masses"][int(t)] = comment.split()[0]
    if head["types"] is None:
        return None
    return head


def _read_lammps_data(structure: str, head: dict, specorder):
    from ase.data import atomic_numbers
    if specorder:
        if len(specorder) < head["types"]:
            raise ValueError(f"{structure} has {head['types']} atom types but specorder names "
                             f"{len(specorder)}: {list(specorder)}")
        names = {i + 1: e for i, e in enumerate(specorder)}
    elif len(head["masses"]) == head["types"]:
        names = head["masses"]
    else:
        raise ValueError(f"{structure} is a LAMMPS data file whose Masses don't name the elements: "
                         "give specorder, the element of type 1, 2, ... as in pair_coeff * * "
                         "(e.g. [\"H\", \"C\", \"O\", \"Zr\"])")
    bad = sorted({e for e in names.values() if e not in atomic_numbers})
    if bad:
        raise ValueError(f"unknown element(s) {bad} for the atom types of {structure}")
    return read(structure, format="lammps-data", atom_style=head["style"], units="metal",
                Z_of_type={t: atomic_numbers[e] for t, e in names.items()})


def convert(structure: str, out: str, vacuum: float | None = None, charge: int = 0,
            index: str = "-1", specorder=None) -> dict:
    """Write `out`; return what was written. ValueError if there is no full cell.
    A LAMMPS data file (detected by its header) is read with its types mapped to
    elements by `specorder`, else by the `Masses` comments."""
    head = lammps_data_header(structure)
    if head is not None:
        atoms = _read_lammps_data(structure, head, specorder)
    elif specorder:
        raise ValueError("specorder is for a LAMMPS dump or data file")
    else:
        atoms = read(structure, index=index)
    if isinstance(atoms, list):
        # kairo F2-11 (live-f2-restart-1): index ":" on a 15-frame labelled set gave a list ("'list' object has
        # no attribute 'cell'"). This writes one structure, positions and cell only: frames' labels would be lost.
        raise ValueError(f"index {index!r} picks {len(atoms)} frames of {structure}; this writes one structure "
                         "(positions and cell only, no energies or forces). Give one frame (e.g. \"-1\", \"0\"); "
                         "a labelled multi-frame extxyz is already in the format: use it as it is")
    if vacuum is not None:
        atoms.center(vacuum=vacuum)
        atoms.pbc = True
    if atoms.cell.rank < 3:
        raise ValueError(f"{structure} has no complete cell: give one in the source file, or use "
                         "--vacuum for an isolated molecule")
    atoms.pbc = True
    atoms.wrap()

    # Positions and the cell only: other tools here read exactly
    # "symbol x y z" after the Lattice line.
    write(out, atoms, format="extxyz", columns=["symbols", "positions"],
          write_info=False)

    electrons = int(atoms.get_atomic_numbers().sum()) - charge
    return {"out": out, "natoms": len(atoms), "formula": atoms.get_chemical_formula(),
            "source_format": "lammps-data" if head is not None else None,
            "cell": {"lengths": [round(float(x), 4) for x in atoms.cell.lengths()],
                     "angles": [round(float(x), 3) for x in atoms.cell.angles()]},
            "electrons": electrons, "charge": charge,
            "multiplicities": "1, 3, 5, ..." if electrons % 2 == 0 else "2, 4, 6, ..."}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structure")
    ap.add_argument("out")
    ap.add_argument("--vacuum", type=float,
                    help="centre the atoms in a box with this much vacuum (Å) on every side")
    ap.add_argument("--charge", type=int, default=0,
                    help="net charge, for the electron-parity line")
    ap.add_argument("--index", default="-1",
                    help="frame of a multi-frame file (ase index syntax)")
    a = ap.parse_args()

    try:
        r = convert(a.structure, a.out, a.vacuum, a.charge, a.index)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"wrote {a.out}: {r['formula']} ({r['natoms']} atoms)")
    print(f"all-electron count {r['electrons']} at charge {a.charge:+d}: "
          f"spin multiplicity must be one of {r['multiplicities']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
