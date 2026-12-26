---
name: hokusai-mktop-forcefield
description: Build an OPLS-AA GROMACS topology (.itp) for a small molecule or ion with MKTOP - atom typing and connectivity by MKTOP, charges from a RESP fit (Gaussian + antechamber) or from a published force field such as CL&P for ionic-liquid ions, bonded terms and Lennard-Jones put in by atom type - and check it with grompp. Use whenever the user wants a force field or topology for a new molecule or ion in GROMACS with OPLS-AA, mentions MKTOP / mktop.pl, RESP charges for a classical model, CL&P parameters, an .itp for an anion like NTf2/TFSI, "No default Ryckaert-Bell. types", or charges that came out zero in a MKTOP topology, for runs on HOKUSAI BigWaterfall2 (HBW2).
---

# OPLS-AA topologies with MKTOP

The topology is built on the workstation: Gaussian, AmberTools, perl and
GROMACS for the grompp check. Only the MD runs on HOKUSAI BigWaterfall2 (HBW2).
MKTOP 2.0 (Ribeiro, Horta & de Alencastro, J. Braz. Chem. Soc. 19, 1433
(2008)) types atoms for OPLS-AA and writes the bonded lists. It does **not**
make charges, and its bond and angle values are not a force field: b0 and
θ0 are the input geometry's, and k comes from the nearest OPLS analogue.
This skill supplies the rest.

## Contract

- **Reads:** the molecule's optimised structure (PDB with elements in columns
  77-78); for route A a published parameter set (as JSON, see
  `references/clp_ntf2.json`).
- **Writes:** `<name>.itp`, optionally `<name>_atomtypes.itp`, and the
  Gaussian/RESP files in one folder.
- **Tools:** `scripts/resp_mktop.sh` (RESP route end to end),
  `scripts/mktop_post.py` (MKTOP input and finishing), `mktop.pl`, `gmx grompp`.
  For GAFF instead of OPLS-AA, use hyogo's `build_system`.
- **Done when:** the total charge equals the net charge; every atom has a
  type; `mktop_post.py finish` reports no bonds, angles or dihedrals left at
  MKTOP's values that you did not decide to keep; grompp on one molecule
  passes; and a short gas-phase or neat-liquid test looks sane (section 5).

## 1. Choose the route

| Route | When | Charges | Bonded and LJ |
|---|---|---|---|
| **A. Published** | the molecule has a published OPLS-compatible set (CL&P for IL ions, OPLS-AA papers) | from the paper | from the paper, by atom type, through `--params` |
| **B. RESP** | no published set | RESP fit to the MK ESP (Gaussian + antechamber) | MKTOP's OPLS analogues, which you must review; dihedrals with no OPLS type need fitting or a source |

Route A is what the LiTFSI–water project's NTf2⁻ topology used (CL&P,
Canongia Lopes & Pádua, J. Phys. Chem. B 108, 16893 (2004)). It is
reproduced by `references/clp_ntf2.json`.

For route B, choose the charge model to match the force field and say so.
OPLS-AA and CL&P fit CHelpG charges (CL&P used MP2). RESP from
B3LYP/6-311+G(2d,p) is a different model. Full ±1 ion charges overbind
concentrated electrolytes; scaling them (often 0.8) is a modelling choice
to state, not a fix.

## 2. Prepare the structure

- Optimise in Gaussian at the level you will use for the ESP (route B), or
  any reasonable level (route A).
- Check the frequencies. The project's HF/6-31+G(d,p) NTf2⁻ geometry had one
  imaginary mode at −30 cm⁻¹, so it was a saddle point. Displace along that
  mode, reoptimise with `opt=tight int=ultrafine`, and recheck. In route B
  the ESP and MKTOP's b0/θ0 come from this geometry.
- Export a PDB with element symbols in columns 77-78. MKTOP refuses a PDB
  without them; GaussView writes them.

## 3. Run

Set `mktop.pl`'s `$gromacs_dir` (line 3) to a GROMACS `share/top` that has
`oplsaa.ff`. `resp_mktop.sh` checks it.

**Route B (RESP), end to end:**
```bash
resp_mktop.sh -i opt.pdb -n NTF -c -1 -m 1 -t /path/to/mktop.pl \
    [-k "#b3lyp/6-311+g(2d,p) SCF=Tight Pop=MK iop(6/33=2) iop(6/42=6) iop(6/50=1) opt"] [-p 6] [-M 6GB] [-g g09]
```
It does: antechamber writes the Gaussian input with a gesp → Gaussian →
antechamber RESP fit at the same net charge → `mktop_post.py prepare` →
`mktop.pl -ff opls -conect no` → `mktop_post.py finish`.

**Route A (published parameters):** run MKTOP on the PDB with any charge
file (`prepare` needs an .ac; or write `i q` lines with single spaces), then:
```bash
mktop_post.py finish --top mktop.top --name NTF --net-charge -1 \
    --params clp_ntf2.json --one-charge-group --itp ntf.itp
```
The params JSON holds, by OPLS atom type (keys matched in either
direction): `charges_by_type`; `bonds` [b0 nm, kb kJ mol⁻¹ nm⁻²];
`angles` [θ0 deg, k kJ mol⁻¹ rad⁻²]; `dihedrals` [funct, parameters]; and
`atomtypes` for types whose LJ differ from stock OPLS-AA, with `name`,
`bond_type`, `atnum`, `mass`, `sigma` (nm) and `epsilon` (kJ/mol).
Convert published units carefully. GROMACS uses ½k(r−r0)², so a constant
published for K(r−r0)² doubles, and kcal and Å need ×4.184 and ×100.

## 4. Read the report

`finish` prints JSON:
- `mktop_bonds`, `mktop_angles`: type pairs and triples still at MKTOP's
  values. b0 and θ0 there are the input geometry's, so chemically
  equivalent angles can differ (NTf2⁻ N–S–O came out 116.5° and 110.5°).
- `dihedrals_without_explicit_params`: grompp looks these up by bond type,
  and fails with "No default Ryckaert-Bell. types" where OPLS has none
  (NTf2⁻ S–N–S–C, S–N–S–O).
- `dropped_malformed`: rows MKTOP wrote wrongly, which the script removes.
  NTf2⁻'s two-coordinate N got an amide improper `3 2 1 1 improper_Z_N_X_Y`,
  and grompp fails on it with "Invalid dihedral type 180".
- `atomtypes_itp`: include it right after the force field and before any
  molecule:
```text
#include "oplsaa.ff/forcefield.itp"
#include "ntf_atomtypes.itp"
#include "ntf.itp"
```
**Never edit the shared `oplsaa.ff` to change a type's LJ.** The project
did that for O and F (CL&P values). The change was invisible in its .itp
and applied to every molecule using those types. The same copy also carried
an unexplained CT–OS–P–OS dihedral change.

## 5. Check

1. grompp on one molecule in a box (`gmx editconf -box 3 3 3`): no errors,
   and the net charge is what you expect.
2. Route A: compare with the paper's own topology if one exists. The NTf2⁻
   rebuild from `clp_ntf2.json` gives the hand-made topology's single-molecule
   energy, 139.397 kJ/mol, to the last digit.
3. Gas-phase energy minimisation of one molecule. Bond lengths and angles
   should stay near the QM geometry; a large change means a wrong b0, θ0 or
   type.
4. Neat liquid or salt: density and enthalpy of vaporisation (or the
   paper's reference property) from a short NPT run, before production.

## The cheat sheet this replaces (`bash_scripts/cheat_sheet.sh`)

| Step | Problem | Fixed in `resp_mktop.sh` / `mktop_post.py` |
|---|---|---|
| `-nc 1` | net charge +1, wrong for an anion; RESP fit run without `-nc` | `-c` used for the Gaussian input and the fit |
| `-c wc -cf tmp`, then `awk ... input.txt`, then `sed ... > tmp` | charges written to one file, read from another, and the first file overwritten | charges read from the RESP .ac |
| element = atom name's first letter (column 14) | Cl → C, Li → L, Br → B | elements from the input PDB |
| `-at opls` | not an antechamber type (gaff, gaff2, amber, bcc, sybyl); falls back to GAFF | dropped (MKTOP types) |
| `awk x=12 y=7` | fixed line counts; right only for this MKTOP version's header | cut by section name |
| `locate mktop.pl \| head -1` | any copy, any `$gromacs_dir` | path given and checked |
| tab in the charge file (`charge.txt`) | MKTOP's `split_blank` splits on single spaces only: atoms 1 and 12-15 got charge 0 | written with single spaces; total charge checked |
| `-ff amber` (the project's first try) | no types for NTf2⁻: empty type column, grompp misreads the line | `-ff opls`; empty types refused |
| bonded terms | MKTOP's geometry b0/θ0 and placeholder k | `--params`, or reported for review |
