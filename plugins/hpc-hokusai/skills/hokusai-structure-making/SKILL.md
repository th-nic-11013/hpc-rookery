---
name: hokusai-structure-making
description: Prepare, check, and stage atomic structures (molecules, crystals, MOFs, surfaces, liquids) for simulations on HOKUSAI BigWaterfall2 (HBW2), for any simulation code - including turning a disordered or partially occupied CIF into a clean, ordered cell. Use whenever the user wants to build, convert, clean up, or sanity-check a structure, brings a CIF/XYZ/PDB/POSCAR/SMILES to run, or asks about partial occupancies, conventional vs primitive cells, or X-ray hydrogen positions. Code-specific conversion lives in a subfolder per code (cp2k/ for CP2K).
---

# Preparing structures for HOKUSAI BigWaterfall2 (HBW2)

This skill covers what every simulation code needs from a structure: get
it, make it a single ordered cell, check it, put it on the cluster.
Writing it in one code's input format is in that code's subfolder:

| code | read | then |
|---|---|---|
| CP2K | `cp2k/cp2k.md` | `hokusai-cp2k-single-point`, `-geo-opt` or `-aimd` |

When another code needs a converter, add a subfolder beside `cp2k/`. Keep
this file code-neutral.

## Contract

- **Reads:** the user's structure (CIF, XYZ, PDB, POSCAR or SMILES) and,
  for CP2K, `cp2k/cp2k.md`; after an MD run, its trajectory.
- **Writes:** an ordered extended XYZ and a `README` per system under
  `~/agent/work/<project>/structures/<system>/` on the cluster; locally
  the converted files and check output; analysis JSON for trajectories.
- **Tools:** `structure_to_extxyz`, `cif_inspect`, `structure_check`,
  `framework_check`, `trajectory_monitor`, `structure_stretch_xh`,
  `cp2k_kinds`, `cp2k_make_subsys`, `trajectory_rdf`, `trajectory_msd`,
  `trajectory_vdos`, `gap_compare`, `pdos_read`, `fs_mkdir`, `fs_upload`.
- **Preconditions:** the structure's source is known; the user's yes
  before any structure edit (occupancy choice, supercell, added or moved
  atoms).
- **Done when:** the structure is one ordered cell that passed the checks
  and sits on the cluster with its `README`; report the files, a table of
  cell, atom count and formula, check results and caveats.

## The common format: extended XYZ

Every tool here reads **extended XYZ with the cell on line 2**
(`Lattice="ax ay az bx by bz cx cy cz"`, rows are the cell vectors).
Isolated molecules get a box too.

## Where each tool runs

| tool | needs | where |
|---|---|---|
| `structure_to_extxyz` tool (any format → extended XYZ; yagura) | ASE in the yagura server | the user's machine |
| `cif_inspect` tool (sites and occupancies of a CIF; yagura) | ASE in the yagura server | the user's machine |
| `scripts/to_extxyz.py`, `scripts/inspect_cif.py` (the same, by hand) | ASE | the user's machine |
| `examples/build_uio66.py` (worked MOF build) | ASE, spglib | the user's machine |
| `structure_check` tool (checks one static structure; the yagura server). MD frames go to `framework_check` / `trajectory_monitor` instead: thermal C-H trips `short_xh` | nothing | the user's machine, on a local file |
| `scripts/geomcheck.py` (the same checks, by hand) | numpy | anywhere, including the HOKUSAI BigWaterfall2 (HBW2) login node: `/usr/bin/python3.12 -I geomcheck.py x.xyz` |
| `cp2k_kinds` (rookery) + `cp2k_make_subsys` (hyogo) (CP2K &SUBSYS) | nothing | kinds on the login node, the file on the user's machine; see `cp2k/cp2k.md` |
| `structure_stretch_xh` tool (X-H bond lengths; yagura) | nothing | the user's machine |
| `cp2k/make_subsys.py` (all of the CP2K step, by hand) | numpy and the CP2K data folder | the login node, next to the CP2K build |
| `trajectory_rdf`, `trajectory_msd`, `trajectory_vdos` tools (MD analysis; yagura) | nothing | the user's machine, on a downloaded trajectory |
| `gap_compare` tool (a computed band gap against experiment or another functional; yagura) | nothing | the user's machine, on `cp2k_parse_output`'s `gap_ev` |
| `pdos_read` tool (band edges and their character from CP2K .pdos files; yagura) | nothing | the user's machine, on the downloaded .pdos files |
| `scripts/trajectory.py` (the same analysis, by hand) | numpy | anywhere: in a job next to a long trajectory, rather than downloading it |

On the login node, run these text tools with `/usr/bin/python3.12 -I`.
Install ASE locally (`pip install ase spglib`) rather than on the cluster.

On HOKUSAI BigWaterfall2 (HBW2) there is no Python or conda module. Use the system
`/usr/bin/python3.12`, which has numpy. Its default `python3` is 3.6, which is
too old, so always call `python3.12` explicitly.

- **CSD:** RIKEN holds a licence, so the user can download CIFs from the CCDC
  web search on their own machine.
- **Copying files by hand:** from the Mac with the `hokusai` alias, use
  `/usr/bin/scp FILE hokusai:~/<path>/`. It must be the system scp, because
  the ssh config uses `UseKeychain`. The login hosts are hokusai1-4.riken.jp;
  `/home` is shared, so any of them works.

## 1. Get the structure

Ask where it comes from; don't invent coordinates.

| source | how |
|---|---|
| user's file (CIF, XYZ, PDB, POSCAR) | `structure_to_extxyz`. XYZ and PDB often lack a cell; ask for one or pass `vacuum` for a molecule |
| crystal / MOF from a database | the user downloads the CIF (CSD through the CCDC web search, if the user's institution has a licence; COD; Materials Project). Note the entry and deposition number |
| small molecule by name or SMILES | RDKit or Open Babel to 3D (`obabel -:"<smiles>" --gen3d -O mol.xyz`), or `ase.build.molecule`, then `structure_to_extxyz(..., vacuum=6)` |
| bulk, surface, supercell | `ase.build.bulk`, `ase.build.surface` / `fcc111`, `atoms.repeat((n, m, k))` |
| liquid or solvated box | Packmol at the experimental density; say what density was used |

## 2. Make it one ordered cell (crystals and MOFs)

A deposited CIF is an average over many cells, not one real cell. **Read
`references/crystal-to-cell.md` before converting any CIF**, and for MOFs
work through `cif_inspect` (its `partial` and `partial_groups`):

- **Partial occupancies:**
  - two positions of one atom: keep the major one;
  - linker atoms below 1: vacancies, so force them to 1 for the ideal
    structure;
  - extra low-occupancy atoms (solvent, modulator): drop them;
  - mixed O/OH on symmetric sites: order them by hand.

  Converting naively with ASE counts every partial site as a full atom.
  CCDC 1405739 read with `ase.io.read` gives C192H128O288Zr24 instead of
  C192H112O128Zr24.
- **Settle the choices with the user** before building: ideal or
  as-deposited defects, node protonation state, cell size. They change the
  science.
- **Conventional or primitive cell:** a face-centred lattice has a primitive
  cell a quarter the size (UiO-66: 456 vs 114 atoms). Build both from one
  source. For Gamma-point DFT, every *perpendicular width* should be
  above ~10 Å, not just the cell lengths.
- **Manually placed sites need every centring translation** (F lattice: 4).
  Compare the atom count with Z × the primitive count.
- **X-ray hydrogens are short** (C-H ≈ 0.95 Å instead of ~1.08). Say so.
  Either relax them, or stretch them for a timing run
  (`structure_stretch_xh(path, out_path, length_a=1.08)`).

`examples/build_uio66.py` is a complete worked build (ideal hydroxylated
UiO-66 from CCDC 1405739), and `references/uio66-1405739.md` records each
site decision and the numbers it must reproduce. Copy and adapt it for
other frameworks.

## 3. Check it

```text
structure_check(path="structure.xyz")      # a file on this machine
```

For a file on the cluster, `fs_download` it first (structures are small).
Without the yagura server, run the same checks by hand:
`/usr/bin/python3.12 -I geomcheck.py structure.xyz` (`--json` for the same
fields), which exits 1 if it flags anything.

It returns composition, cell lengths, angles, volume and perpendicular
widths, and the shortest distance per element pair. `flags` lists overlaps
below 0.7 Å (`overlap`: disorder left in, duplicated atoms) and C-H or N-H
below 1.0 Å (`short_xh`: X-ray H); `ok` is false if anything is flagged. Also report, and check
against known values where they exist:

- the formula is the intended one and charge-neutral (or the intended charge);
- the density (ideal UiO-66: 1.240 g/cm³);
- for crystals: the space group (`spglib`), and a bond-length table by
  element pair.

Then ask the user what only they know: **charge**, **spin multiplicity**
and **periodicity**. `structure_to_extxyz` returns which multiplicities the
electron count allows (`multiplicities`). Never guess these: a wrong charge or spin silently
gives a different system.

By eye:
- isolated molecules: ≥ 10 Å between periodic images, or a non-periodic setup;
- slabs: enough layers, ≥ 15 Å of vacuum, and a dipole correction if polar;
- supercells: no atom sees its own image within the interaction range;
- hydrogens: often missing from crystallographic and PDB files.

## 4. Stage it on HOKUSAI BigWaterfall2 (HBW2)

Keep each system together under
`~/agent/work/<project>/structures/<system>/`: the source file, the
extended XYZ, and a short `README` (source and deposition number, charge,
multiplicity, every edit made). One file per `fs_upload` call, with the
full remote path:

```text
fs_mkdir(facility="hokusai", path="~/agent/work/<project>/structures/<system>")
fs_upload(facility="hokusai", local_path="UiO66-prim.xyz",
          remote_path="~/agent/work/<project>/structures/<system>/UiO66-prim.xyz")
```

Report to the user: the files written, a table of cell, atom count and
formula, the check results, and caveats (unrelaxed geometry, short C-H,
experimental cell). Then hand over to the code's subfolder.

## 5. Analyse a trajectory

After an MD run, three yagura tools read the trajectory: multi-frame
extended XYZ, or CP2K's `PROJECT-pos-1.xyz`, which has no cell, so pass
`cell` (3 lengths or a 3×3 matrix, Å; from the input's `&CELL`). Each
takes `frames="START:STOP:STEP"`; drop the equilibration part.

| tool | gives | units |
|---|---|---|
| `trajectory_rdf(path, pairs=["O-H"])` | g(r) per pair, its peaks, first minimum and coordination number | r in Å |
| `trajectory_msd(path, elements=["O"], dt_fs=...)` | MSD and D from a linear fit over `fit_ps` | ps, Å², D in Å²/ps and cm²/s |
| `trajectory_vdos(path, dt_fs=...)` | vibrational density of states and its main peaks | cm⁻¹ |

`dt_fs` is the time between saved frames: CP2K's `TIMESTEP` times
`MOTION/PRINT/TRAJECTORY/EACH/MD`. Report D only when `loglog_slope` is
near 1 (diffusive), and say the VDOS comes from positions differenced into
velocities (its `velocities` field). For a trajectory too large to
download, run `/usr/bin/python3.12 -I trajectory.py rdf|msd|vdos ...` in a
job beside it; it prints the same JSON.
