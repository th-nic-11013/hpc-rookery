"""raspa_check_input: catch a bad RASPA3 input folder before a job spends compute on it.

RASPA3 has no parse-only mode (CP2K has `--check`), so the check has two parts, as
cp2k_check_input's design (read on the login node, a scratch folder of its own,
nothing else written):

1. A static check of the folder RASPA3 runs in (always): simulation.json,
   force_field.json, each component's <Name>.json and each framework's <Name>.cif
   parse, and agree with each other: every pseudo atom a framework or molecule uses
   is defined, the box is at least twice the cutoff wide in every direction (minimum
   image), the cycle counts and move probabilities are usable, a GCMC component has
   a pressure, a TMMC system has its macrostate range. Reads the files on the login
   node (one cat in the folder) or locally (local=true, before the upload).
2. A dry run (dry_run=true, the folder on the cluster): the folder's .json/.cif are
   copied to a scratch folder, simulation.json is cut to 0+0+1 cycles (molecules to
   create capped at DRY_CREATE_MAX), and raspa3 runs there on the login node, one
   thread, DRY_TIMEOUT_S, stdin closed; the scratch folder is removed. HOKUSAI's
   login nodes allow light runs (256 processes, 48 GiB virtual memory per user).
   This is RASPA3's own verdict on everything the static check cannot know (keys it
   rejects, files it finds in RASPA_DIR).

Rules and limits are the constants below.
"""
import json
import math
import re
import shlex

from hpc_agent_core import config
from hpc_agent_core.middleware import run_command
from hpc_codes import packs
from hpc_codes.lammps import _home_path

#: dry run limits: seconds raspa3 may take, molecules it may create at the start
DRY_TIMEOUT_S = 90
DRY_CREATE_MAX = 10
#: the scratch folder's prefix (under $TMPDIR or /tmp on the login node)
SCRATCH = "hpc_codes_raspa_check"
MARK = "==> HPC_CODES_FILE "
#: RASPA3 3.0.x simulation types; another one is a warning (the dry run decides)
SIMULATION_TYPES = ("MonteCarlo", "MonteCarloTransitionMatrix", "MolecularDynamics", "Minimization")
CHARGE_METHODS = ("Ewald", "None")
#: move probabilities that insert or delete molecules: the component's system needs a pressure
SWAP_MOVES = ("SwapProbability", "CBMC_SwapProbability", "CFCMC_SwapProbability",
              "CFCMC_CBMC_SwapProbability", "GibbsSwapProbability", "GibbsCFCMC_SwapProbability")
CYCLE_KEYS = ("NumberOfCycles", "NumberOfInitializationCycles", "NumberOfEquilibrationCycles", "PrintEvery")
#: RASPA3's framework charge sources (Systems[k].UseChargesFrom; absent = PseudoAtoms)
CHARGES_FROM = ("PseudoAtoms", "CIF_File", "ChargeEquilibration")
#: |net framework charge| (e) above which an Ewald run is warned
CHARGE_TOL = 0.01
#: first lines of the raspa3 output kept in the dry run's report
OUT_LINES = 20


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _json(name: str, text: str | None, errors: list) -> object:
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        errors.append(f"{name}: not valid JSON (line {e.lineno}, column {e.colno}: {e.msg})")
        return None


def _cif_float(word: str) -> float:
    return float(re.sub(r"\(\d+\)$", "", word))


def read_cif(text: str) -> dict:
    """Cell (a, b, c, alpha, beta, gamma), the atom site labels, their _atom_site_charge
    and _atom_site_type_symbol (None where absent) of a P1 CIF."""
    cell, labels, charges, types = {}, [], [], []
    for key in ("a", "b", "c"):
        m = re.search(rf"^_cell_length_{key}\s+(\S+)", text, re.M)
        cell[key] = _cif_float(m.group(1)) if m else None
    for key in ("alpha", "beta", "gamma"):
        m = re.search(rf"^_cell_angle_{key}\s+(\S+)", text, re.M)
        cell[key] = _cif_float(m.group(1)) if m else 90.0
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            cols, j = [], i + 1
            while j < len(lines) and lines[j].strip().startswith("_"):
                cols.append(lines[j].strip().split()[0])
                j += 1
            if "_atom_site_label" in cols:
                li = cols.index("_atom_site_label")
                qi = cols.index("_atom_site_charge") if "_atom_site_charge" in cols else None
                ti = cols.index("_atom_site_type_symbol") if "_atom_site_type_symbol" in cols else None
                while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(("_", "loop_", "#")):
                    words = lines[j].split()
                    if len(words) >= len(cols):
                        labels.append(words[li])
                        charges.append(_cif_float(words[qi]) if qi is not None else None)
                        types.append(words[ti] if ti is not None else None)
                    j += 1
            i = j
        else:
            i += 1
    return {"cell": cell, "labels": labels, "charges": charges, "types": types}


def widths(lengths, angles_deg, cells) -> list[float]:
    """Perpendicular widths of a box of cells (n_a, n_b, n_c) of a triclinic unit cell."""
    a, b, c = lengths
    al, be, ga = (math.radians(x) for x in angles_deg)
    ca, cb, cg, sg = math.cos(al), math.cos(be), math.cos(ga), math.sin(ga)
    vol = a * b * c * math.sqrt(max(0.0, 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg))
    # |b x c|, |c x a|, |a x b|
    areas = (b * c * math.sin(al), c * a * math.sin(be), a * b * sg)
    return [n * vol / s if s else 0.0 for n, s in zip(cells, areas)]


def _pseudo_of(label: str, names: set) -> str | None:
    """The pseudo atom a CIF label names: the label, else without its trailing digits."""
    if label in names:
        return label
    base = re.sub(r"\d+$", "", label)
    return base if base in names else None


def static_check(files: dict) -> dict:
    """The verdict on one input folder's files ({name: text}); no I/O."""
    errors, warnings, missing = [], [], []
    summary = {"simulation_type": None, "systems": [], "components": [], "cutoff_A": None}
    sim = _json("simulation.json", files.get("simulation.json"), errors)
    if "simulation.json" not in files:
        errors.append("simulation.json: not in the folder")
    if not isinstance(sim, dict):
        if sim is not None:
            errors.append("simulation.json: not a JSON object")
        return {"errors": errors, "warnings": warnings, "missing_files": missing, "summary": summary}

    stype = sim.get("SimulationType")
    summary["simulation_type"] = stype
    if stype is None:
        errors.append("simulation.json: no SimulationType")
    elif stype not in SIMULATION_TYPES:
        warnings.append(f"SimulationType {stype!r} is not one of {list(SIMULATION_TYPES)}")
    for key in CYCLE_KEYS:
        if key in sim and not (_int(sim[key]) and sim[key] >= 0):
            errors.append(f"{key} {sim[key]!r}: not a whole number >= 0")
    if not (_int(sim.get("NumberOfCycles")) and sim["NumberOfCycles"] >= 1):
        errors.append(f"NumberOfCycles {sim.get('NumberOfCycles')!r}: production needs at least 1 cycle")
    if "PrintEvery" in sim and sim["PrintEvery"] == 0:
        errors.append("PrintEvery 0: RASPA3 prints every 0th cycle (division by zero); use >= 1")
    elif _int(sim.get("PrintEvery")) and _int(sim.get("NumberOfCycles")) \
            and sim["PrintEvery"] > sim["NumberOfCycles"] > 0:
        warnings.append(f"PrintEvery {sim['PrintEvery']} > NumberOfCycles {sim['NumberOfCycles']}: "
                        "production prints no report")
    if "RandomSeed" in sim and not _int(sim["RandomSeed"]):
        errors.append(f"RandomSeed {sim['RandomSeed']!r}: not a whole number")

    # the force field: in the folder, unless simulation.json names a shipped one
    ff = _json("force_field.json", files.get("force_field.json"), errors)
    names, charge_of, lj, element_of = set(), {}, set(), {}
    if "force_field.json" not in files:
        if "ForceField" in sim:
            warnings.append(f"no force_field.json in the folder: RASPA3 takes ForceField "
                            f"{sim['ForceField']!r} from RASPA_DIR (unchecked here)")
        else:
            errors.append("force_field.json: not in the folder")
            missing.append("force_field.json")
    if isinstance(ff, dict):
        atoms = ff.get("PseudoAtoms")
        if not isinstance(atoms, list) or not atoms:
            errors.append("force_field.json: no PseudoAtoms")
            atoms = []
        for a in atoms:
            n = a.get("name") if isinstance(a, dict) else None
            if not isinstance(n, str) or not n:
                errors.append(f"force_field.json: a pseudo atom without a name: {a!r}")
                continue
            if n in names:
                errors.append(f"force_field.json: pseudo atom {n!r} defined twice")
            names.add(n)
            for key in ("mass", "charge"):
                if key in a and not _num(a[key]):
                    errors.append(f"force_field.json: {n} {key} {a[key]!r} is not a number")
            charge_of[n] = a.get("charge", 0.0) if _num(a.get("charge", 0.0)) else 0.0
            if isinstance(a.get("element"), str) and a.get("element"):
                element_of[n] = a["element"]
        for s in ff.get("SelfInteractions") or []:
            n = s.get("name") if isinstance(s, dict) else None
            if n not in names:
                errors.append(f"force_field.json: SelfInteractions names {n!r}, not a pseudo atom")
                continue
            p = s.get("parameters")
            if not (isinstance(p, list) and p and all(_num(x) for x in p)):
                errors.append(f"force_field.json: SelfInteractions {n} parameters {p!r} are not numbers")
            lj.add(n)
        for s in ff.get("BinaryInteractions") or []:
            pair = (s.get("names") or []) if isinstance(s, dict) else []
            for n in pair:
                if n not in names:
                    errors.append(f"force_field.json: BinaryInteractions names {n!r}, not a pseudo atom")
        cutoffs = []
        for key in ("CutOffVDW", "CutOffCoulomb"):
            if key in ff:
                if _num(ff[key]) and ff[key] > 0:
                    cutoffs.append(ff[key])
                else:
                    errors.append(f"force_field.json: {key} {ff[key]!r} is not a positive number")
        summary["cutoff_A"] = max(cutoffs) if cutoffs else None
    if "CutOffVDW" in sim or "CutOffCoulomb" in sim:
        extra = [sim[k] for k in ("CutOffVDW", "CutOffCoulomb") if _num(sim.get(k))]
        if extra:
            summary["cutoff_A"] = max(extra + ([summary["cutoff_A"]] if summary["cutoff_A"] else []))
    used = set()

    def use(atom: str, where: str):
        used.add(atom)
        if names and atom not in names:
            errors.append(f"{where}: pseudo atom {atom!r} is not in force_field.json")

    systems = sim.get("Systems")
    if not isinstance(systems, list) or not systems:
        errors.append("simulation.json: no Systems")
        systems = []
    framework_charge = None
    for k, s in enumerate(systems):
        if not isinstance(s, dict):
            errors.append(f"Systems[{k}]: not an object")
            continue
        kind, label = s.get("Type"), f"Systems[{k}]"
        row = {"type": kind, "name": s.get("Name")}
        t = s.get("ExternalTemperature")
        if t is None:
            warnings.append(f"{label}: no ExternalTemperature (RASPA3's default is used)")
        elif not (_num(t) and t > 0):
            errors.append(f"{label}: ExternalTemperature {t!r} is not a positive number")
        cm = s.get("ChargeMethod")
        if cm is not None and cm not in CHARGE_METHODS:
            warnings.append(f"{label}: ChargeMethod {cm!r} is not one of {list(CHARGE_METHODS)}")
        lengths = angles = None
        cells = s.get("NumberOfUnitCells", [1, 1, 1])
        q_from = s.get("UseChargesFrom", "PseudoAtoms")
        if kind == "Framework" and q_from not in CHARGES_FROM:
            errors.append(f"{label}: UseChargesFrom {q_from!r} is not one of {list(CHARGES_FROM)}")
        if kind == "Framework":
            row["charges_from"] = q_from
            name = s.get("Name")
            if not isinstance(cells, list) or len(cells) != 3 or not all(_int(n) and n >= 1 for n in cells):
                errors.append(f"{label}: NumberOfUnitCells {cells!r} is not three whole numbers >= 1")
                cells = None
            cif = f"{name}.cif"
            if not isinstance(name, str) or not name:
                errors.append(f"{label}: a Framework without a Name")
            elif cif not in files:
                errors.append(f"{cif}: not in the folder (framework {name!r})")
                missing.append(cif)
            else:
                parsed = read_cif(files[cif])
                c = parsed["cell"]
                if None in (c["a"], c["b"], c["c"]):
                    errors.append(f"{cif}: no _cell_length_a/b/c")
                else:
                    lengths, angles = (c["a"], c["b"], c["c"]), (c["alpha"], c["beta"], c["gamma"])
                if not parsed["labels"]:
                    errors.append(f"{cif}: no atom sites (_atom_site_label loop)")
                bad = sorted({l for l in parsed["labels"] if names and _pseudo_of(l, names) is None})
                for l in bad:
                    errors.append(f"{cif}: atom label {l!r} is not a pseudo atom in force_field.json")
                hits = [_pseudo_of(l, names) for l in parsed["labels"]] if names else []
                for h in hits:
                    if h:
                        used.add(h)
                row["atoms"] = len(parsed["labels"]) * (math.prod(cells) if cells else 1)
                # a site's type symbol and its pseudo atom's element must agree (a typing file's
                # types are labels; one given to the wrong element would get the wrong LJ/mass)
                clash = sorted({(l, t, element_of[h]) for l, t, h in zip(parsed["labels"], parsed["types"], hits)
                                if h and t and h in element_of and element_of[h] and t != element_of[h]})
                for l, t, e in clash[:10]:
                    errors.append(f"{cif}: site {l!r} is type symbol {t} but pseudo atom {_pseudo_of(l, names)!r} "
                                  f"is element {e} in force_field.json")
                n_cells = math.prod(cells) if cells else 1
                if q_from == "CIF_File":
                    lack = sum(1 for q in parsed["charges"] if q is None)
                    if lack:
                        errors.append(f"{cif}: UseChargesFrom CIF_File but {lack} of {len(parsed['labels'])} "
                                      "sites have no _atom_site_charge")
                    else:
                        q = sum(parsed["charges"]) * n_cells
                        framework_charge = round((framework_charge or 0.0) + q, 6)
                        if cm == "Ewald" and abs(q) > CHARGE_TOL:
                            warnings.append(f"{cif}: the framework's net charge is {q:+.4f} e with Ewald "
                                            "(CIF charges, UseChargesFrom CIF_File): check the charges")
                elif q_from == "ChargeEquilibration":
                    warnings.append(f"{cif}: UseChargesFrom ChargeEquilibration: RASPA3 computes the "
                                    "framework charges (Wilmer-Snurr EQeq) at start-up, so their total is "
                                    "not checked here; read the charges and the convergence RASPA3 prints "
                                    "(its manual's IRMOF-1 example reports 'no solution found'; a dry run "
                                    "shows it) and quote loadings only with DFT charges")
                    if names and not bad and any(abs(charge_of[h]) > 0 for h in hits):
                        warnings.append(f"{cif}: force_field.json gives the framework pseudo atoms "
                                        "charges, which ChargeEquilibration replaces")
                elif names and not bad:
                    q = sum(charge_of[h] for h in hits) * n_cells
                    framework_charge = round((framework_charge or 0.0) + q, 6)
                    if cm == "Ewald" and abs(q) > CHARGE_TOL:
                        warnings.append(f"{cif}: the framework's net charge is {q:+.4f} e with Ewald "
                                        "(force_field.json charges): check the charges")
        elif kind == "Box":
            lengths = s.get("BoxLengths")
            angles = s.get("BoxAngles", [90.0, 90.0, 90.0])
            if not (isinstance(lengths, list) and len(lengths) == 3 and all(_num(x) and x > 0 for x in lengths)):
                errors.append(f"{label}: BoxLengths {lengths!r} is not three positive numbers")
                lengths = None
            if not (isinstance(angles, list) and len(angles) == 3 and all(_num(x) and 0 < x < 180 for x in angles)):
                errors.append(f"{label}: BoxAngles {angles!r} is not three angles in (0, 180)")
                lengths = None
            cells = [1, 1, 1]
        else:
            errors.append(f"{label}: Type {kind!r} is not Framework or Box")
        if lengths and angles and cells:
            w = widths(lengths, angles, cells)
            row["min_width_A"] = round(min(w), 3)
            cut = summary["cutoff_A"]
            if cut and min(w) < 2 * cut:
                errors.append(f"{label}: the box is {min(w):.2f} A wide across one direction, under twice "
                              f"the cutoff ({2 * cut:g} A): add unit cells or shorten the cutoff "
                              "(minimum image)")
        if stype == "MonteCarloTransitionMatrix":
            lo, hi = s.get("MacroStateMinimumNumberOfMolecules"), s.get("MacroStateMaximumNumberOfMolecules")
            if not (_int(lo) and _int(hi) and 0 <= lo < hi):
                errors.append(f"{label}: TMMC needs MacroStateMinimumNumberOfMolecules < "
                              f"MacroStateMaximumNumberOfMolecules, whole numbers (got {lo!r}, {hi!r})")
        summary["systems"].append(row)
    summary["framework_charge"] = framework_charge

    comps = sim.get("Components")
    if not isinstance(comps, list) or not comps:
        errors.append("simulation.json: no Components")
        comps = []
    for k, c in enumerate(comps):
        if not isinstance(c, dict) or not isinstance(c.get("Name"), str) or not c.get("Name"):
            errors.append(f"Components[{k}]: no Name")
            continue
        name, label = c["Name"], f"component {c['Name']!r}"
        summary["components"].append(name)
        probs = {key: v for key, v in c.items() if key.endswith("Probability")}
        for key, v in probs.items():
            if not (_num(v) and v >= 0):
                errors.append(f"{label}: {key} {v!r} is not a number >= 0")
        if not any(_num(v) and v > 0 for v in probs.values()):
            errors.append(f"{label}: no move has a probability above 0")
        if "FugacityCoefficient" in c and not (_num(c["FugacityCoefficient"]) and c["FugacityCoefficient"] > 0):
            errors.append(f"{label}: FugacityCoefficient {c['FugacityCoefficient']!r} is not a positive number")
        swaps = [key for key in SWAP_MOVES if _num(c.get(key)) and c[key] > 0]
        if swaps:
            for j, s in enumerate(systems):
                p = s.get("ExternalPressure") if isinstance(s, dict) else None
                if not (_num(p) and p > 0):
                    errors.append(f"{label}: {swaps[0]} inserts and deletes molecules but Systems[{j}] "
                                  f"has no positive ExternalPressure (got {p!r})")
        n = c.get("CreateNumberOfMolecules", 0)
        counts = n if isinstance(n, list) else [n]
        if not all(_int(x) and x >= 0 for x in counts) or (isinstance(n, list) and len(n) != len(systems)):
            errors.append(f"{label}: CreateNumberOfMolecules {n!r} is not a whole number >= 0 "
                          "(or one per system)")
        mol = f"{name}.json"
        if mol not in files:
            errors.append(f"{mol}: not in the folder (component {name!r})")
            missing.append(mol)
            continue
        m = _json(mol, files[mol], errors)
        if not isinstance(m, dict):
            continue
        atoms = m.get("pseudoAtoms")
        if not isinstance(atoms, list) or not atoms:
            errors.append(f"{mol}: no pseudoAtoms")
            continue
        for a in atoms:
            if not (isinstance(a, list) and len(a) == 2 and isinstance(a[0], str)
                    and isinstance(a[1], list) and len(a[1]) == 3 and all(_num(x) for x in a[1])):
                errors.append(f"{mol}: pseudo atom entry {a!r} is not [name, [x, y, z]]")
                continue
            use(a[0], mol)
        for key in ("CriticalTemperature", "CriticalPressure", "AcentricFactor"):
            if swaps and key not in m:
                warnings.append(f"{mol}: no {key}: the fugacity uses the ideal gas "
                                "(set FugacityCoefficient, or give the critical constants)")
                break

    # an atom in use with neither Lennard-Jones nor charge does nothing
    for a in sorted(used):
        if names and a in names and a not in lj and not charge_of.get(a):
            warnings.append(f"pseudo atom {a!r} has no SelfInteractions entry and no charge: it "
                            "interacts with nothing")
    return {"errors": errors, "warnings": warnings, "missing_files": missing, "summary": summary}


def dry_simulation(sim: dict) -> dict:
    """simulation.json for the dry run: 0+0+1 cycles, few molecules created at the start."""
    out = dict(sim, NumberOfInitializationCycles=0, NumberOfEquilibrationCycles=0, NumberOfCycles=1,
               PrintEvery=1)
    comps = []
    for c in sim.get("Components") or []:
        if isinstance(c, dict) and "CreateNumberOfMolecules" in c:
            n = c["CreateNumberOfMolecules"]
            c = dict(c, CreateNumberOfMolecules=[min(x, DRY_CREATE_MAX) for x in n]
                     if isinstance(n, list) else min(n, DRY_CREATE_MAX))
        comps.append(c)
    out["Components"] = comps
    return out


def _split(lines: list[str]) -> dict:
    """{file name: text} from the MARK-delimited cat output."""
    files, name, buf = {}, None, []
    for l in lines:
        if l.startswith(MARK):
            if name:
                files[name] = "\n".join(buf)
            name, buf = l[len(MARK):].strip(), []
        elif name:
            buf.append(l)
    if name:
        files[name] = "\n".join(buf)
    return files


def _read_local(folder: str) -> dict:
    from pathlib import Path
    d = Path(folder).expanduser()
    if not d.is_dir():
        raise ValueError(f"{folder}: not a folder")
    return {p.name: p.read_text(errors="replace") for p in sorted(d.iterdir())
            if p.is_file() and p.suffix in (".json", ".cif")}


def _read_remote(facility: str, folder: str) -> dict:
    d = _home_path(folder)
    body = (f"cd {d} || exit 3; for f in *.json *.cif; do [ -f \"$f\" ] && "
            f"{{ echo {shlex.quote(MARK)}\"$f\"; cat \"$f\"; echo; }}; done; true")
    out = run_command(facility, f"( {body} ) </dev/null 2>&1", timeout=60)
    lines = out.rstrip("\n").splitlines()
    if not any(l.startswith(MARK) for l in lines):
        raise ValueError(f"{folder}: no .json or .cif files there (or no such folder): {' '.join(lines[-3:])}")
    return _split(lines)


def dry_run_body(folder: str, binary: str, env: str, sim_text: str) -> str:
    """The login-node dry run: scratch copy, cut simulation.json, raspa3, remove the scratch."""
    tag = "HPC_CODES_SIM_EOF"
    return (f't=$(mktemp -d "${{TMPDIR:-/tmp}}/{SCRATCH}.XXXXXX") || exit 4; '
            f'cp {_home_path(folder)}/*.json {_home_path(folder)}/*.cif "$t"/ 2>/dev/null; '
            f"cat > \"$t/simulation.json\" <<'{tag}'\n{sim_text}\n{tag}\n"
            f"source {env} >/dev/null 2>&1; cd \"$t\" && "
            f"OMP_NUM_THREADS=1 timeout {DRY_TIMEOUT_S} {binary} > stdout.txt 2> stderr.txt; rc=$?; "
            f"echo RC=$rc; echo {shlex.quote(MARK)}stderr; tail -n 30 stderr.txt; "
            f"echo {shlex.quote(MARK)}stdout; tail -n 10 stdout.txt; "
            f"echo {shlex.quote(MARK)}output; cat output/output_*.txt 2>/dev/null | "
            f"grep -E 'Simulation finished|[Ee]rror|[Ww]arning' | head -n {OUT_LINES}; "
            f'cd / && rm -rf "$t"; true')


def dry_verdict(lines: list[str]) -> dict:
    rc = next((l[3:].strip() for l in lines if l.startswith("RC=")), None)
    parts = _split(lines)
    code = int(rc) if rc and rc.lstrip("-").isdigit() else None
    stderr = [l for l in parts.get("stderr", "").splitlines() if l.strip()]
    output = [l for l in parts.get("output", "").splitlines() if l.strip()]
    return {"ran": code is not None, "exit_code": code, "timed_out": code == 124, "ok": code == 0,
            "finished": any("Simulation finished" in l for l in output),
            "errors": [l for l in stderr + output if re.search(r"error|terminate|what\(\)|exception", l, re.I)][:20],
            "stderr_tail": stderr[-20:], "stdout_tail": [l for l in parts.get("stdout", "").splitlines()
                                                          if l.strip()][-10:]}


def check_input(facility: str, input_dir: str, local: bool = False, dry_run: bool = False,
                build_id: str | None = None) -> dict:
    if local and dry_run:
        raise ValueError("dry_run runs raspa3 on the login node: upload the folder, then check it there "
                         "(local=false)")
    if not local:
        config.require_facility_configuration(facility)
    files = _read_local(input_dir) if local else _read_remote(facility, input_dir.rstrip("/"))
    verdict = static_check(files)
    errors, warnings = verdict["errors"], verdict["warnings"]
    result = {"input_dir": input_dir, "local": local, "files": sorted(files), "errors": errors,
              "warnings": warnings, "summary": verdict["summary"], "dry_run": None, "build_id": None}
    if dry_run:
        # a file missing from the folder may be one RASPA3 finds in RASPA_DIR: the dry run decides
        missing = verdict["missing_files"]
        blocking = [e for e in errors if not any(e.startswith(f"{m}: not in the folder") for m in missing)]
        sim = json.loads(files["simulation.json"]) if "simulation.json" in files and not any(
            e.startswith("simulation.json") for e in errors) else None
        if blocking or sim is None:
            warnings.append("dry run skipped: fix the errors first")
        else:
            build = packs.resolve_build(facility, "raspa", build_id)
            result["build_id"] = build["build_id"]
            binary = _home_path(f"{build['install_path'].rstrip('/')}/bin/raspa3")
            body = dry_run_body(input_dir.rstrip("/"), binary, _home_path(build["env_script"]),
                                json.dumps(dry_simulation(sim), indent=2))
            out = run_command(facility, f"( {body} ) </dev/null 2>&1", timeout=DRY_TIMEOUT_S + 60)
            dry = dry_verdict(out.rstrip("\n").splitlines())
            result["dry_run"] = dry
            if dry["ok"] and missing:
                errors[:] = blocking
                warnings.append(f"not in the folder, but raspa3 found them (RASPA_DIR): {missing}")
            elif dry["timed_out"]:
                errors.append(f"dry run: raspa3 did not finish 0+0+1 cycles in {DRY_TIMEOUT_S} s on the "
                              "login node: inconclusive; time a short run in a job")
            elif not dry["ok"]:
                errors.append(f"dry run: raspa3 exited {dry['exit_code']}: "
                              + ("; ".join(dry["errors"][:3] or dry["stderr_tail"][-3:]) or "no message"))
    result["ok"] = not errors
    return result
