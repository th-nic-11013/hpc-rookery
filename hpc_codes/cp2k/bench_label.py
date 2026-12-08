"""A single-point benchmark input from a cp2k_make_label_batch folder (kairo SP-1b).

A label run (L1) is a single point with the label settings (r2SCAN, 1000/60 Ry
by default), so its timing record must be a single_point of that method: the
NVE AIMD benchmark of bench_input.py never matches it in launch_plan. This
takes one frame's own label.inp and inlines its subsys.inc (the benchmark
scripts copy only the input into each run folder), so the timed input is the
production input itself. It also returns the `system` and `method` blocks
cp2k_bench_records wants, read from the batch manifest and the frame's
subsys.inc, so the record matches launch_plan(..., "single_point", method).

Reads the batch format by its file names (batch.json, fNNNN/label.inp,
fNNNN/subsys.inc), never by importing hyogo: the repositories meet through
tools.
"""
import hashlib
import json
import re
from pathlib import Path

MANIFEST = "batch.json"
KIND = "cp2k-label-batch"

# hyogo's functional keys -> the spelling the records use
FUNCTIONALS = {"revpbe": "revPBE", "pbe": "PBE", "r2scan": "r2SCAN", "pbe0": "PBE0",
               "hse06": "HSE06", "r2scan0": "r2SCAN0", "r2scanh": "r2SCANh"}
HYBRIDS = {"pbe0", "hse06", "r2scan0", "r2scanh"}
DISPERSION = {"zero": "D3", "bj": "D3BJ", "none": None}


def is_batch(path: Path) -> bool:
    return path.is_dir() and (path / MANIFEST).is_file()


def _scf(input_text: str, settings: dict) -> str:
    """The SCF as the records spell it, e.g. 'OT DIIS + FULL_ALL, ENERGY_GAP 0.05,
    atomic guess, EPS_SCF 1e-6', read from the input itself."""
    def kw(key):
        m = re.search(rf"^\s*{key}\s+(\S+)", input_text, re.M | re.I)
        return m.group(1) if m else None
    if re.search(r"^\s*&OT\b", input_text, re.M | re.I):
        parts = [f"OT {kw('MINIMIZER') or 'DIIS'} + {kw('PRECONDITIONER') or 'FULL_ALL'}"]
        if kw("ENERGY_GAP"):
            parts[0] += f", ENERGY_GAP {kw('ENERGY_GAP')}"
    else:
        parts = ["diagonalisation" + (" + smearing" if re.search(r"&SMEAR\b", input_text, re.I) else "")]
    guess = (kw("SCF_GUESS") or "").lower()
    if guess:
        parts.append(f"{guess} guess")
    eps = kw("EPS_SCF")
    if eps:
        parts.append(f"EPS_SCF {float(eps):g}")
    return ", ".join(parts)


def _inline(input_text: str, subsys_text: str, include: str) -> str:
    lines, hit = [], 0
    for line in input_text.splitlines():
        m = re.fullmatch(r"(\s*)@INCLUDE\s+['\"]?(\S+?)['\"]?\s*", line)
        if m and m.group(2) == include:
            hit += 1
            pad = m.group(1)
            lines += [pad + l if l.strip() else l for l in subsys_text.splitlines()]
        else:
            lines.append(line)
    if hit != 1:
        raise ValueError(f"the label input has {hit} '@INCLUDE {include}' lines, not one")
    if re.search(r"^\s*@INCLUDE", "\n".join(lines), re.M):
        raise ValueError("the label input @INCLUDEs another file too; the benchmark copies only "
                         "the input into each run folder")
    return "\n".join(lines) + "\n"


def label_input(batch_dir: str, name: str, frame: str | None = None) -> tuple[str, dict]:
    """(input text, info) for one frame of a label batch, subsys inlined.

    info: frame, natoms, formula, electrons, settings, system and method
    blocks (system label = name), run_type "single_point", warnings."""
    folder = Path(batch_dir).expanduser()
    man = json.loads((folder / MANIFEST).read_text())
    if man.get("kind") != KIND:
        raise ValueError(f"{folder / MANIFEST} is not a cp2k_make_label_batch manifest "
                         f"(kind {man.get('kind')!r})")
    rows = man.get("frames") or []
    if not rows:
        raise ValueError(f"{folder / MANIFEST} lists no frames")
    row = rows[0] if frame is None else next((r for r in rows if r["name"] == frame), None)
    if row is None:
        raise ValueError(f"no frame {frame!r} in {folder / MANIFEST}; e.g. {rows[0]['name']}")
    s = man["settings"]
    if s.get("run_type") != "sp":
        raise ValueError(f"the batch's run_type is {s.get('run_type')!r}, not a single point")
    inp_path = folder / row["name"] / man.get("input", "label.inp")
    sub_path = folder / row["name"] / man.get("subsys", "subsys.inc")
    for p in (inp_path, sub_path):
        if not p.is_file():
            raise ValueError(f"{p} is missing: is the batch complete on this machine?")
    inp, sub = inp_path.read_text(), sub_path.read_text()
    warnings = []
    if man.get("input_sha256") and hashlib.sha256(inp.encode()).hexdigest() != man["input_sha256"]:
        raise ValueError(f"{inp_path} differs from the input the manifest recorded (input_sha256): "
                         "it was edited after cp2k_make_label_batch")
    if row.get("subsys_sha256") and hashlib.sha256(sub.encode()).hexdigest() != row["subsys_sha256"]:
        raise ValueError(f"{sub_path} differs from the manifest's subsys_sha256")
    text = _inline(inp, sub, man.get("subsys", "subsys.inc"))
    # a restart guess would read a .wfn the benchmark folder does not hold
    if re.search(r"^\s*SCF_GUESS\s+RESTART", text, re.M | re.I):
        raise ValueError("the label input starts from a restart wavefunction (guess='previous'); "
                         "a benchmark run needs SCF_GUESS ATOMIC: write the batch with guess='atomic'")

    basis = sorted({re.sub(r"-q\d+$", "", b) for b in
                    re.findall(r"^\s*BASIS_SET\s+(?:ORB\s+)?(\S+)", sub, re.M | re.I)})
    if len(basis) != 1:
        warnings.append(f"the frame uses {len(basis)} basis sets {basis}: method.basis lists them all")
    elements: dict[str, int] = {}
    coord = re.search(r"&COORD\s*\n(.*?)&END\s+COORD", sub, re.S | re.I)
    for line in (coord.group(1).splitlines() if coord else []):
        w = line.split()
        if w and not w[0].upper().startswith(("SCALED", "UNIT")):
            elements[w[0]] = elements.get(w[0], 0) + 1
    periodic = re.search(r"^\s*PERIODIC\s+(\S+)", sub, re.M | re.I)
    f = s["functional"].lower()
    method = {"functional": FUNCTIONALS.get(f, s["functional"]), "basis": "/".join(basis),
              "cutoff_ry": float(s["cutoff"]), "rel_cutoff_ry": float(s["rel_cutoff"]),
              "hybrid": f in HYBRIDS, "scf": _scf(inp, s)}
    if DISPERSION.get(s.get("d3", "none")):
        method["dispersion"] = DISPERSION[s["d3"]]
    system = {"label": name, "atoms": int(row["natoms"]), "elements": elements,
              "periodic": (periodic.group(1).lower() if periodic else "xyz"), "kpoints": "gamma"}
    if row.get("electrons"):
        system["electrons"] = int(row["electrons"])
    if sum(elements.values()) != int(row["natoms"]):
        raise ValueError(f"{sub_path} has {sum(elements.values())} atoms in &COORD, the manifest "
                         f"{row['natoms']}")
    wt = re.search(r"^@SET\s+WALLTIME\s+(\d+)", inp, re.M)
    return text, {"frame": row["name"], "natoms": int(row["natoms"]), "formula": row.get("formula"),
                  "electrons": row.get("electrons"), "settings": s, "system": system,
                  "method": method, "run_type": "single_point",
                  "input_walltime_s": int(wt.group(1)) if wt else None, "warnings": warnings}
