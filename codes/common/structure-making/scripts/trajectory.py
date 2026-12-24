"""Analyse an MD trajectory: RDF, MSD and diffusion, VDOS, Voronoi cells. Numpy only,
except that rdf's pair search uses MDAnalysis or ASE when they are installed and
voronoi needs freud or scipy (--engine).

Usage (light enough for the front end; run it in a job for long trajectories):
    {{FRONT_END_PYTHON}} -I trajectory.py rdf  TRAJ.xyz --pairs O-H O-O [--r-max 6 --bins 120 --engine numpy]
    {{FRONT_END_PYTHON}} -I trajectory.py msd  TRAJ.xyz --elements O --dt-fs 0.5 [--fit-ps 1 5]
    {{FRONT_END_PYTHON}} -I trajectory.py vdos TRAJ.xyz --dt-fs 0.5 [--elements H]
    {{FRONT_END_PYTHON}} -I trajectory.py voronoi TRAJ.xyz [--centres Zr --neighbours O_mu3 O_water --min-face 0.01 --engine scipy]
each with [--cell 12.4 12.4 12.4 | --cell ax ay az bx by bz cx cy cz] [--frames START:STOP:STEP].
Prints one JSON object, the same as yagura's trajectory_rdf / _msd / _vdos / _voronoi tools.

Input is multi-frame xyz: extended xyz with a Lattice="..." line per frame,
or CP2K's PROJECT-pos-1.xyz, which has no cell, so pass --cell. Every frame
must list the same atoms in the same order. Units: positions and cell in A,
dt_fs (the time between consecutive frames in the file: CP2K's TIMESTEP
times MOTION/PRINT/TRAJECTORY/EACH/MD) in fs.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

#: O groups for rdf pairs (water vs framework O of a wet MOF), from the first
#: selected frame and kept by index: O_water = exactly two H within WATER_OH
#: and no C within CARB_CO; O_carboxylate = a C within CARB_CO; O_framework =
#: every O that is not water; O_mu3 = a framework O
#: with no C (mu3-O / mu3-OH). As yagura/framework.py's o_groups (the round-4
#: hand count, swap_counts.py); a copy, since this file also ships alone.
WATER_OH, CARB_CO = 1.2, 1.5
O_GROUPS = ("O_water", "O_carboxylate", "O_framework", "O_mu3")
C_CM_PER_FS = 2.99792458e-5   # speed of light: wavenumber (cm^-1) = frequency (1/fs) / c
MAX_BINS = 1000
#: rdf's pair search. The g(r) itself (groups, self pairs, per-frame normalisation,
#: peaks) is always this file's; an engine only finds the pairs within r_max.
#:   numpy        all pairs, minimum image: no dependency, slow for large systems
#:   mdanalysis   MDAnalysis' grid search (capped_distance), minimum image, single
#:                precision: ~10x faster on 10^4 atoms
#:   ase          ASE's neighbour list over every periodic image: the only engine
#:                for r_max beyond half the smallest cell width
#:   auto         mdanalysis if installed, else numpy; ase when r_max needs images
ENGINES = ("auto", "numpy", "mdanalysis", "ase")
ENGINE_PACKAGE = {"mdanalysis": "MDAnalysis", "ase": "ase"}
#: voronoi's tessellation: freud (voro++, periodic) or scipy (qhull over the periodic images)
VORONOI_ENGINES = ("auto", "freud", "scipy")


def _slice(frames: str) -> slice:
    parts = frames.split(":")
    if len(parts) > 3 or not all(re.fullmatch(r"\s*-?\d*\s*", p) for p in parts):
        raise ValueError(f"frames is START:STOP:STEP like '::10' or '100:'; got {frames!r}")
    vals = [int(p) if p.strip() else None for p in parts]
    if len(vals) == 1:
        raise ValueError(f"frames is a slice START:STOP:STEP, not one frame; got {frames!r}")
    if len(vals) == 3 and vals[2] is not None and vals[2] <= 0:
        raise ValueError("the frames step must be positive")
    return slice(*vals)


def _cell(cell) -> np.ndarray:
    a = np.asarray(cell, float).ravel()
    if a.size == 3:
        return np.diag(a)
    if a.size == 9:
        return a.reshape(3, 3)
    raise ValueError("cell is 3 lengths (orthorhombic) or a 3x3 matrix of cell vectors as rows, in A")


def read(path, cell=None, frames: str = ":") -> dict:
    """The selected frames: elements, positions (F, N, 3) in A, cells
    (F, 3, 3), each frame's time = stamp in fs if every comment has one."""
    lines = Path(path).read_text().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    try:
        n = int(lines[0])
    except (IndexError, ValueError):
        raise ValueError(f"{path} is not an xyz file: line 1 should be the atom count") from None
    block = n + 2
    if len(lines) % block:
        raise ValueError(f"{len(lines)} lines is not a whole number of {n}-atom frames: every "
                         "frame must have the same atoms (no variable atom count)")
    step = _slice(frames).indices(len(lines) // block)[2]
    idx = list(range(len(lines) // block))[_slice(frames)]
    if not idx:
        raise ValueError(f"frames {frames!r} selects none of the {len(lines) // block} frames")
    el = np.array([l.split()[0] for l in lines[2:2 + n]])
    for k in (idx[0], idx[-1]):
        if lines[k * block].strip() != str(n) or \
                [l.split()[0] for l in lines[k * block + 2:k * block + 2 + n]] != list(el):
            raise ValueError(f"frame {k} does not list the same {n} atoms in the same order as frame 0")
    comments = [lines[k * block + 1] for k in idx]
    X = np.loadtxt([l for k in idx for l in lines[k * block + 2:k * block + 2 + n]],
                   usecols=(1, 2, 3), ndmin=2).reshape(len(idx), n, 3)

    lattice = [re.search(r'Lattice="([^"]+)"', c) for c in comments]
    if cell is not None:
        cells, source = np.repeat(_cell(cell)[None], len(idx), axis=0), "argument"
    elif all(lattice):
        cells, source = np.array([np.array(m.group(1).split(), float).reshape(3, 3)
                                  for m in lattice]), "Lattice= lines"
    else:
        raise ValueError("the frames have no Lattice=\"...\" line (CP2K's -pos-1.xyz has none), "
                         "and the analysis needs the cell for periodic images: pass cell, as 3 "
                         "lengths in A or a 3x3 matrix of cell vectors as rows (CP2K: &CELL ABC)")
    if np.any(np.abs(np.linalg.det(cells)) < 1e-6):
        raise ValueError("the cell has zero volume")
    stamps = [re.search(r"\btime\s*=\s*([-+0-9.eE]+)", c) for c in comments]
    times = np.array([float(m.group(1)) for m in stamps]) if all(stamps) else None
    return {"elements": el, "X": X, "cells": cells, "cell_source": source, "times": times,
            "step": step, "frames_used": len(idx), "frames_in_file": len(lines) // block}


def _select(el, elements):
    if not elements:
        return np.ones(len(el), bool)
    missing = sorted(set(elements) - set(el))
    if missing:
        raise ValueError(f"no {missing} atoms in the trajectory; it has {sorted(set(el))}")
    return np.isin(el, elements)


def o_groups(el, X0, cell) -> dict:
    """{O_water, O_carboxylate, O_framework, O_mu3: atom indices} from one frame."""
    ox, h, c = (np.where(el == e)[0] for e in ("O", "H", "C"))
    inv = np.linalg.inv(cell)

    def near(a, b, cut):
        if not len(a) or not len(b):
            return np.zeros((len(a), len(b)), bool)
        d = (X0[a] @ inv)[:, None, :] - (X0[b] @ inv)[None, :, :]
        d -= np.round(d)
        return np.linalg.norm(d @ cell, axis=2) < cut

    carb = near(ox, c, CARB_CO).any(axis=1)
    water = (near(ox, h, WATER_OH).sum(axis=1) == 2) & ~carb
    return {"O_water": ox[water], "O_carboxylate": ox[carb], "O_framework": ox[~water],
            "O_mu3": ox[~water & ~carb]}


def _widths(cells):
    vol = np.abs(np.linalg.det(cells))
    return np.stack([vol / np.linalg.norm(np.cross(cells[:, (i + 1) % 3], cells[:, (i + 2) % 3]),
                                          axis=1) for i in range(3)], axis=1)


def _unwrap(X, cells, warnings):
    """Positions made continuous across periodic boundaries: each step
    between frames is taken as the minimum image, so atoms must move less
    than half a cell width between frames (always true for saved MD frames)."""
    F = np.einsum("fni,fij->fnj", X, np.linalg.inv(cells))
    dF = np.diff(F, axis=0)
    dF -= np.round(dF)
    if dF.size and np.abs(dF).max() > 0.3:
        warnings.append(f"an atom moved {np.abs(dF).max():.2f} of a cell vector between frames; "
                        "unwrapping assumes much less (frames too far apart?)")
    dX = np.einsum("fni,fij->fnj", dF, cells[1:])
    return np.concatenate([X[:1], X[:1] + np.cumsum(dX, axis=0)])


def _check_dt(t, dt, warnings):
    if t["times"] is not None and len(t["times"]) > 1:
        seen = float(np.median(np.diff(t["times"])))
        if abs(seen - dt) > 0.01 * abs(dt):
            warnings.append(f"the file's time = stamps are {seen:g} fs apart, but dt_fs x the frames "
                            f"step is {dt:g} fs: check dt_fs (the time between frames in the file)")


def _peaks(x, y, k, floor=0.0):
    """The k highest local maxima of y above floor, by x, interpolated
    with a parabola through each maximum and its neighbours."""
    i = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > floor))[0] + 1
    i = i[np.argsort(y[i])[::-1][:k]]
    out = []
    for j in sorted(i):
        a, b, c = y[j - 1], y[j], y[j + 1]
        den = a - 2 * b + c
        s = 0.5 * (a - c) / den if den else 0.0
        out.append((float(x[j] + s * (x[1] - x[0])), float(b - 0.25 * (a - c) * s), int(j)))
    return out


def _installed(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


def _engine(engine: str, beyond_half: bool, half: float) -> str:
    """The pair search to use: engine as asked, or auto's choice; refused when it
    cannot run here or cannot count the periodic images r_max needs."""
    if engine not in ENGINES:
        raise ValueError(f"engine is one of {', '.join(ENGINES)}; got {engine!r}")
    if engine == "auto":
        if beyond_half:
            engine = "ase"
        else:
            return "mdanalysis" if _installed("MDAnalysis") else "numpy"
    if beyond_half and engine != "ase":
        raise ValueError(f"r_max is beyond half the smallest perpendicular cell width, "
                         f"{half:.3f} A, where the minimum image misses pairs; engine "
                         f"{engine!r} uses the minimum image: pass engine='ase' (every "
                         "periodic image) or a smaller r_max")
    package = ENGINE_PACKAGE.get(engine)
    if package and not _installed(package):
        why = ("r_max beyond half the cell width needs it" if beyond_half and engine == "ase"
               else f"engine {engine!r} needs it")
        raise ValueError(f"{package} is not installed for this Python ({sys.executable}): {why}. "
                         "Call yagura_env to see the extras, or use engine='numpy' with r_max at "
                         f"most {half:.3f} A")
    return engine


def _pair_search(engine: str, r_max: float):
    """A function (positions (N, 3), cell rows (3, 3), ia, ib, edges) -> histogram of
    the distances from each atom of ia to each atom of ib within r_max, an atom never
    paired with itself (the same index; its periodic images do count with ase)."""
    if engine == "mdanalysis":
        from MDAnalysis.lib.distances import capped_distance
        from MDAnalysis.lib.mdamath import triclinic_box, triclinic_vectors

        def search(X, cell, ia, ib, edges):
            # MDAnalysis keeps a box as lengths and angles in its canonical orientation
            # (a along x, b in the xy plane): carry the positions there through
            # fractional coordinates, or a rotated cell gives wrong distances
            dims = triclinic_box(*cell)
            Xc = X @ np.linalg.inv(cell) @ triclinic_vectors(dims)
            pairs, d = capped_distance(Xc[ia], Xc[ib], max_cutoff=r_max, box=dims,
                                       return_distances=True)
            d = d[ia[pairs[:, 0]] != ib[pairs[:, 1]]]
            return np.histogram(d, edges)[0]
        return search
    if engine == "ase":
        from ase.neighborlist import primitive_neighbor_list

        def search(X, cell, ia, ib, edges):
            both = np.union1d(ia, ib)
            i, j, d = primitive_neighbor_list("ijd", [True] * 3, cell, X[both], r_max,
                                              self_interaction=False)
            in_a, in_b = np.isin(both, ia), np.isin(both, ib)
            return np.histogram(d[in_a[i] & in_b[j]], edges)[0]
        return search

    def search(X, cell, ia, ib, edges):
        inv = np.linalg.inv(cell)
        Fa, Fb = X[ia] @ inv, X[ib] @ inv
        h = np.zeros(len(edges) - 1)
        chunk = max(1, 2_000_000 // len(ib))
        for s in range(0, len(ia), chunk):
            d = Fa[s:s + chunk, None, :] - Fb[None, :, :]
            d -= np.round(d)
            dist = np.linalg.norm(d @ cell, axis=2)
            dist[ia[s:s + chunk, None] == ib[None, :]] = np.inf
            h += np.histogram(dist, edges)[0]
        return h
    return search


def rdf(path, pairs, r_max: float | None = None, bins: int = 120, cell=None, frames: str = ":",
        engine: str = "auto") -> dict:
    """g(r) per element pair, averaged over the frames. Pairs within r_max come from
    the engine (see ENGINES); everything else is the same whichever finds them."""
    t = read(path, cell, frames)
    el, X, cells = t["elements"], t["X"], t["cells"]
    if not 1 <= bins <= MAX_BINS:
        raise ValueError(f"bins is between 1 and {MAX_BINS}")
    half = float(_widths(cells).min()) / 2
    if r_max is None:
        r_max = float(np.floor(half * 100) / 100)
    if not r_max > 0:
        raise ValueError("r_max must be above 0")
    beyond_half = r_max > half + 1e-9
    engine = _engine(engine, beyond_half, half)
    search = _pair_search(engine, r_max)
    warnings = []
    edges = np.linspace(0.0, r_max, bins + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    vol = np.abs(np.linalg.det(cells))
    out = []
    groups = None
    for p in pairs:
        a, _, b = p.partition("-")
        if not a or not b:
            raise ValueError(f"pairs are element pairs like 'O-H' (or an O group: "
                             f"{', '.join(O_GROUPS)}); got {p!r}")
        if groups is None and (a in O_GROUPS or b in O_GROUPS):
            groups = o_groups(el, X[0], cells[0])
            for g in O_GROUPS:
                if not len(groups[g]):
                    warnings.append(f"no {g} atoms in the first frame")
        ia, ib = (groups[x] if x in O_GROUPS else np.where(_select(el, [x]))[0] for x in (a, b))
        if not len(ia) or not len(ib):
            raise ValueError(f"{p}: no {a if not len(ia) else b} atoms (O groups come from the "
                             "first selected frame)")
        npairs = len(ia) * len(ib) - len(np.intersect1d(ia, ib))
        if not npairs:
            raise ValueError(f"{p}: only one {a} atom, so no pairs")
        g, counts = np.zeros(bins), np.zeros(bins)
        for f in range(len(X)):
            h = search(X[f], cells[f], ia, ib, edges)
            counts += h
            g += h * vol[f] / npairs
        g /= len(X) * shell
        n_r = np.cumsum(counts) / (len(ia) * len(X))   # mean number of b within r of an a
        smooth = np.convolve(np.pad(g, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        peaks = _peaks(r, smooth, 3, floor=1.0)
        first_min = None
        if peaks:
            after = np.where((smooth[1:-1] < smooth[:-2]) & (smooth[1:-1] <= smooth[2:]))[0] + 1
            after = after[after > peaks[0][2]]
            if len(after):
                j = int(after[0])
                first_min = {"r": round(float(r[j]), 3), "g": round(float(g[j]), 3),
                             "coordination": round(float(n_r[j]), 3)}
        out.append({"pair": p, "n_a": len(ia), "n_b": len(ib),
                    "g": [round(float(v), 4) for v in g],
                    "peaks": [{"r": round(x, 3), "g": round(y, 3)} for x, y, _ in peaks],
                    "first_min": first_min})
    return {"units": {"r": "A", "g": "dimensionless (1 = uncorrelated)",
                      "coordination": "mean number of B atoms within r of an A atom"},
            "r": [round(float(v), 4) for v in r], "pairs": out, "r_max": r_max, "bins": bins,
            "engine": engine,
            "images": "every periodic image" if engine == "ase" else "minimum image",
            "frames_used": t["frames_used"], "frames_in_file": t["frames_in_file"],
            "cell_source": t["cell_source"], "warnings": warnings,
            **({"o_groups": {g: int(len(v)) for g, v in groups.items()}} if groups else {})}


def _voronoi_engine(engine: str) -> str:
    """The tessellation to use: engine as asked, or auto's choice; refused when its
    package is not installed here."""
    if engine not in VORONOI_ENGINES:
        raise ValueError(f"engine is one of {', '.join(VORONOI_ENGINES)}; got {engine!r}")
    if engine == "auto":
        engine = "freud" if _installed("freud") else "scipy"
    if not _installed(engine):
        dist = "freud-analysis" if engine == "freud" else "scipy"
        raise ValueError(f"{dist} is not installed for this Python ({sys.executable}): engine "
                         f"{engine!r} needs it. Call yagura_env to see the extras"
                         + (", or use engine='scipy'" if engine == "freud" and _installed("scipy")
                            else ""))
    return engine


def _polygon_areas(V, normals):
    """Areas of convex polygons: V (m, k, 3) vertices in any order, normals (m, 3)."""
    c = V.mean(axis=1, keepdims=True)
    u = V[:, 0] - c[:, 0]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(normals / np.linalg.norm(normals, axis=1, keepdims=True), u)
    R = V - c
    order = np.argsort(np.arctan2(np.einsum("mkx,mx->mk", R, w),
                                  np.einsum("mkx,mx->mk", R, u)), axis=1)
    R = np.take_along_axis(R, order[..., None], axis=1)
    return 0.5 * np.linalg.norm(np.cross(R, np.roll(R, -1, axis=1)).sum(axis=1), axis=1)


def _tessellation(engine: str):
    """A function (positions (N, 3), cell rows (3, 3)) -> (volumes (N,), i, j, area, d):
    every face of every atom's Voronoi cell, once from each side (i's face towards j,
    d the i-j distance through the image that shares it). In a small cell an atom
    can share a face with its own image (i == j) or two faces with one atom."""
    if engine == "freud":
        import freud

        def tess(X, cell):
            # freud keeps a box in its canonical orientation (a along x, b in the xy
            # plane): carry the positions there through fractional coordinates, or a
            # rotated or skewed cell gives a wrong tessellation whose volumes still sum
            # to the cell's
            box = freud.box.Box.from_matrix(cell.T)
            Xc = box.wrap(X @ np.linalg.inv(cell) @ box.to_matrix().T)
            v = freud.locality.Voronoi()
            v.compute((box, Xc))
            nl = v.nlist
            return (np.asarray(v.volumes, float), np.asarray(nl.query_point_indices, int),
                    np.asarray(nl.point_indices, int), np.asarray(nl.weights, float),
                    np.asarray(nl.distances, float))
        return tess

    from scipy.spatial import Voronoi

    def tess(X, cell):
        n, V = len(X), abs(np.linalg.det(cell))
        F = X @ np.linalg.inv(cell)
        F -= np.floor(F)
        widths = _widths(cell[None])[0]
        spacing = (V / n) ** (1 / 3)
        shifts = np.array(sorted(((i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1)
                                  for k in (-1, 0, 1)), key=lambda s: s != (0, 0, 0)), float)
        # the cell plus the images within a skin of it (all 27 images on the last try);
        # a skin is enough when every atom's cell is closed and they fill the cell
        for skin in (3.0, 6.0, None):
            m = np.ones(3) if skin is None else np.minimum(skin * spacing / widths, 1.0)
            owner, P = [], []
            for s in shifts:
                Fs = F + s
                keep = np.all((Fs >= -m) & (Fs < 1 + m), axis=1)
                owner.append(np.where(keep)[0])
                P.append(Fs[keep])
            owner, P = np.concatenate(owner), np.concatenate(P) @ cell
            vor = Voronoi(P)
            if any(-1 in vor.regions[r] or not vor.regions[r] for r in vor.point_region[:n]):
                continue
            rp = vor.ridge_points
            sel = np.where((rp < n).any(axis=1))[0]
            area = np.empty(len(sel))
            counts = np.array([len(vor.ridge_vertices[k]) for k in sel])
            for k in np.unique(counts):
                at = np.where(counts == k)[0]
                Vk = vor.vertices[np.array([vor.ridge_vertices[sel[a]] for a in at])]
                area[at] = _polygon_areas(Vk, P[rp[sel[at], 1]] - P[rp[sel[at], 0]])
            a, b = rp[sel, 0], rp[sel, 1]
            d = np.linalg.norm(P[b] - P[a], axis=1)
            fa, fb = a < n, b < n
            i = np.concatenate([a[fa], b[fb]])
            j = owner[np.concatenate([b[fa], a[fb]])]
            area, d = np.concatenate([area[fa], area[fb]]), np.concatenate([d[fa], d[fb]])
            vol = np.bincount(i, area * d / 6, minlength=n)   # pyramids on each face
            if abs(vol.sum() / V - 1) < 1e-6:
                return vol, i, j, area, d
        raise ValueError(f"the scipy tessellation of {n} atoms did not fill the cell (sum of "
                         "the atoms' cell volumes is not the cell volume): use engine='freud'")
    return tess


def voronoi(path, centres=None, neighbours=None, cell=None, frames: str = ":",
            min_face: float = 0.01, engine: str = "auto", per_atom: bool = False) -> dict:
    """Voronoi cell volume and Voronoi coordination per atom group, averaged over the
    frames. Two atoms are neighbours when their cells share a face of at least
    min_face of the centre's cell surface; no distance cutoff."""
    t = read(path, cell, frames)
    el, X, cells = t["elements"], t["X"], t["cells"]
    if not 0 <= min_face < 0.5:
        raise ValueError("min_face is a fraction of the centre's cell surface, 0 <= min_face < 0.5")
    engine = _voronoi_engine(engine)
    tess = _tessellation(engine)
    n = len(el)
    centres = list(centres) if centres else sorted(set(el))
    neighbours = list(neighbours) if neighbours else sorted(set(el))
    groups, warnings = None, []
    if any(k in O_GROUPS for k in centres + neighbours):
        groups = o_groups(el, X[0], cells[0])
        for g in O_GROUPS:
            if not len(groups[g]):
                warnings.append(f"no {g} atoms in the first frame")

    def mask(key):
        if key in O_GROUPS:
            m = np.zeros(n, bool)
            m[groups[key]] = True
            return m
        if key not in set(el):
            raise ValueError(f"no {key} atoms in the trajectory; it has {sorted(set(el))} (or an "
                             f"O group: {', '.join(O_GROUPS)})")
        return el == key

    mc = {k: mask(k) for k in centres}
    mn = {k: mask(k) for k in neighbours}
    for k, m in mc.items():
        if not m.any():
            raise ValueError(f"no {k} atoms (O groups come from the first selected frame)")
    F = len(X)
    vols = np.zeros((F, n))
    cn = {b: np.zeros((F, n), int) for b in neighbours}
    dist = {(c, b): [] for c in centres for b in neighbours}
    changed = np.zeros(n)
    vcheck, own_image, prev = 0.0, False, None
    for f in range(F):
        vol, i, j, a, d = tess(X[f], cells[f])
        V = abs(np.linalg.det(cells[f]))
        vcheck = max(vcheck, abs(vol.sum() / V - 1))
        vols[f] = vol
        keep = a >= min_face * np.bincount(i, a, minlength=n)[i]
        i, j, d = i[keep], j[keep], d[keep]
        own_image |= bool((i == j).any())
        for b, m in mn.items():
            hit = m[j]
            cn[b][f] = np.bincount(i[hit], minlength=n)
            for c, mcc in mc.items():
                sel = hit & mcc[i]
                if sel.any():
                    dist[(c, b)].append(d[sel])
        codes = np.unique(i * n + j)
        if prev is not None:
            moved = np.unique(np.setxor1d(prev, codes) // n)
            changed[moved] += 1
        prev = codes
    if vcheck > 1e-4:
        warnings.append(f"the atoms' cell volumes miss the cell volume by up to {vcheck:.2e} "
                        "of it")
    if own_image:
        warnings.append("an atom's cell touches its own periodic image: the cell is very small, "
                        "and coordination counts faces, so an atom can count twice")

    def stats(v):
        return {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4),
                "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}

    out = []
    for c, m in mc.items():
        coord = []
        for b in neighbours:
            v = cn[b][:, m].ravel()
            if not v.any():
                continue
            vals, cnt = np.unique(v, return_counts=True)
            dd = np.concatenate(dist[(c, b)])
            coord.append({"neighbour": b, "mean": round(float(v.mean()), 3),
                          "std": round(float(v.std()), 3),
                          "histogram": {str(int(x)): round(float(y) / len(v), 4)
                                        for x, y in zip(vals, cnt)},
                          "distance": {"mean": round(float(dd.mean()), 3),
                                       "max": round(float(dd.max()), 3)}})
        out.append({"centre": c, "n": int(m.sum()), "volume": stats(vols[:, m]),
                    "coordination": coord,
                    "changed": None if F < 2 else round(float(changed[m].mean() / (F - 1)), 4)})
    r = {"units": {"volume": "A^3 per atom", "distance": "A",
                   "coordination": "faces of the centre's Voronoi cell shared with a neighbour"},
         "centres": out, "min_face": min_face, "engine": engine,
         "volume_check": float(f"{vcheck:.2e}"), "frames_used": t["frames_used"],
         "frames_in_file": t["frames_in_file"], "cell_source": t["cell_source"],
         "warnings": warnings,
         **({"o_groups": {g: int(len(v)) for g, v in groups.items()}} if groups else {})}
    if per_atom:
        idx = np.where(np.any([m for m in mc.values()], axis=0))[0]
        r["atoms"] = {"index": idx.tolist(), "element": el[idx].tolist(),
                      "volume": [round(float(v), 4) for v in vols[:, idx].mean(axis=0)],
                      "coordination": {b: [round(float(v), 3) for v in cn[b][:, idx].mean(axis=0)]
                                       for b in neighbours}}
    return r


def _msd_fft(U):
    """MSD over every time origin, averaged over atoms, for lags 0..F-1
    (U is (F, n, 3), unwrapped); O(F log F) per atom."""
    F, n, _ = U.shape
    D = np.concatenate([(U ** 2).sum(axis=2), np.zeros((1, n))])
    Q = 2 * D.sum(axis=0)
    S1 = np.empty((F, n))
    for m in range(F):
        Q = Q - D[m - 1] - D[F - m]
        S1[m] = Q / (F - m)
    f = np.fft.rfft(U, n=2 * F, axis=0)
    S2 = np.fft.irfft((f * f.conj()).real.sum(axis=2), n=2 * F, axis=0)[:F] / (F - np.arange(F))[:, None]
    return (S1 - 2 * S2).mean(axis=1)


def msd(path, elements, dt_fs: float, cell=None, frames: str = ":", fit_ps=None,
        points: int = 100, remove_drift: bool = True) -> dict:
    """MSD per element over lags up to half the trajectory, D from a
    linear fit, and the log-log slope over the same window."""
    if dt_fs <= 0:
        raise ValueError("dt_fs is the time between frames in the file, in fs, above 0")
    if not elements:
        raise ValueError("elements: name the elements to follow, e.g. ['O']")
    t = read(path, cell, frames)
    warnings = []
    dt_ps = dt_fs * t["step"] / 1000
    _check_dt(t, dt_fs * t["step"], warnings)
    if t["frames_used"] < 20:
        raise ValueError(f"{t['frames_used']} frames is too few for an MSD; need at least 20")
    U = _unwrap(t["X"], t["cells"], warnings)
    if remove_drift:
        U = U - (U.mean(axis=1, keepdims=True) - U[:1].mean(axis=1, keepdims=True))
    max_lag = t["frames_used"] // 2
    lag_t = np.arange(max_lag + 1) * dt_ps
    if fit_ps is None:
        lo, hi = 0.2 * lag_t[-1], 0.8 * lag_t[-1]
    else:
        lo, hi = map(float, fit_ps)
    win = (lag_t >= lo - 1e-12) & (lag_t <= hi + 1e-12) & (lag_t > 0)
    if win.sum() < 3 or hi > lag_t[-1] + 1e-9:
        raise ValueError(f"fit_ps [{lo:g}, {hi:g}] must hold at least 3 lags within 0 to "
                         f"{lag_t[-1]:g} ps (half the trajectory)")
    keep = np.unique(np.round(np.linspace(0, max_lag, min(points, max_lag + 1))).astype(int))
    out = []
    for e in elements:
        m = _msd_fft(U[:, _select(t["elements"], [e])])[:max_lag + 1]
        slope, icpt = np.polyfit(lag_t[win], m[win], 1)
        resid = m[win] - (slope * lag_t[win] + icpt)
        r2 = 1 - (resid ** 2).sum() / max(((m[win] - m[win].mean()) ** 2).sum(), 1e-300)
        pos = win & (m > 0)
        alpha = float(np.polyfit(np.log(lag_t[pos]), np.log(m[pos]), 1)[0]) if pos.sum() >= 2 else None
        D = slope / 6
        out.append({"element": e, "natoms": int((t["elements"] == e).sum()),
                    "msd": [round(float(v), 5) for v in m[keep]],
                    "D_A2_per_ps": round(float(D), 6), "D_cm2_per_s": float(f"{D * 1e-4:.4g}"),
                    "fit": {"slope_A2_per_ps": round(float(slope), 6),
                            "intercept_A2": round(float(icpt), 5), "r2": round(float(r2), 4)},
                    "loglog_slope": None if alpha is None else round(alpha, 3)})
    return {"units": {"t": "ps", "msd": "A^2", "D": "A^2/ps (1 A^2/ps = 1e-4 cm^2/s)"},
            "t_ps": [round(float(v), 6) for v in lag_t[keep]], "elements": out,
            "fit_window_ps": [round(lo, 6), round(hi, 6)], "dt_ps": dt_ps,
            "method": "unwrapped minimum-image steps, every time origin, lags up to half the "
                      "trajectory; D = slope/6 of a straight line over fit_window_ps; "
                      "loglog_slope near 1 is diffusive, near 2 ballistic, below 1 caged",
            "drift": "removed (unweighted mean of all atoms)" if remove_drift else "kept",
            "frames_used": t["frames_used"], "frames_in_file": t["frames_in_file"],
            "cell_source": t["cell_source"], "warnings": warnings}


def vdos(path, dt_fs: float, elements=None, cell=None, frames: str = ":",
         max_wavenumber: float = 4000.0, points: int = 400, n_peaks: int = 5) -> dict:
    """VDOS: the cosine transform of the velocity autocorrelation, with
    velocities differenced from unwrapped positions."""
    if dt_fs <= 0:
        raise ValueError("dt_fs is the time between frames in the file, in fs, above 0")
    t = read(path, cell, frames)
    warnings = []
    dt = dt_fs * t["step"]
    _check_dt(t, dt, warnings)
    if t["frames_used"] < 32:
        raise ValueError(f"{t['frames_used']} frames is too few for a VDOS; need at least 32")
    U = _unwrap(t["X"], t["cells"], warnings)[:, _select(t["elements"], elements)]
    V = (U[2:] - U[:-2]) / (2 * dt)
    N, M = len(V), len(V) // 2
    f = np.fft.rfft(V, n=2 * N, axis=0)
    c = np.fft.irfft((f * f.conj()).real.sum(axis=2), n=2 * N, axis=0)[:M].mean(axis=1)
    c /= N - np.arange(M)
    cw = c * np.cos(0.5 * np.pi * np.arange(M) / M) ** 2   # half-Hann taper to zero at lag M
    S = np.fft.rfft(np.concatenate([cw, cw[:0:-1]])).real
    wn = np.fft.rfftfreq(2 * M - 1, dt) / C_CM_PER_FS
    nyquist = 1 / (2 * dt) / C_CM_PER_FS
    if max_wavenumber > nyquist:
        warnings.append(f"max_wavenumber {max_wavenumber:g} is above the Nyquist limit of "
                        f"{nyquist:.0f} cm^-1 for {dt:g} fs frames; cut there")
        max_wavenumber = nyquist
    inside = wn <= max_wavenumber
    wn, S = wn[inside], S[inside]
    area = np.trapezoid(S, wn) if hasattr(np, "trapezoid") else np.trapz(S, wn)
    S = S / area if area > 0 else S
    edges = np.linspace(0.0, max_wavenumber, points + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    res = wn[1] - wn[0]
    if res < edges[1] - edges[0]:
        k = np.clip(np.digitize(wn, edges) - 1, 0, points - 1)
        S_out = np.bincount(k, S, points) / np.maximum(np.bincount(k, minlength=points), 1)
    else:
        S_out = np.interp(centres, wn, S)
    peaks = _peaks(wn, S, n_peaks)
    top = max([y for _, y, _ in peaks], default=1.0)
    peaks = [p for p in peaks if p[1] >= 0.05 * top]
    x = 2 * np.pi * C_CM_PER_FS * max_wavenumber * dt
    damp = (np.sin(x) / x) ** 2
    return {"units": {"wavenumber": "cm^-1", "vdos": "normalised to unit area over 0 to "
                      "max_wavenumber (units: cm)"},
            "wavenumber": [round(float(v), 2) for v in centres],
            "vdos": [float(f"{v:.5g}") for v in S_out],
            "peaks": [{"wavenumber": round(x_, 1), "relative": round(y / top, 3)} for x_, y, _ in peaks],
            "resolution_cm-1": round(float(res), 2), "max_wavenumber": round(float(max_wavenumber), 2),
            "elements": sorted(set(t["elements"][_select(t["elements"], elements)])),
            "natoms": int(U.shape[1]),
            "velocities": f"central differences of positions, (x[t+dt] - x[t-dt]) / (2 dt), not "
                          f"the MD velocities: peak positions are right, intensities fall at high "
                          f"wavenumber (power x{damp:.3f} at {max_wavenumber:.0f} cm^-1 for "
                          f"{dt:g} fs frames). Unweighted by mass.",
            "method": "velocity autocorrelation over every origin, lags up to half the "
                      "trajectory, half-Hann taper, cosine transform",
            "frames_used": t["frames_used"], "frames_in_file": t["frames_in_file"],
            "cell_source": t["cell_source"], "warnings": warnings}


def main(argv):
    ap = argparse.ArgumentParser(prog="trajectory.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("rdf", "msd", "vdos", "voronoi"):
        s = sub.add_parser(name)
        s.add_argument("path")
        s.add_argument("--cell", type=float, nargs="+")
        s.add_argument("--frames", default=":")
        if name == "rdf":
            s.add_argument("--pairs", nargs="+", required=True)
            s.add_argument("--r-max", type=float)
            s.add_argument("--bins", type=int, default=120)
            s.add_argument("--engine", choices=ENGINES, default="auto")
        elif name == "voronoi":
            s.add_argument("--centres", nargs="+")
            s.add_argument("--neighbours", nargs="+")
            s.add_argument("--min-face", type=float, default=0.01)
            s.add_argument("--engine", choices=VORONOI_ENGINES, default="auto")
        else:
            s.add_argument("--dt-fs", type=float, required=True)
            s.add_argument("--elements", nargs="+", required=name == "msd")
        if name == "msd":
            s.add_argument("--fit-ps", type=float, nargs=2)
        if name == "vdos":
            s.add_argument("--max-wavenumber", type=float, default=4000.0)
    a = ap.parse_args(argv)
    try:
        if a.what == "rdf":
            r = rdf(a.path, a.pairs, a.r_max, a.bins, a.cell, a.frames, a.engine)
        elif a.what == "voronoi":
            r = voronoi(a.path, a.centres, a.neighbours, a.cell, a.frames, a.min_face, a.engine)
        elif a.what == "msd":
            r = msd(a.path, a.elements, a.dt_fs, a.cell, a.frames, a.fit_ps)
        else:
            r = vdos(a.path, a.dt_fs, a.elements, a.cell, a.frames, a.max_wavenumber)
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps(r))


if __name__ == "__main__":
    main(sys.argv[1:])
