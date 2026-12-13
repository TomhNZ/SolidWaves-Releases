"""The air built once per run, read by every job (block L, the user 29.11: "a big waste of compute building multiple
times").

A run builds its model once: the STEP imported, healed, the braces cut, the air made, the surfaces placed and the air
split into its spaces (definition.construct). `write` stores that build in the run's temporary folder: the gmsh model
as a BRep file, and the model's state (StepModel: spaces, surfaces and their faces) and the build (BuildResult) with
every tag as the BRep reads back. A job then opens that file (`open_air`) instead of the STEP: an import of a few
milliseconds in place of the build (a second large model: 8 s per job, 12 builds per run). A job's 3D mesh removes the other
spaces from its model, so each job still opens a model of its own, but from the BRep.

The BRep holds the same geometry as the build. Reading it back numbers the volumes in the order they had and the
faces in the order OpenCASCADE explores them, so the faces are matched by their centre of mass and area once, here.
A model whose faces cannot be matched one to one is not written: its jobs build from the STEP, as before.

The file passed to the jobs ends in SUFFIX; `open_air` takes either kind of path.
"""
from __future__ import annotations

import copy
import os
import pickle
import time
from contextlib import contextmanager
from pathlib import Path

import gmsh
import numpy as np

SUFFIX = ".swvair"
VERSION = 1
MODEL = "solidwaves"                 # the gmsh model's name (geometry.StepModel)
COPY = "solidwaves-built-air"        # the second model the BRep is read into for the face match
MATCH_MM = 1e-6                      # a face matches when its centre of mass lies within this (mm) ...
MATCH_REL = 1e-9                     # ... and its area within this share


def is_built(path) -> bool:
    return str(path).endswith(SUFFIX)


def step_of(path) -> str:
    """The STEP file a built air was made from (the path itself for a STEP)."""
    if not is_built(path):
        return str(path)
    with open(path, "rb") as fh:
        return pickle.load(fh)["step"]


def _entities(dim: int) -> dict:
    occ = gmsh.model.occ
    return {t: (np.asarray(occ.getCenterOfMass(dim, t), float), float(occ.getMass(dim, t)))
            for _, t in gmsh.model.getEntities(dim)}


def _match(old: dict, new: dict) -> dict | None:
    """{old tag: new tag} of two entity sets by centre of mass and mass, one to one; None when any is ambiguous."""
    if len(old) != len(new):
        return None
    to, tn = list(old), list(new)
    C0 = np.array([old[t][0] for t in to]).reshape(-1, 3)
    C1 = np.array([new[t][0] for t in tn]).reshape(-1, 3)
    M0 = np.array([old[t][1] for t in to])
    M1 = np.array([new[t][1] for t in tn])
    out, used = {}, set()
    order = np.lexsort((C1[:, 2], C1[:, 1], C1[:, 0]))
    xs = C1[order, 0]
    for i, t in enumerate(to):
        lo, hi = np.searchsorted(xs, C0[i, 0] - MATCH_MM), np.searchsorted(xs, C0[i, 0] + MATCH_MM, side="right")
        cand = [int(order[k]) for k in range(lo, hi)
                if np.linalg.norm(C1[order[k]] - C0[i]) <= MATCH_MM
                and abs(M1[order[k]] - M0[i]) <= MATCH_REL * max(abs(M0[i]), 1e-12)]
        if len(cand) != 1 or cand[0] in used:
            return None
        used.add(cand[0])
        out[t] = tn[cand[0]]
    return out


def _mapped(tags, mp: dict, gone: list) -> list:
    """Tags through the map, signs kept; a tag the build no longer had maps to one that does not exist either."""
    out = []
    for t in tags:
        n = mp.get(abs(int(t)))
        if n is None:
            gone[0] += 1
            n = gone[0]
        out.append(int(np.sign(t) or 1) * n)
    return out


def write(m, b, folder, definition) -> str | None:
    """The open build (m: StepModel, b: BuildResult) written to folder for the jobs; the file to pass them as their
    STEP path, or None when it could not be written (the jobs then build from the STEP). The model is read back into a
    second gmsh model for the face match and left as it was."""
    t0 = time.time()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    brep = folder / "air.brep"
    cur = gmsh.model.getCurrent()
    try:
        gmsh.model.occ.synchronize()
        old = {d: _entities(d) for d in (2, 3)}
        gmsh.write(str(brep))
        gmsh.model.add(COPY)
        try:
            gmsh.model.occ.importShapes(str(brep))
            gmsh.model.occ.synchronize()
            new = {d: _entities(d) for d in (2, 3)}
        finally:
            gmsh.model.remove()
            gmsh.model.setCurrent(cur)
    except Exception:                                    # noqa: BLE001 - the jobs build from the STEP
        return None
    maps = {d: _match(old[d], new[d]) for d in (2, 3)}
    if any(v is None for v in maps.values()):
        return None
    gone = [max([0] + list(new[2]) + list(new[3])) + 100000]
    kb = copy.copy(b)
    kb.inside = {}                                       # (the run's own: the driver faces' chamber profiles)
    state, kb = copy.deepcopy(({k: v for k, v in vars(m).items() if not k.startswith("_ray")}, kb))
    state["air"] = _mapped(m.air, maps[3], gone)
    state["solids"], state["_solid_faces"] = [], []      # (the solid is cut away when the air is made)
    for c in state.get("caps", {}).values():
        c.tag = _mapped([c.tag], maps[2], gone)[0]
        for k in ("fragments", "pieces"):
            if k in c.info:
                c.info[k] = _mapped(c.info[k], maps[2], gone)
    for r in state.get("regions", {}).values():
        r.tag = _mapped([r.tag], maps[3], gone)[0]
    for r in kb.regions:
        r["tag"] = _mapped([r["tag"]], maps[3], gone)[0]
        for k in ("mesh", "mesh_closed", "face_points"):
            r.pop(k, None)
    for v in kb.surfaces.values():
        v.pop("mesh", None)
        if "faces" in v:
            v["faces"] = _mapped(v["faces"], maps[2], gone)
    ops = [*(state.get("_outer_openings") or []), *(kb.openings or []), *((kb.check or {}).get("openings") or [])]
    for op in {id(x): x for x in ops}.values():          # (one object in several lists: mapped once)
        op.face = _mapped([op.face], maps[2], gone)[0]
        if getattr(op, "region", -1) not in (-1, None):
            op.region = _mapped([op.region], maps[3], gone)[0]
    rec = dict(version=VERSION, step=str(getattr(m, "path", "")), brep=brep.name, build=definition.build_json(),
               state=state, b=kb, seconds=time.time() - t0)
    out = folder / f"air{SUFFIX}"
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out)
    return str(out)


_READ: dict = {}                     # path -> (mtime, record): a process opens the same built air for each job


def _record(path) -> dict:
    st = os.stat(path)
    hit = _READ.get(str(path))
    if hit is None or hit[0] != st.st_mtime_ns:
        with open(path, "rb") as fh:
            hit = (st.st_mtime_ns, pickle.load(fh))
        _READ.clear()
        _READ[str(path)] = hit
    return hit[1]


def open_built(path, definition):
    """(m, b) of a built air: its BRep in a new gmsh session, the model's state and the build restored, or None when
    it was built for another definition."""
    from .geometry import StepModel
    rec = _record(path)
    if rec.get("version") != VERSION or rec.get("build") != definition.build_json():
        return None
    m = StepModel(rec["step"])
    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(MODEL)
    gmsh.option.setNumber("Mesh.AngleToleranceFacetOverlap", 0.01)   # (as StepModel.__enter__)
    gmsh.model.occ.importShapes(str(Path(path).parent / rec["brep"]))
    gmsh.model.occ.synchronize()
    for k, v in copy.deepcopy(rec["state"]).items():
        setattr(m, k, v)
    from .memo import count
    count("air read")
    return m, copy.deepcopy(rec["b"])


def open_air(path, definition, display: bool = False):
    """(m, b) for a job: the built air when path is one (and built for this definition), else the STEP opened and the
    air built (definition.construct)."""
    if is_built(path):
        out = open_built(path, definition)
        if out is not None:
            if display:
                from .definition import display_meshes
                m, b = out
                display_meshes(m, b.surfaces, b.regions, [n for n, v in b.surfaces.items() if "faces" in v])
            return out
        path = step_of(path)
    from .definition import construct
    from .geometry import StepModel
    m = StepModel(path).__enter__()
    try:
        return m, construct(m, definition, display=display)
    except Exception:
        m.__exit__(None, None, None)
        raise


@contextmanager
def opened(path, definition, display: bool = False):
    """open_air as a context: (m, b), the model closed afterwards."""
    m, b = open_air(path, definition, display)
    try:
        yield m, b
    finally:
        m.__exit__(None, None, None)
