"""Projects and the imported-geometry document (no GUI code here).

A project is saved as one file, a zip container (like .docx or .3mf):

    MyBox.sbox
      project.json      format, name, geometry file, view state, selections, definition (schema-versioned)
      geometry/         the imported STEP file (copied, never modified)
      meshes/  results/  exports/

While a project is open it is unpacked into a private working folder; saving writes project.json there and
packs the folder into a temporary file that then replaces the project file, so a crash during saving never
leaves a broken project.  The file extension is a single constant (PROJECT_SUFFIX), to be set when the
application's name is decided.  Projects saved by earlier versions as plain folders still open; saving them
"as" a project file converts them.

Faces are stored by geometric fingerprint (type, area, centre) as well as by tag, so selections
survive a re-import of an edited model.
"""
from __future__ import annotations

import atexit
import io
import datetime as _dt
import json
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

from .engine.geometry import Face, StepModel

SCHEMA = 2
FORMAT = "solidwaves-project"
PROJECT_SUFFIX = ".sbox"                 # project file extension: change here only
PROJECT_KIND = "SolidWaves project"             # file-dialog description
SUBFOLDERS = ("geometry", "meshes", "results", "exports")
_WORK_DIRS: list[Path] = []


def is_project_file(path) -> bool:
    return Path(path).suffix.lower() == PROJECT_SUFFIX


STORED = (".npz", ".npy")               # stored in the project file as they are: compressed already (.npz), or a
                                        # field per frequency or a reduced model's basis read memory-mapped (.npy;
                                        # their values hardly compress)
CHUNK = 4 << 20                         # bytes per write while packing (the save's bar)
ZIP64_FROM = 1 << 30                    # a file this large is written with ZIP64 sizes


def work_dir() -> Path:
    """A private working folder, deleted at exit."""
    return _work_dir()


def _work_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="solidwaves-project-"))
    _WORK_DIRS.append(d)
    return d


@atexit.register
def _clean_work_dirs():
    for d in _WORK_DIRS:
        shutil.rmtree(d, ignore_errors=True)


@dataclass
class GeometryDocument:
    """Everything the viewer and the element tree need from one STEP file."""
    path: Path
    faces: dict[int, Face]
    solids: list[dict]
    face_types: dict
    size: np.ndarray
    bbox: np.ndarray
    display: dict
    thicknesses: list[float]
    extrusion: dict
    parts: int = 1                     # bodies in the STEP file (an assembly has several; touching ones are joined)
    perimeters: dict = field(default_factory=dict)   # face tag -> length of its edges (m): engine.quality
    part_widths: list = field(default_factory=list)  # mean thickness of each body as read (m): engine.quality

    @classmethod
    def load(cls, path) -> "GeometryDocument":
        with StepModel(path) as m:
            s = m.summary()
            disp = m.display_mesh()
            return cls(Path(path), {f.tag: f for f in s["faces"]}, s["solids"], s["face_types"], s["size"],
                       m.bbox_mm * 1e-3, disp, m.panel_thicknesses(), m.extrusion_any(), m.parts,
                       s["perimeters"], s["part_widths"])

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def resolve(self, fp: dict) -> int | None:
        """Face tag matching a fingerprint: same type and area, nearest centre (within 0.1 mm)."""
        best = None
        for f in self.faces.values():
            if f.type != fp["type"] or abs(f.area - fp["area"]) > 1e-6 * max(fp["area"], 1e-9) + 1e-10:
                continue
            d = float(np.linalg.norm(f.centre - np.asarray(fp["centre"])))
            if best is None or d < best[0]:
                best = (d, f.tag)
        return best[1] if best and best[0] < 1e-4 else None


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


# B-044: the waits between tries, doubling from 50 ms to 2 s, about 20 s in all. On Windows a virus scanner or the
# indexer reads a large project file just written for several seconds, longer while an analysis loads every core.
REPLACE_WAITS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6) + (2.0,) * 7
REPLACE_TRIES = len(REPLACE_WAITS) + 1


def _replace(tmp: Path, target: Path) -> None:
    """os.replace(tmp, target), retried with growing waits while Windows refuses it (WinError 32 / 5: a virus
    scanner, the indexer, a preview or another program has the file open). SolidWaves's own processes hold neither file
    (tests/window/test_project_files.py::test_b044_save_during_a_tier1_run). Still refused: tmp is kept and a plain
    PermissionError says where the project went."""
    for i in range(REPLACE_TRIES):
        try:
            os.replace(tmp, target)
            return
        except PermissionError as ex:
            if i == REPLACE_TRIES - 1:
                raise PermissionError(f"Could not replace {target.name}. The file is in use by another program. "
                                      f"Saved as {tmp.name}.") from ex
            time.sleep(REPLACE_WAITS[i])


@dataclass
class Project:
    folder: Path                       # working folder (unpacked project file) or a project folder
    name: str
    geometry: str                      # path relative to the folder
    created: str = field(default_factory=_now)
    modified: str = field(default_factory=_now)
    view: dict = field(default_factory=dict)
    selection: list = field(default_factory=list)       # face fingerprints
    definition: dict = field(default_factory=dict)      # engine.definition.Definition.to_dict()
    file: Path | None = None
    settings: dict = field(default_factory=dict)        # analysis settings (Tier 1: range, line mesh, ...)
    opened_s: float = 0.0                                # seconds the project file took to unpack at Open

    @property
    def geometry_path(self) -> Path:
        return self.folder / self.geometry

    @property
    def location(self) -> Path:
        return self.file or self.folder

    @classmethod
    def create(cls, target, step_file, name: str | None = None, pack: bool = True) -> "Project":
        """New project at `target`: a project file (PROJECT_SUFFIX) or, as before, a folder (pack: as save)."""
        target = Path(target)
        if is_project_file(target):
            folder = _work_dir()
        else:
            folder = target
            if (folder / "project.json").exists():
                raise FileExistsError(f"{folder} already holds a project")
        for sub in SUBFOLDERS:
            (folder / sub).mkdir(parents=True, exist_ok=True)
        step_file = Path(step_file)
        dest = folder / "geometry" / step_file.name
        if step_file.resolve() != dest.resolve():
            shutil.copy2(step_file, dest)
        p = cls(folder, name or target.stem if is_project_file(target) else name or folder.name,
                f"geometry/{step_file.name}", file=target if is_project_file(target) else None)
        p.save(pack=pack)
        return p

    def save(self, path=None, pack: bool = True) -> None:
        """Save; with `path`, "Save As": a project file, or (old style) a folder. pack False: project.json only, the
        project file is written by the next save (the app's Save As packs once, not twice in a row)."""
        if path is not None:
            path = Path(path)
            if is_project_file(path):
                if self.file is None:                    # a folder project becomes a project file
                    work = _work_dir()
                    shutil.copytree(self.folder, work, dirs_exist_ok=True)
                    self.folder = work
                self.file = path
                self.name = path.stem
            elif path != self.folder:
                for sub in SUBFOLDERS:
                    src = self.folder / sub
                    if src.exists():
                        shutil.copytree(src, path / sub, dirs_exist_ok=True)
                    else:
                        (path / sub).mkdir(parents=True, exist_ok=True)
                self.folder, self.file = path, None
        self.modified = _now()
        data = dict(format=FORMAT, schema=SCHEMA, app="SolidWaves", name=self.name, geometry=self.geometry, units="mm",
                    created=self.created, modified=self.modified, view=self.view, selection=self.selection,
                    definition=self.definition, settings=self.settings)
        tmp = self.folder / "project.json.tmp"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.folder / "project.json")
        if self.file is not None and pack:
            self._pack()

    # ---- Tier 1 extractions kept with the project (a re-opened project needs no new meshing) ----------------
    EXTRACTIONS = "results/tier1_extractions"

    def save_extractions(self, cache: dict, keep: int = 64) -> None:
        """Write the Tier 1 extraction records (engine.extract_jobs) as JSON + NumPy arrays (no pickle)."""
        from .engine.extract_jobs import to_store
        import numpy as np
        items = dict(list(cache.items())[-keep:])
        index, arrays = to_store(items)
        base = self.folder / self.EXTRACTIONS
        base.parent.mkdir(parents=True, exist_ok=True)
        (base.with_suffix(".json")).write_text(json.dumps(index), encoding="utf-8")
        np.savez_compressed(base.with_suffix(".npz"), **arrays)

    def load_extractions(self) -> dict:
        from .engine.extract_jobs import from_store
        import numpy as np
        base = self.folder / self.EXTRACTIONS
        try:
            index = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as z:
                return from_store(index, {k: z[k] for k in z.files})
        except (OSError, ValueError, KeyError):
            return {}

    # ---- Tier 2 FEM results kept with the project (engine.tier2 records: per space, its N-port per frequency) ----
    TIER2 = "results/tier2_nports"

    def save_tier2(self, cache: dict, keep: int = 16) -> None:
        from .engine.tier2 import to_store
        import numpy as np
        index, arrays = to_store(dict(list(cache.items())[-keep:]))
        base = self.folder / self.TIER2
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".json").write_text(json.dumps(index), encoding="utf-8")
        np.savez_compressed(base.with_suffix(".npz"), **arrays)

    def load_tier2(self) -> dict:
        from .engine.tier2 import from_store
        import numpy as np
        base = self.folder / self.TIER2
        try:
            index = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as z:
                return from_store(index, {k: z[k] for k in z.files})
        except (OSError, ValueError, KeyError):
            return {}

    # ---- the results pane kept with the project (B-099: the shown result, the kept ones, probes; curves only) ----
    SHOWN = "results/shown"

    def save_results(self, stored) -> None:
        """stored: (index, arrays) of the results pane (app.results.ResultsPane.stored), or None to drop them."""
        import numpy as np
        base = self.folder / self.SHOWN
        if stored is None:
            for suffix in (".json", ".npz"):
                base.with_suffix(suffix).unlink(missing_ok=True)
            return
        index, arrays = stored
        base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(base.with_suffix(".npz"), **arrays)
        base.with_suffix(".json").write_text(json.dumps(index), encoding="utf-8")

    def load_results(self):
        """(index, arrays) as saved, or None."""
        import numpy as np
        base = self.folder / self.SHOWN
        try:
            index = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as z:
                return index, {k: z[k] for k in z.files}
        except (OSError, ValueError, KeyError):
            return None

    # ---- the FEM fields of the saved analyses (B-099: the 3D field and the section plot after Open) ----------------
    FIELDS = "results/fields"
    FIELD_SAVE_CAP = 8e9                 # bytes of one field at most, before compression (larger: not saved, said). As
    #                                      a disk store (tier2_field.DISK_CAP). B-156: at 300 MB the direct solver's field
    #                                      of FINAL's analysis 9 (375 MB) was left out. A large project is the user's
    #                                      choice (19.11): the Analysis tab warns above 500 MB, Keep curves only

    @property
    def fields_dir(self) -> Path:
        return self.folder / self.FIELDS

    def field_index(self) -> dict:
        """{cache key: entry} of the fields saved in the project's folder (field_index)."""
        return field_index(self.fields_dir)

    def save_fields(self, fields: dict) -> dict:
        """fields {cache key: tier2_field data (Keeper.result's dict), or None for a field already on disk}: each
        written once (write_field: a field already there for the key is kept), the files of keys no longer listed
        removed. Returns {key: why not saved} for the fields left out: a store on disk above the cap, a field
        cleared."""
        base = self.fields_dir
        base.mkdir(parents=True, exist_ok=True)
        old = field_index(base)
        index, skipped = {}, {}
        for key, data in fields.items():
            if key in old:
                index[key] = old[key]
            elif data is not None:
                try:
                    index[key] = write_field(base, key, data, self.FIELD_SAVE_CAP)
                except ValueError as ex:
                    skipped[key] = str(ex)
        _write_index(base, index)
        keep = _index_files(index)
        for f in base.iterdir():
            if f.is_file() and f.name != "index.json" and f.name not in keep and not f.name.endswith(".tmp"):
                try:
                    f.unlink()
                except OSError:                          # (Windows: still mapped. Left out of the pack: _files)
                    pass
        return skipped

    def load_field(self, key, progress=None) -> dict:
        """One saved field (read_field): its arrays read, a field per frequency mapped from its .npy."""
        return read_field(self.fields_dir, key, progress=progress)

    def load_fields(self) -> dict:
        """{cache key: tier2_field data} of every saved field; unreadable files are left out."""
        out = {}
        for key in self.field_index():
            try:
                out[key] = self.load_field(key)
            except (OSError, ValueError, KeyError):
                continue
        return out

    def size_bytes(self) -> int:
        """The project's size: the files the next save packs (field files go in as they are)."""
        return int(sum(f.stat().st_size for f, _rel in self._files()))

    def _files(self) -> list:
        """(path, name in the project file) of what a save packs: project.json first, no .tmp file, no field file the
        fields' index no longer lists (one Windows could not delete while it was mapped)."""
        out = [(self.folder / "project.json", "project.json")]
        fdir = self.fields_dir
        listed = _index_files(field_index(fdir))
        for f in sorted(self.folder.rglob("*")):
            rel = f.relative_to(self.folder).as_posix()
            if not f.is_file() or rel == "project.json" or rel.endswith(".tmp"):
                continue
            if f.parent == fdir and f.name != "index.json" and f.name not in listed:
                continue
            out.append((f, rel))
        return out

    def _pack(self, progress=None):
        """The working folder into the project file. Files compressed already (.npz) and the fields per frequency
        (.npy) are stored as they are: a save does not compress them again (the user, 19.11). progress(done, total)
        in bytes written."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_name(self.file.name + ".saving")
        files = self._files()
        total, done = sum(f.stat().st_size for f, _rel in files), 0
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            for f, rel in files:                         # (project.json first: it identifies the format)
                zi = zipfile.ZipInfo.from_file(f, rel)
                zi.compress_type = zipfile.ZIP_STORED if rel.endswith(STORED) else zipfile.ZIP_DEFLATED
                with open(f, "rb") as src, z.open(zi, "w", force_zip64=zi.file_size > ZIP64_FROM) as dst:
                    while True:
                        chunk = src.read(CHUNK)
                        if not chunk:
                            break
                        dst.write(chunk)
                        done += len(chunk)
                        if progress is not None:
                            progress(done, total)
        _replace(tmp, self.file)

    @classmethod
    def open(cls, path) -> "Project":
        """Open a project file, a project folder, or the project.json inside a folder."""
        path = Path(path)
        file, opened_s = None, 0.0
        if path.is_file() and path.name == "project.json":
            folder = path.parent
        elif path.is_file():
            if not zipfile.is_zipfile(path):
                raise ValueError(f"{path.name} is not a project file")
            folder, file = _work_dir(), path
            t0 = time.time()
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():                   # refuse entries that would land outside the folder
                    q = PurePosixPath(n)
                    if q.is_absolute() or ".." in q.parts:
                        raise ValueError(f"{path.name}: unsafe entry {n!r}")
                z.extractall(folder)
            opened_s = time.time() - t0
        else:
            folder = path
        data = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:                 # no other format is read (the user, 24.11)
            raise ValueError(f"{path.name} is not a SolidWaves project.")
        if data.get("schema", 0) > SCHEMA:
            raise ValueError(f"Project schema {data['schema']} is newer than this SolidWaves. It reads schema {SCHEMA}.")
        for sub in SUBFOLDERS:
            (folder / sub).mkdir(exist_ok=True)
        return cls(folder, path.stem if file else data["name"], data["geometry"], data.get("created", _now()),
                   data.get("modified", _now()), data.get("view", {}), data.get("selection", []),
                   data.get("definition", {}), file, data.get("settings", {}), opened_s)


# ---- FEM fields as arrays (no pickle) --------------------------------------------------------------------------------
_FIELD_ARRAYS = ("p", "t", "V", "Y", "U", "mean", "f", "X", "ok", "Pv", "G")


def field_arrays(data: dict, cap: float = float("inf")) -> tuple[dict, dict]:
    """(meta, arrays) of a kept FEM field (engine.tier2_field Keeper.result's dict) for the project file. Half
    precision throughout (the user, 19.11): the reduced model's basis V (on disk or in memory) as float32, the direct
    solver's field per frequency U and the sampled values Pv, G as complex64 (half of complex128; the field to about
    1e-7). A basis V in the session's disk store (a memmap) stays mapped: write_field converts it block by block
    (B-147: never whole in memory). A field stored on disk per frequency ("disk", the direct solver's field above the
    memory cap) is saved from its store as a field per frequency ("mesh") when within `cap`. Above `cap` bytes, or a
    disk store that is gone, raises ValueError with the reason."""
    mode = data.get("mode")
    if mode == "disk":
        path = data.get("path")
        if not path or not os.path.exists(path):
            raise ValueError("the field's file on disk is gone")
        data = dict(data, mode="mesh", U=np.load(path, mmap_mode="r"))
        mode = "mesh"
    if mode not in ("rom", "mesh", "points"):
        raise ValueError("the field is too large to keep in memory")
    meta = {k: v for k, v in data.items() if k not in _FIELD_ARRAYS and k not in ("elements", "path", "bytes",
                                                                                     "disk_bytes", "n")}
    meta = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in meta.items()}
    arrays = {}
    for k in _FIELD_ARRAYS:
        v = data.get(k)
        if v is None and k == "V" and mode == "rom" and data.get("path"):
            v = np.load(data["path"], mmap_mode="r")     # the basis in the session's disk store
        if v is None:
            continue
        v = np.asarray(v) if not isinstance(v, np.memmap) else v
        if k == "V" and not isinstance(v, np.memmap):
            v = v.astype(np.float32, copy=False)
        elif k in ("U", "Pv", "G"):
            v = v.astype(np.complex64, copy=False)
        arrays[k] = v
    size = sum(_saved_bytes(k, a) for k, a in arrays.items())
    if size > cap:
        raise ValueError(f"{size / 1e6:.0f} MB is above the {cap / 1e6:.0f} MB limit")
    for r, el in (data.get("elements") or {}).items():
        arrays[f"el:{r}"] = np.asarray(el, np.int64)
    return meta, arrays


def field_data(meta: dict, arrays: dict) -> dict:
    """The inverse of field_arrays: a field dict for tier2_field.FemField, held in memory."""
    d = dict(meta)
    d["elements"] = {k[3:]: np.asarray(v, np.int64) for k, v in arrays.items() if k.startswith("el:")}
    for k, v in arrays.items():
        if not k.startswith("el:"):
            d[k] = v
    d["bytes"] = resident_bytes(arrays)
    return d


HALF = ("V", "U", "Pv", "G")             # the arrays saved at half precision (field_arrays)


def _saved_bytes(k, a) -> int:
    """Bytes of the array `k` as saved: the basis V as float32 (a session's store holds float64)."""
    return int(a.size) * 4 if k == "V" else int(a.nbytes)


def resident_bytes(arrays: dict) -> int:
    """Bytes the memory budget counts for a field's arrays. A memory-mapped field per frequency (U) counts nothing: it
    is read a frequency at a time. The reduced model's basis V counts wherever it is (B-147): every frequency's field,
    the section plot and the region means read all of it."""
    return int(sum(int(np.asarray(v).nbytes) for k, v in arrays.items() if k == "V" or not isinstance(v, np.memmap)))


def full_precision_bytes(arrays: dict) -> int:
    """Bytes of a field's arrays at full precision: float64 and complex128 where it is saved at half precision."""
    out = 0
    for k, v in arrays.items():
        n = int(v.nbytes)
        out += 2 * n if k in HALF and v.dtype in (np.float32, np.complex64) else n
    return out


# ---- the field files of a project (or of a session's folder before the first save) ------------------------------
# One field per FEM key: <stem>.npz (compressed: the mesh, the reduced model's coefficients, the means) and, for a
# field per frequency, <stem>.U.npy (complex64, uncompressed, frequency by frequency: read memory-mapped, so a
# frequency costs its own bytes), for a reduced model <stem>.V.npy (its basis, float32, uncompressed: read
# memory-mapped, B-147). index.json: {key: {"file", "npy", "vnpy", "bytes" the memory budget counts once read, "read"
# from the .npz, "disk", "full" at full precision}}. A project saved before 19.11 has {key: "<stem>.npz"} with U
# inside, one saved up to 20.11 its V inside the .npz: read whole.
NPY_KEYS = ("npy", "vnpy")               # the index entry's memory-mapped files: U, V


def field_stem(key) -> str:
    import hashlib
    return hashlib.sha1(str(key).encode()).hexdigest()[:20]


def _entry_files(e: dict) -> list:
    """The file names of a field's index entry: its .npz, then its .npy files."""
    return [e["file"]] + [e[k] for k in NPY_KEYS if e.get(k)]


def _index_files(index: dict) -> set:
    return {name for e in index.values() for name in _entry_files(e)}


def field_index(base) -> dict:
    """{cache key: entry} of the fields saved in the folder `base`, those whose files are there."""
    base = Path(base)
    try:
        raw = json.loads((base / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for key, e in raw.items():
        e = {"file": e} if isinstance(e, str) else dict(e)
        files = [base / name for name in _entry_files(e)]
        if not all(f.exists() for f in files):
            continue
        if "disk" not in e:
            e["disk"] = int(sum(f.stat().st_size for f in files))
        e.setdefault("read", int((base / e["file"]).stat().st_size))
        out[key] = e
    return out


def _write_index(base, index: dict) -> None:
    tmp = Path(base) / "index.json.tmp"
    tmp.write_text(json.dumps(index), encoding="utf-8")
    os.replace(tmp, Path(base) / "index.json")


def _write_npy(path: Path, A, dtype, block: float = 16e6) -> None:
    """The array A (an array or a memmap) into the .npy `path` as `dtype`, a block of rows of its first axis at a time
    (a disk store is never whole in memory), through a .tmp file."""
    dtype = np.dtype(dtype)
    shape = tuple(int(n) for n in A.shape)
    row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
    step = max(1, int(block // max(row, 1)))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.lib.format.write_array_header_2_0(fh, {"descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False,
                                                  "shape": shape})
        for i in range(0, shape[0], step):
            fh.write(np.ascontiguousarray(A[i:i + step], dtype).tobytes())
    os.replace(tmp, path)


def write_field(base, key, data: dict, cap: float = float("inf")) -> dict:
    """The field (a FemField's data) into the folder `base`: its .npz, its .U.npy for a field per frequency, its .V.npy
    for a reduced model's basis, each written to a .tmp file first. Returns its index entry (not written into
    index.json: add_field). ValueError as field_arrays."""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    meta, arrays = field_arrays(data, cap)
    full = full_precision_bytes({k: v for k, v in arrays.items() if not k.startswith("el:")})
    stem = field_stem(key)
    e = {"file": stem + ".npz"}
    U = arrays.pop("U", None)
    if U is not None:                                    # frequency by frequency (a disk store: never whole in memory)
        e["npy"] = stem + ".U.npy"
        _write_npy(base / e["npy"], U, np.complex64)
    V = arrays.pop("V", None)
    if V is not None:                                    # the basis: read memory-mapped after Open (B-147)
        e["vnpy"] = stem + ".V.npy"
        _write_npy(base / e["vnpy"], V, np.float32)
    tmp = base / (e["file"] + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, __meta__=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
    os.replace(tmp, base / e["file"])
    e["bytes"] = resident_bytes(arrays) + (_saved_bytes("V", V) if V is not None else 0)
    e["full"] = int(full)
    e["read"] = int((base / e["file"]).stat().st_size)
    e["disk"] = int(sum((base / name).stat().st_size for name in _entry_files(e)))
    return e


def add_field(base, key, data: dict, cap: float = float("inf")) -> dict:
    """write_field and its entry into the folder's index.json (a field kept on disk before a save). Its entry."""
    e = write_field(base, key, data, cap)
    index = field_index(base)
    index[key] = e
    _write_index(base, index)
    return e


def copy_field(src, dst, key) -> bool:
    """A saved field's files from the folder `src` into `dst`, with its index entry. False when `src` has none."""
    e = field_index(src).get(key)
    if e is None:
        return False
    Path(dst).mkdir(parents=True, exist_ok=True)
    for name in _entry_files(e):
        shutil.copy2(Path(src) / name, Path(dst) / name)
    index = field_index(dst)
    index[key] = e
    _write_index(dst, index)
    return True


class Cancelled(Exception):
    """A field's reading stopped (read_field's progress raised it)."""


class _Counting(io.FileIO):
    """A file read through zipfile and numpy, each read reported to progress(bytes); progress may raise Cancelled."""

    def __init__(self, path, progress):
        super().__init__(str(path), "rb")
        self._progress = progress

    def read(self, n=-1):
        b = super().read(n)
        self._progress(len(b or b""))
        return b

    def readinto(self, b):
        n = super().readinto(b)
        self._progress(n or 0)
        return n


def read_field(base, key, entry: dict | None = None, progress=None) -> dict:
    """A saved field (field_data): the .npz read, progress(bytes) per read (it may raise Cancelled), the field per
    frequency and a reduced model's basis memory-mapped from their .npy (read-only: the slider reads one frequency, a
    section plot the rows it cuts). An older field with V inside the .npz reads it whole."""
    base = Path(base)
    e = entry if entry is not None else field_index(base)[key]
    path = base / e["file"]
    fh = _Counting(path, progress) if progress is not None else open(path, "rb")
    with fh:
        with np.load(fh, allow_pickle=False) as z:
            meta = json.loads(bytes(z["__meta__"]).decode())
            arrays = {k: z[k] for k in z.files if k != "__meta__"}
    if e.get("npy"):
        arrays["U"] = np.load(base / e["npy"], mmap_mode="r")
    if e.get("vnpy"):
        arrays["V"] = np.load(base / e["vnpy"], mmap_mode="r")
    return field_data(meta, arrays)
