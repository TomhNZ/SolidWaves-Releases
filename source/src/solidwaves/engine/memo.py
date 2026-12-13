"""A disk memo for repeated pure computations (model builds, Check paths), shared between processes.

Off unless the environment variable SOLIDWAVES_MEMO_DIR names a folder: the test suite sets it for one run, so the
parallel test workers share each model's build and paths instead of each computing them again. The key is the
STEP file's content digest plus the arguments; a value is a pickle written atomically (a worker that computes the
same key at the same time simply writes the same file)."""
from __future__ import annotations

import hashlib
import os
import pickle
import time
from pathlib import Path


COUNTS: dict = {}                    # kind -> [computed, read] in this process (the count tests read them, memo_counts)


def _count(kind: str, k: int) -> None:
    c = COUNTS.setdefault(kind, [0, 0])
    c[k] += 1
    log = os.environ.get("SOLIDWAVES_COUNT_LOG")         # every process, spawned workers too: one line per event
    if log:
        try:
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(f"{time.time():.3f} {os.getpid()} {'computed' if k == 0 else 'read'} {kind}\n")
        except OSError:
            pass


def count(kind: str) -> None:
    """One computation of `kind` that no memo covers (a model opened for meshing): counted as memo() counts."""
    _count(kind, 0)


def memo_key(kind: str, step_path, parts) -> str | None:
    """The file of (kind, STEP content, parts) in the memo folder, or None while no memo folder is set."""
    root = os.environ.get("SOLIDWAVES_MEMO_DIR")
    if not root:
        return None
    from .extract_jobs import step_digest
    key = hashlib.sha1(repr((kind, step_digest(step_path), parts)).encode()).hexdigest()
    return str(Path(root) / f"{kind}-{key}.pkl")


MISSING = object()


def memo_get(path, default=None):
    """The value stored at a memo_key path, or default (none yet, a broken entry, no memo)."""
    if path is None:
        return default
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:                                    # noqa: BLE001 - none yet, or a broken entry
        return default


def memo_put(path, value) -> None:
    """Store value at a memo_key path, atomically; the session memo is trimmed to its size."""
    if path is None:
        return
    try:
        tmp = Path(path).with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except Exception:                                    # noqa: BLE001 - the memo is an optimisation only
        return
    trim(Path(path).parent)


def memo(kind: str, step_path, parts, compute):
    """compute() once per (kind, STEP content, parts) while SOLIDWAVES_MEMO_DIR is set; else just compute()."""
    path = memo_key(kind, step_path, parts)
    if path is None:
        _count(kind, 0)
        return compute()
    if os.path.exists(path):
        value = memo_get(path, MISSING)
        if value is not MISSING:
            _count(kind, 1)
            return value
    value = compute()
    _count(kind, 0)
    memo_put(path, value)
    return value


# ---- the app's session memo -----------------------------------------------------------------------------------------
SESSION_PREFIX = "session-"           # cache_dir("memo")/session-<pid>: one per running window
SESSION_LIMIT = 4e9                   # bytes: above this the oldest entries go (trim)
_SESSION = {}


def start_session(limit: float = SESSION_LIMIT) -> Path | None:
    """The memo on for this app session: SOLIDWAVES_MEMO_DIR set to a new, empty folder under the app's cache folder,
    inherited by every worker process the window starts (Check paths, Tier 1, Tier 2), so they read the window's build
    instead of making it again. The folders of sessions that no longer run are deleted first; this one is deleted at
    exit. Nothing changes when SOLIDWAVES_MEMO_DIR is set already (the test suite's) or SOLIDWAVES_MEMO is 0."""
    import atexit
    import shutil
    if os.environ.get("SOLIDWAVES_MEMO_DIR") or os.environ.get("SOLIDWAVES_MEMO", "1") == "0":
        return None
    base = cache_dir("memo")
    if base is None:
        return None
    from .tier2_field import pid_alive
    for p in base.glob(f"{SESSION_PREFIX}*"):
        pid = p.name[len(SESSION_PREFIX):]
        if pid.isdigit() and int(pid) != os.getpid() and not pid_alive(int(pid)):
            shutil.rmtree(p, ignore_errors=True)
    path = base / f"{SESSION_PREFIX}{os.getpid()}"
    shutil.rmtree(path, ignore_errors=True)
    try:
        path.mkdir(parents=True)
    except OSError:
        return None
    os.environ["SOLIDWAVES_MEMO_DIR"] = str(path)
    _SESSION.update(path=str(path), limit=float(limit))
    atexit.register(shutil.rmtree, str(path), True)
    return path


def trim(folder, limit: float | None = None) -> int:
    """The oldest entries of a session memo folder deleted while it holds more than its limit (start_session's, else
    SESSION_LIMIT). Returns the entries deleted. Only the app's session folder is trimmed, not the test suite's."""
    if limit is None:
        if _SESSION.get("path") != str(folder):
            return 0
        limit = _SESSION.get("limit", SESSION_LIMIT)
    try:
        files = [(f.stat().st_mtime, f.stat().st_size, f) for f in Path(folder).glob("*.pkl")]
    except OSError:
        return 0
    total = sum(s for _, s, _ in files)
    n = 0
    for _, s, f in sorted(files, key=lambda x: x[0]):
        if total <= limit:
            break
        try:
            f.unlink()
            total -= s
            n += 1
        except OSError:
            pass
    return n


def cache_dir(sub: str = "") -> Path | None:
    """A folder for caches kept between runs and processes (SOLIDWAVES_CACHE_DIR, else the user's cache folder), or None
    when none can be made."""
    root = os.environ.get("SOLIDWAVES_CACHE_DIR")
    if not root:
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        root = os.path.join(base, "SolidWaves", "cache")
    path = Path(root) / sub if sub else Path(root)
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        return None


def persistent(kind: str, step_path, compute):
    """compute() once per (kind, STEP content), kept on disk in cache_dir() for later runs and other processes
    (a Check paths job, a Tier 1 worker): for results that depend on the file only, e.g. the sensed brace plates."""
    from .extract_jobs import step_digest
    root = cache_dir("persistent")
    if root is None:
        return compute()
    path = root / f"{kind}-{step_digest(step_path)}.pkl"
    if path.exists():
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except Exception:                                # noqa: BLE001 - a broken entry is computed again
            pass
    value = compute()
    try:
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except Exception:                                    # noqa: BLE001 - the cache is an optimisation only
        pass
    return value


def peek(kind: str, step_path):
    """The value persistent() keeps for (kind, STEP content), or None when there is none yet (nothing computed)."""
    from .extract_jobs import step_digest
    root = cache_dir("persistent")
    if root is None:
        return None
    path = root / f"{kind}-{step_digest(step_path)}.pkl"
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:                                    # noqa: BLE001 - none yet, or a broken entry
        return None
