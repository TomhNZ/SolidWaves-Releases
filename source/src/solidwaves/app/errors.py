"""Uncaught errors outside the guarded file commands (a tool click, a ribbon action, a timer, a worker thread): one
Log line "Error in <function>, <file> line <line>. <Type>: <message>.", the full traceback in the Log once, and one
warning popup per distinct error. The previous hooks still run (the console of a development start).

Reported outside the failing dispatch (VM 11.11, L2): the hook only queues the report; the Log line and the popup
follow on the next turn of the event loop, never from inside the event filter or slot that raised (a modal popup
opened there made every Python event filter fail again inside its own loop, each failure wrapped in the previous
one). The same error again within RATE_S is counted, not logged: "Repeated N times." follows once the burst is
over. A Log line is capped at LINE_MAX characters; PySide's "Error calling Python override of ...: " wrappers are
stripped to the original message."""
from __future__ import annotations

import re
import sys
import threading
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal

LINE_MAX = 300                                           # characters of one Log line
RATE_S = 2.0                                             # s: the same error again within this is counted only
_WRAP = re.compile(r"^(?:Error calling Python override of .*?\)(?: const)?:\s*)+", re.S)


def unwrap(text: str) -> str:
    """The original message under PySide's 'Error calling Python override of QObject::eventFilter(): ...' (one or
    more of them)."""
    return _WRAP.sub("", str(text), count=1)


def reason(ex: BaseException) -> str:
    """The exception's own text after the app's sentence: "Permission denied: C:/x.json" for a file error,
    "<Type>: <message>" otherwise. tests/helpers/text_rule.py judges only the app's part of a text."""
    if isinstance(ex, OSError) and ex.strerror:
        return f"{ex.strerror}: {ex.filename}" if ex.filename else ex.strerror
    return f"{type(ex).__name__}: {unwrap(str(ex))}"


def failed(what: str, text: str) -> str:
    """"<what> failed. <reason>." for a job's failure text ("<Type>: <message>" or a sentence of the engine)."""
    text = str(text).strip()
    return f"{what} failed. {text[:1].upper() + text[1:]}" if text else f"{what} failed."


def _end(text: str) -> str:
    return text if text.endswith((".", "!", "?", "…")) else text + "."


def capped(text: str, n: int = LINE_MAX) -> str:
    text = " ".join(str(text).split())                   # one line
    return text if len(text) <= n else text[:n - 1] + "…"


class ErrorReporter(QObject):
    """Receives errors from any thread (a queued signal) and reports them in the window's Log and a popup."""
    report = Signal(str, str, str)                       # key, Log line, traceback

    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.seen: dict[str, dict] = {}                  # key -> count, last Log time, repeats not yet logged
        self.popups = 0                                  # popups shown (one per distinct error)
        self._showing = False
        self.report.connect(self._show, Qt.QueuedConnection)   # never inside the failing dispatch

    def handle(self, etype, value, tb):
        frames = traceback.extract_tb(tb) if tb is not None else []
        where = f"{frames[-1].name}, {Path(frames[-1].filename).name} line {frames[-1].lineno}" if frames else ""
        msg = unwrap(str(value))
        exc = f"{etype.__name__}: {msg}" if msg else etype.__name__
        line = _end(capped((f"Error in {where}. " if where else "Error. ") + exc))
        full = "".join(traceback.format_exception(etype, value, tb))
        full = full.replace(str(value), msg) if msg != str(value) else full
        key = f"{etype.__name__} {where}"
        self.report.emit(key, line, full)

    def _log(self, text):
        try:
            self.w.work.message(text)
            return True
        except Exception:                                # noqa: BLE001 - the window is closing: the console only
            return False

    def _show(self, key, line, full):
        try:
            self._report(key, line, full)
        except Exception:                                # noqa: BLE001 - the reporter never reports itself
            pass

    def _report(self, key, line, full):
        now = time.monotonic()
        st = self.seen.get(key)
        if st is None:                                   # a new error: the line, the traceback once, a popup
            self.seen[key] = dict(n=1, t=now, quiet=0, line=line, flush=False)
            if not self._log(line):
                return
            self._log(full.rstrip())                     # "Traceback (most recent call last):" heads it
            if not getattr(self.w, "_no_prompt", False):
                QTimer.singleShot(0, lambda: self._popup(line))
            return
        st["n"] += 1
        st["quiet"] += 1
        if now - st["t"] >= RATE_S:                      # a long run of the same error: one line per RATE_S
            self._flush(key)
        elif not st["flush"]:
            st["flush"] = True
            QTimer.singleShot(int(RATE_S * 1000), lambda: self._flush(key))

    def _flush(self, key):
        st = self.seen.get(key)
        if st is None:
            return
        st["flush"] = False
        if st["quiet"]:
            k = st["quiet"]
            self._log(f"{st['line']} Repeated {k} time{'s' if k != 1 else ''}.")
            st["quiet"], st["t"] = 0, time.monotonic()

    def _popup(self, line):
        if self._showing:                                # one popup at a time; the others are in the Log
            return
        from PySide6.QtWidgets import QMessageBox
        self._showing = True
        self.popups += 1
        try:
            QMessageBox.warning(self.w, "Error", popup_text(line))
        finally:
            self._showing = False


def popup_text(line: str) -> str:
    """The popup of a Log line "Error in <where>. <Type>: <message>.": the error first, then where it was raised."""
    if line.startswith("Error in ") and ". " in line:
        where, exc = line[len("Error in "):].split(". ", 1)
        return f"{exc}\n\nRaised in {where}. Details in the Log."
    return (line[len("Error. "):] if line.startswith("Error. ") else line) + "\n\nDetails in the Log."


def install(window) -> ErrorReporter:
    """sys.excepthook and threading.excepthook report to `window`; the previous hooks are called first."""
    rep = ErrorReporter(window)
    prev_sys, prev_thr = sys.excepthook, threading.excepthook

    def sys_hook(etype, value, tb):
        try:
            prev_sys(etype, value, tb)
        finally:
            if not issubclass(etype, KeyboardInterrupt):
                rep.handle(etype, value, tb)

    def thr_hook(args):
        try:
            prev_thr(args)
        finally:
            if args.exc_type is not SystemExit:
                rep.handle(args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook = sys_hook
    threading.excepthook = thr_hook
    window.error_reporter = rep
    return rep
