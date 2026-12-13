"""Faceted surfaces in the window: the dialog an import opens when the model's curved or traced panels arrive as thin
flat strips (DXF polylines, a vectorised plan), with the largest move to allow and the faces before and after. OK
merges the strips (engine.facets.simplify in a worker process, app.jobs); the STEP itself is not changed."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
)

from . import errors
from ..engine.facets import TOL_DEFAULT, TOLS
from . import theme
from .dialog_base import _note


def tol_text(t: float) -> str:
    return f"{float(t):g} mm"


def faces_text(rep: dict) -> str:
    """'Faces: 955 to 168'."""
    return f"Faces: {int(rep['faces'])} to {int(rep['faces_after'])}"


def intro_text(rep: dict) -> str:
    """The dialog's first line, from the report at the default tolerance."""
    return (f"{int(rep['faces_merged'])} of {int(rep['faces'])} faces are thin strips of curved or traced panels. "
            "They slow Check paths and Tier 2.")


class FacetsDialog(QDialog):
    """Faceted surfaces (a docked tool): the largest move, the faces before and after for it. OK asks the window to
    simplify (simplifyRequested); the tool stays open with the progress until the new solid is in."""
    simplifyRequested = Signal(float)

    def __init__(self, window, reports: dict, step_path, tol: float = TOL_DEFAULT):
        super().__init__(window)
        self.w, self.reports, self.step_path = window, {float(k): v for k, v in reports.items()}, step_path
        self.setWindowTitle("Faceted surfaces")
        v = QVBoxLayout(self)
        self.error = _note("")
        self.error.setStyleSheet(f"color:{theme.ERR};")
        self.error.setVisible(False)
        v.addWidget(self.error)
        base = self.reports.get(float(TOL_DEFAULT)) or next(iter(self.reports.values()))
        v.addWidget(_note(intro_text(base)))
        v.addWidget(_note("Simplify merges the strips of each panel into flat faces. The STEP file is not changed."))
        g = QGridLayout()
        g.addWidget(QLabel("Largest move"), 0, 0)
        self.tol = QComboBox()
        tols = sorted(self.reports) or list(TOLS)
        for t in tols:
            self.tol.addItem(tol_text(t), float(t))
        k = min(range(len(tols)), key=lambda i: abs(tols[i] - float(tol)))
        self.tol.setCurrentIndex(k)
        self.tol.setToolTip("No surface moves further than this from where the STEP has it")
        g.addWidget(self.tol, 0, 1)
        g.setColumnStretch(2, 1)
        self.result = QLabel("")
        g.addWidget(self.result, 1, 0, 1, 3)
        v.addLayout(g)
        self.progress_text = QLabel("")
        self.progress_text.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(12)
        for wdg in (self.progress_text, self.bar):
            wdg.setVisible(False)
            v.addWidget(wdg)
        v.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Simplify")
        bb.button(QDialogButtonBox.Ok).setToolTip("Merge the strips in the background and load the new solid")
        bb.button(QDialogButtonBox.Cancel).setText("Keep as imported")
        bb.button(QDialogButtonBox.Ok).setDefault(True)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.buttons = bb
        v.addWidget(bb)
        self.tol.currentIndexChanged.connect(lambda _=0: self._changed())
        self.running = False
        self._changed()

    def tolerance(self) -> float:
        return float(self.tol.currentData())

    def _changed(self):
        rep = self.reports.get(self.tolerance())
        self.result.setText(faces_text(rep) if rep else "")

    # ---- OK: simplify in the background -----------------------------------------------------------------------
    def accept(self):
        if self.running:
            return
        self.error.setVisible(False)
        self.set_running(True, "Simplifying faceted surfaces")
        self.simplifyRequested.emit(self.tolerance())

    def set_running(self, on: bool, text: str = ""):
        self.running = on
        self.tol.setEnabled(not on)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(not on)
        self.progress_text.setText(text)
        self.progress_text.setVisible(on)
        self.bar.setVisible(on)

    def set_progress(self, text: str):
        self.progress_text.setText(text)

    def set_error(self, text: str):
        self.set_running(False)
        self.error.setText(errors.failed("Simplify", text))
        self.error.setVisible(True)

    def close_accepted(self):
        self.running = False
        super().accept()
