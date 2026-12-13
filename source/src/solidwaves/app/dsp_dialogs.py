"""Crossover settings boxes: the 2-way / 3-way preset (which driver plays which band, the frequencies, family and
slope) and the DSP settings (digital at the processor's sample rate, or analog). The block editor is the signal
chain pane (D3)."""
from __future__ import annotations

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout, QGroupBox, QLabel,
                               QVBoxLayout)

from ..engine import dsp
from .dialog_base import _note, _spin, place

FAMILY_ITEMS = (("LR", "Linkwitz-Riley"), ("BW", "Butterworth"), ("BES", "Bessel"))
SLOPES = {"LR": (12, 24, 36, 48), "BW": (6, 12, 18, 24, 36, 48), "BES": (6, 12, 18, 24)}
RATES = (44100, 48000, 96000)


class PresetDialog(QDialog):
    """A linked 2-way or 3-way crossover from the input to one output per band; the drivers on the bands."""

    def __init__(self, window, ways: int = 2):
        super().__init__(window)
        self.w, self.ways = window, ways
        self.setWindowTitle(f"{ways}-way crossover")
        place(self, "preset")
        v = QVBoxLayout(self)
        bands = ["Low", "High"] if ways == 2 else ["Low", "Mid", "High"]
        self.bands = bands
        drv = window.definition.of_kind("driver")
        drv = sorted(drv, key=lambda d: -float((d.params.get("driver") or {}).get("Sd") or 0))   # the largest cone low
        g = QGroupBox("Drivers")
        gl = QGridLayout(g)
        self.assign = {}
        last = getattr(window, "last_preset", {}) or {}
        for i, d in enumerate(drv):
            cb = QComboBox()
            cb.addItems(bands + ["None"])
            want = (last.get("assign") or {}).get(d.name)
            if want in bands:
                cb.setCurrentText(want)
            else:
                cb.setCurrentIndex(min(round(i * (len(bands) - 1) / max(len(drv) - 1, 1)), len(bands) - 1))
            sd = (d.params.get("driver") or {}).get("Sd")
            gl.addWidget(QLabel(d.name), i, 0)
            gl.addWidget(QLabel(f"{(d.params.get('driver') or {}).get('name', '')}"
                                + (f", Sd {sd * 1e4:.0f} cm²" if sd else "")), i, 1)
            gl.addWidget(cb, i, 2)
            self.assign[d.name] = cb
        v.addWidget(g)
        f = QFormLayout()
        fx = last.get("f") if last.get("ways") == ways else None
        fx = fx or ([300.0] if ways == 2 else [300.0, 3000.0])
        self.freqs = []
        for k in range(ways - 1):
            sp = _spin(fx[k], 10.0, 20000.0, 0, " Hz", 10.0)
            self.freqs.append(sp)
            f.addRow("Crossover" if ways == 2 else ("Low / mid" if k == 0 else "Mid / high"), sp)
        self.family = QComboBox()
        for key, text in FAMILY_ITEMS:
            self.family.addItem(text, key)
        self.family.setCurrentIndex(max(0, self.family.findData(last.get("family", "LR"))))
        self.slope = QComboBox()
        self.family.currentIndexChanged.connect(self._slopes)
        f.addRow("Type", self.family)
        f.addRow("Slope", self.slope)
        self._slopes()
        self.slope.setCurrentIndex(max(0, self.slope.findData(last.get("order", 4))))
        v.addLayout(f)
        v.addWidget(_note("Replaces the signal chain: input → crossover → one output per band. The input level is the "
                          "results' Drive (2.83 V = 0 dB)."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _slopes(self, *_):
        cur = self.slope.currentData()
        self.slope.clear()
        for s in SLOPES[self.family.currentData()]:
            self.slope.addItem(f"{s} dB/oct", s // 6)
        i = self.slope.findData(cur)
        self.slope.setCurrentIndex(i if i >= 0 else min(1, self.slope.count() - 1) if self.family.currentData() != "LR"
                                   else 1)

    def band_drivers(self) -> dict:
        out = {b: [] for b in self.bands}
        for name, cb in self.assign.items():
            if cb.currentText() in out:
                out[cb.currentText()].append(name)
        return out

    def signal(self) -> dict:
        prev = self.w.definition.signal or {}
        mode, fs = prev.get("mode", "digital"), prev.get("fs", 48000.0)
        bd = self.band_drivers()
        fam, order = self.family.currentData(), int(self.slope.currentData())
        fx = [sp.value() for sp in self.freqs]
        if self.ways == 2:
            sig = dsp.two_way(bd["Low"], bd["High"], fx[0], fam, order, mode, fs)
        else:
            sig = dsp.three_way(bd["Low"], bd["Mid"], bd["High"], fx[0], fx[1], fam, order, mode, fs)
        for o, b in zip(sig["outputs"], self.bands):
            o["name"] = f"{b} · {o['name']}"
        self.w.last_preset = dict(ways=self.ways, f=fx, family=fam, order=order,
                                  assign={n: cb.currentText() for n, cb in self.assign.items()})
        return sig

    def label(self) -> str:
        fam = {"LR": "LR", "BW": "BW", "BES": "Bessel "}[self.family.currentData()]
        return (f"{self.ways}-way crossover {fam}{self.slope.currentData()} "
                + " / ".join(f"{sp.value():g}" for sp in self.freqs) + " Hz")


class DspSettingsDialog(QDialog):
    """One drop-down (VM round 8 V16): Digital at 44.1 / 48 / 96 kHz or the analog prototype; it writes the chain's
    mode and fs. A project's other sample rate is kept as an item of its own."""
    TIP = "Digital: the biquads the processor runs. Differs from Analog above 1 kHz, most near fs/2."   # <= 90

    def __init__(self, window, sig: dict):
        super().__init__(window)
        self.setWindowTitle("DSP settings")
        place(self, "dsp_settings")
        f = QFormLayout(self)
        mode, fs = sig.get("mode", "digital"), float(sig.get("fs", 48000.0))
        rates = sorted(set(float(r) for r in RATES) | {fs})
        self.choices = [("digital", r) for r in rates] + [("analog", fs)]   # analog keeps the chain's rate
        self.mode = QComboBox()
        for m, r in self.choices:
            self.mode.addItem(f"Digital, {r / 1000:g} kHz" if m == "digital" else "Analog prototype", m)
        self.mode.setCurrentIndex(len(rates) if mode == "analog" else rates.index(fs))
        self.mode.setToolTip(self.TIP)
        f.addRow("Filters", self.mode)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self) -> dict:
        m, fs = self.choices[self.mode.currentIndex()]
        return dict(mode=m, fs=fs)
