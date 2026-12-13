"""Measured driver data in the driver model: a ZMA fitted to the electrical model, an FRD as a correction of the
simulated response (DSP proposal, section 8: one result, not two).

ZMA -> the electrical model. The free-air impedance is fitted with Re, Le, the LR-2 loss branch (L2 || R2) and the
    motional impedance (Fs, Qms, Qes); the library keeps Re, Le, L2, R2 (the fit's T/S values are shown as a check).
    The network then uses the fitted model, so impedance, current, excursion and SPL stay one solve.
FRD -> a correction C(f) = measured / simulated, the driver simulated as it was measured (a piston on an infinite
    baffle at the measurement distance and voltage, with its own electrical model). C carries what a piston model has
    not: cone break-up, dome and dust cap, the cone's own directivity. It is faded to 1 below the transition
    frequency (there a measurement is mostly room, gate and test baffle) and its phase is the minimum phase of |C|
    (a measurement's phase holds its time of flight and gate; the drivers' positions come from the 3D model).
    Tier 1 multiplies each driver's own response by C (tier1.corrections).
"""
from __future__ import annotations

import numpy as np

from .medium import AIR, STANDARD, Air

COMMENT = ("*", "#", '"', ";", "/")


def read_curve(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """f, magnitude, phase [deg] (None when the file has two columns) of an FRD / ZMA text file (frequency,
    magnitude [dB or ohm], optional phase [deg]; comment lines and headers skipped; commas, tabs or spaces)."""
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(COMMENT):
            continue
        parts = s.replace(",", " ").replace(";", " ").split()
        try:
            vals = [float(x) for x in parts[:3]]
        except ValueError:
            continue                                     # a header line
        if len(vals) >= 2 and vals[0] > 0:
            rows.append(vals)
    if len(rows) < 5:
        raise ValueError("fewer than 5 data lines of frequency, magnitude and phase")
    n3 = sum(1 for r in rows if len(r) >= 3)
    rows.sort(key=lambda r: r[0])
    f = np.array([r[0] for r in rows])
    m = np.array([r[1] for r in rows])
    ph = np.array([r[2] for r in rows]) if n3 == len(rows) else None
    keep = np.concatenate([[True], np.diff(f) > 0])      # repeated frequencies: the first
    return f[keep], m[keep], (ph[keep] if ph is not None else None)


# ---- ZMA: the electrical model ------------------------------------------------------------------------
def free_air_impedance(f, Re, Le, L2, R2, Fs, Qms, Qes) -> np.ndarray:
    """Voice-coil impedance in free air: Ze (Re, Le, L2 || R2) plus the motional parallel resonance."""
    f = np.asarray(f, float)
    jw = 2j * np.pi * f
    ze = Re + jw * Le + (jw * L2 * R2 / (R2 + jw * L2) if L2 > 0 and R2 > 0 else 0)
    Res = Re * Qms / Qes
    return ze + Res / (1 + 1j * Qms * (f / Fs - Fs / f))


def fit_zma(f, mag, phase=None, start: dict | None = None, Re: float | None = None) -> dict:
    """The electrical model fitted to a measured free-air impedance (|Z| [ohm], phase [deg] when measured): Re, Le,
    L2, R2 [ohm, H] and the T/S check Fs, Qms, Qes; err_db the rms error of |Z| [dB]. `start`: the library entry
    (its Re, Le, Fs, Qms, Qes as the starting point). `Re` given: held at that value (the measured DC resistance);
    left free, the fit trades Re against R2 (the LR-2 branch cannot follow the whole rise above 1 kHz) and returns
    an Re 3-16 % high on the Dayton measurements (docs/proposals/dayton_driver_data_2026-11-05.md)."""
    from scipy.optimize import least_squares
    f, mag = np.asarray(f, float), np.asarray(mag, float)
    ok = (f >= 5) & (f <= 40000) & np.isfinite(mag) & (mag > 0)
    f, mag = f[ok], mag[ok]
    ph = np.radians(np.asarray(phase, float)[ok]) if phase is not None else None
    st = start or {}
    Re0 = float(st.get("Re") or max(float(np.min(mag)) * 0.95, 0.5))
    k = int(np.argmax(np.where(f < 400, mag, 0)))        # the resonance peak below 400 Hz
    Fs0 = float(st.get("Fs") or f[k])
    Qms0 = float(st.get("Qms") or 5.0)
    Qes0 = float(st.get("Qes") or Re0 * Qms0 / max(float(mag[k]) - Re0, 1e-3))
    Le0 = float(st.get("Le") or 0.5e-3)
    hold = Re is not None and Re > 0
    if hold:
        Re0 = float(Re)
    x0 = np.log([Re0, max(Le0 * 0.5, 1e-6), max(Le0, 1e-5), 2.0 * Re0, Fs0, Qms0, Qes0])
    if hold:
        x0 = x0[1:]

    def model(x):
        v = np.exp(x)
        return free_air_impedance(f, *((Re0,) + tuple(v) if hold else v))

    w = np.ones(len(f))
    w[f > 5 * Fs0] = 2.0                                 # the voice coil's own region weighs a bit more

    def res(x):
        z = model(x)
        r = [w * (np.log(np.abs(z)) - np.log(mag))]
        if ph is not None:
            r.append(0.5 * w * np.angle(z * np.exp(-1j * ph)))
        return np.concatenate(r)
    sol = least_squares(res, x0, method="trf", x_scale=1.0, max_nfev=4000)
    v = np.exp(sol.x)
    Re, Le, L2, R2, Fs, Qms, Qes = (float(x) for x in ((Re0,) + tuple(v) if hold else v))
    z = model(sol.x)
    err = float(np.sqrt(np.mean((20 * np.log10(np.abs(z) / mag)) ** 2)))
    return dict(Re=Re, Le=Le, L2=L2, R2=R2, Fs=Fs, Qms=Qms, Qes=Qes, err_db=err, f=f, fit=np.abs(z))


# ---- the voice coil alone: Le, L2, R2 from the impedance above the resonances (B-007, 23.11) ----------------------
COIL_BAND = (300.0, 3000.0)    # Hz: above the box and horn resonances, the motional part is mass controlled there
COIL_MIN_TOP = 600.0           # Hz: the data reach at least one octave into the band


def coil_impedance(f, Re: float, Le: float, L2: float | None = None, R2: float | None = None) -> np.ndarray:
    """The blocked voice coil, LR-2 model (Wright, JAES 38(10) 1990; Leach, JAES 50(6) 2002): Re + jw Le +
    jw L2 R2 / (R2 + jw L2). Without L2 and R2 the plain Re + jw Le."""
    jw = 2j * np.pi * np.asarray(f, float)
    z = Re + jw * Le
    if L2 and R2:
        z = z + jw * L2 * R2 / (R2 + jw * L2)
    return z


def coil_fit_problem(f, band=COIL_BAND, attached: bool = False) -> str | None:
    """Why an impedance curve cannot give the coil, in the user's words. None when it can. `attached`: the entry's
    own ZMA, said in one sentence (B-378)."""
    f = np.asarray(f, float)
    if not len(f) or float(np.max(f)) < COIL_MIN_TOP:
        top = float(np.max(f)) if len(f) else 0.0
        if attached:
            return f"The ZMA ends at {top:.0f} Hz, below the coil fit's {band[0]:.0f}-{band[1]:.0f} Hz."
        return f"Data end at {top:.0f} Hz. The coil fit needs {band[0]:.0f} to {band[1]:.0f} Hz."
    if np.count_nonzero((f >= band[0]) & (f <= band[1])) < 8:
        if attached:
            return f"The ZMA has fewer than 8 points from {band[0]:.0f} to {band[1]:.0f} Hz."
        return f"Fewer than 8 points from {band[0]:.0f} to {band[1]:.0f} Hz. The coil fit needs more."
    return None


COIL_LE_MAX, COIL_L2_RANGE, COIL_FC_MAX = 0.02, (1e-7, 0.05), 1e5   # H, H, Hz: fit_coil's bounds
COIL_FC_SHARE = 1 / 3          # the loss branch's corner R2 / (2 pi L2) at least this share of the band's low end
COIL_LE_SHARES = (0.0, 0.25, 0.5, 1.0)                  # fit_coil's starts: Le as these shares of the inductance ...
COIL_L2_SHARES = (0.5, 1.0, 2.0)                        # ... L2 as these ...
COIL_R2_SHARES = (1.0, 3.0, 10.0)                       # ... and R2 as these multiples of Re


def coil_starts(g, zg, zmot, Re: float, Le0: float) -> list:
    """The starts of fit_coil's search, [Le, L2, R2] each: a grid around two inductance scales, the entry's Le0 and
    the inductance the data show at the band's top, sqrt(|Z|^2 - (Re + Re Zmot)^2) / w. The LR-2 fit over the band
    has several minima: from the one start [Le0 / 2, Le0, 3 Re] it ended at Le 0 on drivers where Le near the
    datasheet's fits better (B-195: TL7 0.71 against 0.32 dB)."""
    w = 2 * np.pi * float(g[-1])
    x2 = float(np.abs(zg[-1]) ** 2 - np.real(zmot[-1] + Re) ** 2)
    scales = [s for s in (float(Le0), float(np.sqrt(max(x2, 0.0))) / w) if s > 1e-6]
    out = []
    for s in dict.fromkeys(round(s, 9) for s in scales or [0.5e-3]):
        for a in COIL_LE_SHARES:
            for b in COIL_L2_SHARES:
                for c in COIL_R2_SHARES:
                    out.append([min(a * s, COIL_LE_MAX), float(np.clip(b * s, *COIL_L2_RANGE)), c * Re])
    return out


def fit_coil(f, mag, entry: dict, Re: float | None = None, band=COIL_BAND) -> dict:
    """Le, L2, R2 fitted to a measured |Z| over `band` with Re held (the entry's Re, or `Re`: the entry's plus a test
    lead). The motional part is the entry's own driver, Bl^2 / (Rms + jw Mms + 1/(jw Cms)): above 300 Hz a box or a
    horn barely moves it, so a free-air ZMA and a measurement in the cabinet both serve. The band lies above the
    minima the coil shifts, so the fit does not tune them (B-007 study, 22.11: the band moves them about 1.5 points).
    Magnitude only: digitised and exported phases are often missing or unreliable. The search runs from every start of
    coil_starts and keeps the best (B-195), with the loss branch's corner R2 / (2 pi L2) at least COIL_FC_SHARE of the
    band's low end: a corner below the band is a series resistance there and adds R2 at the resonances, which the
    band does not see (PORTED1's B&C over 300-1000 Hz: 7 Hz). Returns dict(Re, Le, L2, R2,
    err_db, err_db_le: the plain Le's best rms error over the band, band: the band used). Raises ValueError with the
    reason (coil_fit_problem) when the data do not reach the band."""
    from scipy.optimize import least_squares
    from .driver import driver_from_entry
    f, mag = np.asarray(f, float), np.asarray(mag, float)
    ok = np.isfinite(f) & np.isfinite(mag) & (f > 0) & (mag > 0)
    f, mag = f[ok], mag[ok]
    o = np.argsort(f)
    f, mag = f[o], mag[o]
    why = coil_fit_problem(f, band)
    if why:
        raise ValueError(why)
    lo, hi = float(max(band[0], f[0])), float(min(band[1], f[-1]))
    g = np.geomspace(lo, hi, 80)
    zg = np.exp(np.interp(np.log(g), np.log(f), np.log(mag)))
    drv = driver_from_entry(entry)
    Re = float(Re if Re else drv.Re)
    w = 2 * np.pi * g
    zmot = drv.Bl ** 2 / (drv.Rms + 1j * w * drv.Mms + 1 / (1j * w * drv.Cms))
    Le0 = float(drv.Le or 0.5e-3)

    fc0 = COIL_FC_SHARE * lo                             # the loss branch's corner, at least: below it the
    #                                                    branch adds R2 at the resonances, which the band does not see
    def coil(q):                                         # q: Le, L2 and the corner R2 / (2 pi L2)
        return q[0], q[1], 2 * np.pi * q[2] * q[1]

    def res(q):
        return np.log(np.abs(coil_impedance(g, Re, *coil(q)) + zmot)) - np.log(zg)
    sol = None
    bounds = ([0.0, COIL_L2_RANGE[0], fc0], [COIL_LE_MAX, COIL_L2_RANGE[1], COIL_FC_MAX])
    for p0 in coil_starts(g, zg, zmot, Re, Le0):         # B-195: one start ended at Le 0 with a better fit elsewhere
        q0 = [p0[0], p0[1], float(np.clip(p0[2] / (2 * np.pi * p0[1]), fc0 * 1.001, COIL_FC_MAX / 1.001))]
        sl = least_squares(res, q0, bounds=bounds, x_scale="jac")
        if sol is None or sl.cost < sol.cost * (1 - 1e-9):
            sol = sl
    sle = least_squares(lambda p: np.log(np.abs(coil_impedance(g, Re, p[0]) + zmot)) - np.log(zg), [Le0],
                        bounds=([0.0], [0.05]))
    Le, L2, R2 = (float(x) for x in coil(sol.x))
    db = 20 / np.log(10)
    return dict(Re=Re, Le=Le, L2=L2, R2=R2, band=[lo, hi], err_db=float(np.sqrt(np.mean(sol.fun ** 2)) * db),
                err_db_le=float(np.sqrt(np.mean(sle.fun ** 2)) * db))


# ---- is it an impedance at all (B-358): an SPL curve fitted as one gave Fs 148 Hz, Qes 0.012, Bl 96 T·m ----------
Z_RE_SPAN = (0.7, 3.0)         # the curve's lowest value against the entry's Re (a dual coil in series: 2 Re)
Z_MIN_RANGE = (0.5, 40.0)      # ohm: the lowest value of a voice coil's impedance without an Re to compare with
Z_RISE_MIN = 1.2               # highest / lowest value: a resonance peak or the coil's rise at the top
RESPONSE_SUFFIXES = (".frd",)  # files of a measured response, not an impedance


def impedance_problem(f, mag, Re: float | None = None, name: str = "") -> str | None:
    """Why a curve is not a voice coil's impedance, in the user's words; None when it can be one. A response file
    (.frd) is refused by its name. The lowest value of an impedance lies near Re (above the resonance, below the coil's
    rise): within Z_RE_SPAN x Re when the entry has an Re, else within Z_MIN_RANGE ohm. An SPL curve in dB lies far
    above both (the Beyma 8BR40/N's datasheet SPL: 73-100 against Re 5.5 ohm). The highest value is at least
    Z_RISE_MIN x the lowest: a flat line has neither a resonance nor the coil's rise. Without an Re the middle value
    lies under SPL_MEDIAN_MIN too (B-371: the FaitalPRO 5FE100's SPL falls to 39.8 dB at 20 kHz, its middle 87 dB)."""
    from pathlib import Path
    if name and Path(name).suffix.lower() in RESPONSE_SUFFIXES:
        return "A response file, not an impedance. Pick the .zma file."
    mag = np.asarray(mag, float)
    mag = mag[np.isfinite(mag)]
    if not len(mag) or float(np.min(mag)) <= 0:
        return "Not an impedance. It holds values of 0 or below."
    lo, hi = float(np.min(mag)), float(np.max(mag))
    if Re and Re > 0:
        if not Z_RE_SPAN[0] * Re <= lo <= Z_RE_SPAN[1] * Re:
            return f"Not an impedance. Its lowest value is {lo:.3g}, Re is {Re:.3g} Ω."
    elif not Z_MIN_RANGE[0] <= lo <= Z_MIN_RANGE[1]:
        return f"Not an impedance. Its lowest value is {lo:.3g}, a voice coil's is {Z_MIN_RANGE[0]:g}-{Z_MIN_RANGE[1]:g} Ω."
    elif float(np.median(mag)) >= SPL_MEDIAN_MIN:          # B-371: an SPL curve dipping under 40 dB at its top end
        return f"Not an impedance. Its middle value is {float(np.median(mag)):.3g}, a response's in dB."
    if hi < Z_RISE_MIN * lo:
        return "Not an impedance. It has no resonance peak and no rise at the top."
    return None


IMPEDANCE_SUFFIXES = (".zma",)  # files of a measured impedance, not a response
SPL_MEDIAN_MIN = 40.0          # dB: the median of a driver's response at 1 m lies above this. An impedance in ohm
#                                 (2-200, its median near Re to a few times Re) lies below it


def response_problem(f, db, name: str = "") -> str | None:
    """Why a curve is not a driver's response in dB SPL, in the user's words; None when it can be one (B-358, the reverse
    guard). An impedance file (.zma) is refused by its name, a curve whose median is below SPL_MEDIAN_MIN by its values:
    the Beyma 8BR40/N's impedance, 6.3-27 ohm, median 8 against its response's 73-100 dB."""
    from pathlib import Path
    if name and Path(name).suffix.lower() in IMPEDANCE_SUFFIXES:
        return "An impedance file, not a response. Pick the .frd file."
    db = np.asarray(db, float)
    db = db[np.isfinite(db)]
    if not len(db):
        return "Not a response. It holds no values."
    med = float(np.median(db))
    if med < SPL_MEDIAN_MIN:
        return f"Not a response in dB SPL. Its middle value is {med:.3g}, a driver's is above {SPL_MEDIAN_MIN:g} dB."
    return None


# ---- the suspension: Fs, Qms, Qes from the resonance of a free-air curve (B-007, block J 29.11) ------------------
TS_SPAN = 2.5                  # the fit's band: Fs / TS_SPAN to Fs x TS_SPAN around the free-air peak
TS_MIN_POINTS = 12             # at least this many points in that band
TS_PEAK_MAX = 400.0            # Hz: the free-air resonance is looked for below this
TS_LOW_SIDE = 1.3              # the curve starts at Fs / TS_LOW_SIDE or lower. B-378: 1.5 refused the datasheet traces
#                                that start at 20 Hz: the Beyma 8BR40/N's, 20.11 Hz against 30.14 / 1.5 = 20.09 Hz, fits
#                                Fs 29.5 Hz, Qms 1.92, Qes 0.487 at 0.13 dB, the Ciare 12.00SW-4's (Fs / 1.37) Fs 28.5 Hz,
#                                Qms 1.85. The motional peak is symmetric in log f, so its upper side fixes the fit: cut
#                                to start at Fs / 1.2, the three packages' Fs, Qms, Qes move by 1.7 % at most


def ts_fit_problem(f, mag, attached: bool = False) -> str | None:
    """Why a curve cannot give Fs, Qms, Qes, in the user's words. None when it can: one clear peak below TS_PEAK_MAX
    with points either side of it. `attached`: the entry's own ZMA, said in one sentence (B-378)."""
    f, mag = np.asarray(f, float), np.asarray(mag, float)
    low = f < TS_PEAK_MAX
    if np.count_nonzero(low) < TS_MIN_POINTS:
        if attached:
            return f"The ZMA has fewer than {TS_MIN_POINTS} points below {TS_PEAK_MAX:.0f} Hz."
        return f"Fewer than {TS_MIN_POINTS} points below {TS_PEAK_MAX:.0f} Hz."
    k = int(np.argmax(np.where(low, mag, 0)))
    fs = float(f[k])
    above = mag[(f > fs) & (f <= fs * TS_SPAN)]
    if not len(above) or float(np.min(above)) * Z_RISE_MIN > mag[k]:   # B-378: no fall above the "peak": a tweeter's
        if attached:                                     # curve, flat to 400 Hz, its Fs at 1.4-1.6 kHz, gave Fs 7e10 Hz
            return f"The ZMA has no resonance peak below {TS_PEAK_MAX:.0f} Hz."
        return f"No resonance peak below {TS_PEAK_MAX:.0f} Hz. Use a woofer's free-air curve."
    n = np.count_nonzero((f >= fs / TS_SPAN) & (f <= fs * TS_SPAN))
    if k == 0 or f[0] > fs / TS_LOW_SIDE or n < TS_MIN_POINTS:
        if attached:
            return f"The ZMA's peak at {fs:.1f} Hz has too few points either side for this fit."
        return f"The peak at {fs:.1f} Hz has too few points either side. Use a free-air curve."
    return None


def fit_resonance(f, mag, entry: dict, Re: float | None = None, hold: str = "Mms") -> dict:
    """Fs, Qms, Qes fitted to a measured free-air |Z| near its resonance, Fs / TS_SPAN to Fs x TS_SPAN, with Re and
    the coil (Le, L2, R2 of the entry) held: Z = Re + coil + Res / (1 + j Qms (f / Fs - Fs / f)), Res = Re Qms / Qes.
    The impedance alone fixes Fs, Qms and Qes, not the mass: hold "Mms" keeps the entry's Mms (Cms, Bl and Rms follow),
    "Cms" keeps the entry's compliance (from its Fs and Mms, the datasheet's Vas): Mms and Bl follow. Magnitude only.
    Returns dict(Fs, Qms, Qes, Mms, Cms, Bl, Rms, Re, err_db over the band, band, held). Raises ValueError with
    the reason (ts_fit_problem)."""
    from scipy.optimize import least_squares
    from .driver import driver_from_entry
    f, mag = np.asarray(f, float), np.asarray(mag, float)
    ok = np.isfinite(f) & np.isfinite(mag) & (f > 0) & (mag > 0)
    o = np.argsort(f[ok])
    f, mag = f[ok][o], mag[ok][o]
    why = ts_fit_problem(f, mag)
    if why:
        raise ValueError(why)
    drv = driver_from_entry(entry)
    Re = float(Re if Re else drv.Re)
    k = int(np.argmax(np.where(f < TS_PEAK_MAX, mag, 0)))
    fs0, zmax = float(f[k]), float(mag[k])
    band = (fs0 / TS_SPAN, fs0 * TS_SPAN)
    sel = (f >= band[0]) & (f <= band[1])
    g, zg = f[sel], mag[sel]
    coil = coil_impedance(g, Re, drv.Le or 0.0, drv.L2, drv.R2)
    r0 = max(zmax / Re, 1.5)                             # the classic start: the -3 dB points at sqrt(r0) Re
    zc = np.sqrt(r0) * Re
    above = g[(g > fs0) & (zg < zc)]
    below = g[(g < fs0) & (zg < zc)]
    f1, f2 = (float(below[-1]) if len(below) else fs0 / 1.2), (float(above[0]) if len(above) else fs0 * 1.2)
    qms0 = float(np.clip(fs0 * np.sqrt(r0) / max(f2 - f1, 1e-6), 0.5, 100))
    qes0 = float(np.clip(qms0 / max(r0 - 1, 1e-3), 0.05, 20))

    def model(q):
        fs, qms, qes = np.exp(q)
        return coil + Re * qms / qes / (1 + 1j * qms * (g / fs - fs / g))

    def res(q):
        return np.log(np.abs(model(q))) - np.log(zg)
    sol = least_squares(res, np.log([fs0, qms0, qes0]), x_scale="jac")
    fs, qms, qes = (float(x) for x in np.exp(sol.x))
    ws = 2 * np.pi * fs
    if hold == "Cms":
        cms = float(drv.Cms)
        mms = 1 / (ws ** 2 * cms)
    else:
        mms = float(drv.Mms)
        cms = 1 / (ws ** 2 * mms)
    bl = float(np.sqrt(ws * mms * Re / qes))
    db = 20 / np.log(10)
    return dict(Fs=fs, Qms=qms, Qes=qes, Mms=mms, Cms=cms, Bl=bl, Rms=ws * mms / qms, Re=Re,
                err_db=float(np.sqrt(np.mean(sol.fun ** 2)) * db), band=[float(g[0]), float(g[-1])], held=hold)


COIL_LE_ONLY = "coil as Le only. Impedance minima can read high. Library: Fit Le, L2, R2 only."


def coil_le_only(params: dict) -> bool:
    """A driver element whose coil runs as a plain Le: an inductance, no L2 and R2, and no ZMA the run fits them from
    (with_zma). Its broad impedance minima read 2.5-7 % high on horns and lines (B-007)."""
    e = (params or {}).get("driver")
    if not isinstance(e, dict) or not float(e.get("Le") or 0.0) > 0:
        return False
    if e.get("L2") and e.get("R2"):
        return False
    z = e.get("zma") or {}
    return not (z.get("f") and params.get("use_frd", use_frd_default(e)))


def with_zma(entry: dict, params: dict) -> dict:
    """The entry with its voice coil fitted to its ZMA (Le, L2, R2 together, the entry's Re held), when "Use FRD &
    ZMA data" is on and the entry has a ZMA but no loss of its own (the traced datasheet curves); else the entry as
    it is. Le and the loss come as one set: the fit's L2, R2 beside the datasheet's Le counted the inductance twice
    (3-10 dB too high an impedance above 1 kHz on the Dayton drivers). The other T/S values stay. Tier 0 and Tier 1
    (and Tier 2, inside Tier 1's network) take their drivers through it."""
    z = entry.get("zma") or {}
    if not z.get("f") or entry.get("L2") or not params.get("use_frd", use_frd_default(entry)):
        return entry
    key = (entry.get("name"), len(z["f"]), float(z["f"][0]), float(z["ohm"][0]), float(entry.get("Re") or 0))
    if key not in _ZMA_FITS:
        try:
            r = fit_zma(z["f"], z["ohm"], z.get("phase"), start=entry, Re=entry.get("Re") or None)
            _ZMA_FITS[key] = (float(r["Le"]), float(r["L2"]), float(r["R2"])) if r.get("L2") and r.get("R2") else None
        except Exception:                                # noqa: BLE001 - no loss branch then
            _ZMA_FITS[key] = None
    fit = _ZMA_FITS[key]
    return dict(entry, Le=fit[0], L2=fit[1], R2=fit[2]) if fit else entry


_ZMA_FITS: dict = {}


def re_from_zma(f, mag, phase=None, Fs: float | None = None) -> float | None:
    """The DC resistance read off a measured impedance: the smallest real part below a third of the resonance (the
    motional part is small there); None when the curve does not reach that low or has no phase."""
    f, mag = np.asarray(f, float), np.asarray(mag, float)
    if phase is None or not len(f):
        return None
    ph = np.radians(np.asarray(phase, float))
    if not Fs:
        k = int(np.argmax(np.where(f < 400, mag, 0)))
        Fs = float(f[k])
    low = f <= min(Fs / 3.0, 20.0)
    if np.count_nonzero(low) < 3:
        return None
    re = mag[low] * np.cos(ph[low])
    return float(np.min(re[re > 0])) if np.any(re > 0) else None


# ---- FRD: the correction ------------------------------------------------------------------------------
def baffle_response(drv, f, distance: float = 1.0, voltage: float = 2.83, air: Air = AIR) -> np.ndarray:
    """On-axis pressure of the driver as a point source on an infinite baffle (half space) at `distance` with
    `voltage` on the coil: the cone velocity from the driver equation with both sides loaded by a baffled piston's
    radiation impedance; the far field of the volume velocity into half space (the reference a measured FRD is
    divided by; directivity and break-up are what the correction keeps)."""
    from .radiation import baffled_piston_impedance
    f = np.asarray(f, float)
    w = 2 * np.pi * f
    Zr = baffled_piston_impedance(drv.radius, drv.Sd, w / air.c, air) * drv.Sd ** 2   # one side, mechanical
    Zm = drv.Zm(f, drv.moving_mass(2, STANDARD)) + 2 * Zr      # two radiator faces: each face's held share of Mms off
    #                                                       (B-053, B-294: Tier 1's rule, tier2.moving_mass_sides)
    u = drv.Bl * voltage / (drv.Ze(f) * Zm + drv.Bl ** 2)
    k = w / air.c
    return 1j * w * air.rho * drv.Sd * u / (2 * np.pi * distance) * np.exp(-1j * k * distance)


def minimum_phase(f, mag) -> np.ndarray:
    """The minimum-phase response with the magnitude `mag` at the frequencies f (real cepstrum on a fine linear
    grid; held flat outside the given range)."""
    f, mag = np.asarray(f, float), np.asarray(mag, float)
    fmax = max(48000.0, 2.2 * float(f.max()))
    n = 1 << 16
    g = np.linspace(0, fmax / 2, n // 2 + 1)
    lm = np.interp(np.log(np.maximum(g, f[0] * 1e-3)), np.log(f), np.log(np.maximum(mag, 1e-12)))
    full = np.concatenate([lm, lm[-2:0:-1]])
    c = np.fft.ifft(full).real
    fold = np.zeros(n)
    fold[0], fold[n // 2] = c[0], c[n // 2]
    fold[1:n // 2] = 2 * c[1:n // 2]
    h = np.exp(np.fft.fft(fold))[: n // 2 + 1]
    ph = np.unwrap(np.angle(h))
    return np.interp(f, g, np.exp(lm)) * np.exp(1j * np.interp(f, g, ph))


def use_frd_default(entry: dict | None) -> bool:
    """A driver uses its entry's FRD unless it was traced from a datasheet graph (approximate: one tick in the
    Driver tool to try it, so a design's results do not change by themselves)."""
    frd = (entry if isinstance(entry, dict) else {}).get("frd") or {}   # a name or None: no entry
    return bool(frd) and not frd.get("traced", False)


def correction(entry: dict, f) -> np.ndarray | None:
    """C(f) on the frequencies f of a driver's library entry with a measured FRD (entry["frd"]): measured /
    simulated in the measurement's condition, faded to 1 over an octave about the transition frequency, minimum
    phase. None without an FRD."""
    frd = entry.get("frd") if entry else None
    if not frd or not frd.get("f"):
        return None
    from .driver import driver_from_entry
    drv = driver_from_entry(entry)
    fm = np.asarray(frd["f"], float)
    Lm = np.asarray(frd["db"], float)
    dist = float(frd.get("distance") or 1.0)
    volt = float(frd.get("voltage") or 2.83)
    sim = baffle_response(drv, fm, dist, volt)
    if frd.get("condition") == "free field":             # a measurement in 4 pi: half the baffle's pressure
        sim = sim / 2
    ratio_db = Lm - 20 * np.log10(np.abs(sim) / 20e-6)
    ft = float(frd.get("transition") or 300.0)
    x = np.clip((np.log2(fm / ft) + 0.5), 0.0, 1.0)     # 0 at ft / sqrt 2, 1 at ft * sqrt 2
    fade = x * x * (3 - 2 * x)
    C = minimum_phase(fm, 10 ** (fade * ratio_db / 20))
    f = np.asarray(f, float)
    lm = np.interp(np.log(f), np.log(fm), np.log(np.abs(C)))   # held flat outside the measured range
    ph = np.interp(np.log(f), np.log(fm), np.unwrap(np.angle(C)))
    below = f < fm[0]
    lm, ph = np.where(below & (fm[0] < ft / np.sqrt(2)), 0.0, lm), np.where(below, 0.0, ph)
    return np.exp(lm + 1j * ph)


def _frd_complex(frd: dict, f) -> np.ndarray:
    """An FRD as complex pressure [Pa] at its own drive and distance on the frequencies f (its phase when measured,
    else minimum phase; held flat outside its range)."""
    fm = np.asarray(frd["f"], float)
    mag = 10 ** (np.asarray(frd["db"], float) / 20) * 20e-6
    f = np.asarray(f, float)
    m = np.exp(np.interp(np.log(f), np.log(fm), np.log(np.maximum(mag, 1e-12))))
    if frd.get("phase") is not None and len(frd["phase"]) == len(fm):
        ph = np.interp(np.log(f), np.log(fm), np.unwrap(np.radians(np.asarray(frd["phase"], float))))
    else:
        ph = np.interp(np.log(f), np.log(fm), np.unwrap(np.angle(minimum_phase(fm, mag))))
    return m * np.exp(1j * ph)


def _model_continuation(entry: dict, fx) -> np.ndarray:
    """B-018: the response shape of a driver without an FRD above the run: its own T/S model as a piston in an
    infinite baffle at 1 m and 2.83 V (baffle_response; the shape only, the level is matched at the run's top)."""
    from .driver import driver_from_entry
    return baffle_response(driver_from_entry(entry), fx, 1.0, 2.83)


def frd_extension(definition, result, ear: str, f_top: float, n: int = 160) -> dict | None:
    """The response above the simulated range from the drivers' FRD data (VM 04.11: "extend the graph without a new
    simulation, noted as FRD data"): each driver's FRD from the run's last frequency fj up to f_top, magnitude and
    phase, matched in level and phase to its own simulated pressure at fj (so the cabinet, the distance, the drive and
    the polarity carry over), through its output's signal chain beyond fj; the sum is the complex sum of the drivers'
    curves. B-018 (21.11): a driver without an FRD goes on with its own T/S model (a piston in an infinite baffle,
    _model_continuation) matched the same way, so the sum holds every driver (before: left out, and no sum); it is
    listed in "modelled". No driver with an FRD: no extension (missing: all). Without per-driver curves (several
    drivers, a result solved without them) the curves are summed at their drives and the sum is matched to the total
    at fj (no per-driver phase there; the app's results carry per-driver curves, tier1.solve_signal). Not simulated:
    no cabinet, port or line above fj. Returns dict(f, drivers={name: p}, sum=p or None, missing=[names],
    modelled=[names], fj). The chain is the one the result was solved with (result.signal, set by a live preview)
    when it carries one, else the definition's: matched at fj with one chain and continued with another, the level
    jumps (VM 11.11 R1)."""
    from . import dsp
    fj = float(result.f[-1])
    if not f_top or f_top <= 1.01 * fj or ear not in result.p:
        return None
    fe = np.geomspace(fj, float(f_top), n)
    fx = np.r_[fj, fe]
    sig = getattr(result, "signal", None)
    if sig is None:
        sig = definition.signal
    sig = sig or {}
    chain = bool(not sig.get("bypass") and any(o.get("drivers") for o in sig.get("outputs", [])))
    H = dsp.chain_responses(sig, fx) if chain else {}
    drv_p = (getattr(result, "drivers", None) or {}).get(ear) or {}
    drivers = definition.of_kind("driver")
    has = {d.name: bool(((d.params.get("driver") or {}).get("frd") or {}).get("f")) for d in drivers}
    if not any(has.values()):
        return dict(f=fe, drivers={}, sum=None, missing=[d.name for d in drivers], modelled=[], fj=fj)
    out, raw, modelled = {}, {}, []
    for d in drivers:
        entry = d.params.get("driver") or {}
        if has[d.name]:
            frd = entry["frd"]
            P, ref_v = _frd_complex(frd, fx), float(frd.get("voltage") or 2.83)
        else:
            try:
                P, ref_v = _model_continuation(entry, fx), 2.83
            except Exception:                            # noqa: BLE001 - no model either: left out
                continue
            modelled.append(d.name)
        h = H.get(dsp.output_of(sig, d.name)) if chain else None
        rel = h / h[0] if h is not None and abs(h[0]) > 1e-12 else np.ones(len(fx))
        if d.name in drv_p:
            p0 = complex(drv_p[d.name][0][-1])
        elif len(drivers) == 1:
            p0 = complex(result.p[ear][-1])
        else:
            E = float(np.abs((result.E or {}).get(d.name, d.params.get("E", 2.83))))
            raw[d.name] = P * rel * E / ref_v
            continue
        out[d.name] = (P * rel * p0 / P[0])[1:]
    if raw and not out:                                  # several drivers, no per-driver curves: the sum matched
        s_ = sum(raw.values())
        tot = complex(result.p[ear][-1])
        return dict(f=fe, drivers={}, sum=(s_ * tot / s_[0])[1:], missing=[], modelled=modelled, fj=fj)
    s = sum(out.values()) if out and len(out) == len(drivers) else None
    missing = [d.name for d in drivers if d.name not in out]
    return dict(f=fe, drivers=out, sum=s, missing=missing, modelled=modelled, fj=fj)
