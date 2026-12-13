"""Tier 1 checked against a Tier 2 result of the same model (B-238).

Tier 1's accuracy limit (polar.accuracy_limit) is an estimate from the geometry: the box size, the baffle step, a
line's first cross-mode, a folded line's fold limit (tier1.fold_limit). Where a Tier 2 result of the same model and
air exists, the inside spaces' part of that estimate is replaced by what Tier 2 shows: the impedance and SPL features
of both results matched one to one, each feature's frequency deviation, and the lowest frequency where a feature
deviates by more than TOL. The radiation limits stay: Tier 2 solves the inside, the radiation is Tier 1 in both.

A feature is a maximum or a minimum of |Ze| of a driver (on ln |Ze|, prominence PROM_Z) or of the SPL at an ear
(prominence PROM_SPL dB), its frequency refined by a parabola on log f. A Tier 2 feature is matched with the Tier 1
feature of the same kind and curve nearest in log f within MATCH, among Tier 1's features of a third of the
prominence, and the other way round. A feature without a partner counts as a deviation of MATCH when its whole match
window lies inside the compared band (a partner may lie beyond the band's edge). Features within EDGE of the band's
top are left out.

Calibration, the VM runs of 28.11 (the user's saved analyses: TH2 Tier 2 18-500 Hz, TH1 x2, the large model x2, COMPOUND3, PORTED1
x2, and the suite's runs of PORTED2 x3, COMPOUND1): with PROM_SPL 1 dB the broad SPL humps of TH1 and PORTED2 PN470
(1.1-2.6 dB) moved 2-12 % between the tiers without a change in the response's shape. 3 dB keeps the defined peaks
and dips. TH2: Tier 1 within 1.7 % of Tier 2 up to 158 Hz, against the fold limit of 45 Hz.
"""
from __future__ import annotations

import numpy as np

TOL = 0.02                          # a feature's frequency deviation above which Tier 1 is not accurate (2 %, as the
#                                     fold limit's own definition before B-238)
PROM_Z = 0.05                       # ln |Ze|: 5 % of the impedance
PROM_SPL = 3.0                      # dB
MATCH = 0.10                        # the furthest a Tier 1 feature may lie from its Tier 2 partner (10 %)
EDGE = 0.97                         # features above EDGE x the band's top are left out
RADIATION = ("box size", "baffle step")   # polar.accuracy_limit's reasons Tier 2 does not check (the radiation)
TIER2 = "Tier 2"                    # the reason of a limit from the comparison starts with it


def _refine(f, y, k) -> float:
    if k <= 0 or k >= len(f) - 1:
        return float(f[k])
    x = np.log(f[k - 1:k + 2])
    a, b, _ = np.polyfit(x, y[k - 1:k + 2], 2)
    fx = float(np.exp(-b / (2 * a))) if a != 0 else float(f[k])
    return fx if f[k - 1] <= fx <= f[k + 1] else float(f[k])


def extrema(f, y, prom: float) -> list[tuple[str, float, float]]:
    """[(max / min, f, prominence)] of a curve on its grid, by frequency."""
    from scipy.signal import find_peaks
    f, y = np.asarray(f, float), np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return []
    f, y = f[ok], y[ok]
    out = []
    for kind, yy in (("max", y), ("min", -y)):
        k, pr = find_peaks(yy, prominence=prom)
        out += [(kind, _refine(f, yy, int(i)), float(p)) for i, p in zip(k, pr["prominences"])]
    return sorted(out, key=lambda t: t[1])


def curve_features(f, Z: dict, spl: dict | None = None) -> list[dict]:
    """Every feature of a result down to a third of the prominences: {curve, kind, f, strong}. Z {driver: complex
    Ze}, spl {ear: dB}."""
    out = []
    for name, z in (Z or {}).items():
        y = np.log(np.maximum(np.abs(np.asarray(z)), 1e-12))
        out += [dict(curve=f"Ze {name}", kind=k, f=fx, strong=p >= PROM_Z) for k, fx, p in extrema(f, y, PROM_Z / 3)]
    for ear, L in (spl or {}).items():
        out += [dict(curve=f"SPL {ear}", kind=k, f=fx, strong=p >= PROM_SPL)
                for k, fx, p in extrema(f, np.asarray(L, float), PROM_SPL / 3)]
    return out


def _near(x, others):
    """The feature of `others` of x's curve and kind nearest x in log f within MATCH, or None."""
    c = [(abs(np.log(y["f"] / x["f"])), i) for i, y in enumerate(others)
         if y["curve"] == x["curve"] and y["kind"] == x["kind"] and abs(np.log(y["f"] / x["f"])) <= np.log1p(MATCH)]
    return min(c)[1] if c else None


def compare(f1, Z1, spl1, f2, Z2, spl2, band) -> list[dict]:
    """The features of Tier 2 (f2, Z2, spl2) and Tier 1 (f1, Z1, spl1) inside band (lo, hi), matched: [{curve, kind,
    f2, f1, dev}], dev = f1 / f2 - 1, by frequency. A feature without a partner: f1 or f2 None, dev MATCH."""
    lo, hi = float(band[0]), float(band[1])
    top = hi * EDGE
    a, b = curve_features(f1, Z1, spl1), curve_features(f2, Z2, spl2)

    def inside(x):
        return lo <= x["f"] <= top

    def whole(x):                                        # its match window inside the band: a partner would show
        return lo * (1 + MATCH) <= x["f"] <= hi / (1 + MATCH)
    rows, used = [], set()
    for x in b:
        if not (x["strong"] and inside(x)):
            continue
        i = _near(x, a)
        if i is not None:
            used.add(i)
            rows.append(dict(curve=x["curve"], kind=x["kind"], f2=x["f"], f1=a[i]["f"], dev=a[i]["f"] / x["f"] - 1))
        elif whole(x):
            rows.append(dict(curve=x["curve"], kind=x["kind"], f2=x["f"], f1=None, dev=MATCH))
    for i, y in enumerate(a):                            # a strong Tier 1 feature Tier 2 does not have
        if i not in used and y["strong"] and inside(y) and whole(y) and _near(y, b) is None:
            rows.append(dict(curve=y["curve"], kind=y["kind"], f2=None, f1=y["f"], dev=MATCH))
    return sorted(rows, key=lambda r: r["f2"] if r["f2"] is not None else r["f1"])


def _at(r) -> float:
    return min(x for x in (r["f1"], r["f2"]) if x is not None)


def limit(rows: list[dict], band, tol: float = TOL) -> dict:
    """What the comparison says: f, the lowest frequency where a feature deviates by more than tol (None when none
    does); dev, the largest deviation below it (fraction); worst, that first feature outside tol; checked (lo, hi);
    n, the features compared below f."""
    bad = [r for r in rows if abs(r["dev"]) > tol]
    f = _at(bad[0]) if bad else None
    below = [abs(r["dev"]) for r in rows if f is None or _at(r) < f]
    return dict(f=f, dev=max(below) if below else 0.0, worst=bad[0] if bad else None,
                checked=(float(band[0]), float(band[1])), n=len(below))


def checked(acc: dict, f1, Z1, spl1, f2, Z2, spl2, fem, tol: float = TOL) -> dict:
    """A Tier 1 run's accuracy (polar.accuracy_limit's dict) with the inside spaces' limits replaced by the comparison
    with a Tier 2 result over its FEM range fem (lo, hi): the comparison's limit where a feature deviates by more than
    tol, else every inside limit below the band's top moved to that top (none when the band reaches Tier 1's top).
    The radiation limits stay. Adds tier2 = limit(...); kind "tier2" when the comparison's limit is the lowest,
    radiation True when a radiation limit is."""
    f1 = np.asarray(f1, float)
    band = (max(float(fem[0]), float(f1[0])), min(float(fem[1]), float(f1[-1])))
    if band[1] <= band[0] * (1 + 2 * MATCH):
        return acc
    lim = limit(compare(f1, Z1, spl1, f2, Z2, spl2, band), band, tol)
    items = [(f, r) for f, r in acc.get("items", []) if r.startswith(RADIATION)]
    inside = [(f, r) for f, r in acc.get("items", []) if not r.startswith(RADIATION)]
    full = band[1] >= float(f1[-1]) * (1 - 1e-9)
    if lim["f"] is not None:
        w = lim["worst"]
        what = "a peak or dip" if w["f1"] is not None and w["f2"] is not None else "a peak or dip without a match"
        items.append((lim["f"], f"{TIER2} shows {what} of Tier 1 {abs(w['dev']) * 100:.1f} % off at {lim['f']:.0f} Hz"
                      if w["f1"] is not None and w["f2"] is not None else
                      f"{TIER2} shows {what} at {lim['f']:.0f} Hz"))
    else:
        items += [(f, r) for f, r in inside if f > band[1]]
        if not full and any(f <= band[1] for f, _r in inside):
            items.append((band[1], f"{TIER2} checked up to {band[1]:.0f} Hz"))
    out = dict(acc, tier2=lim, geometric=acc)
    if not items:
        return dict(out, f=None, reason="", items=[], kind="tier2", radiation=False)
    items.sort()
    f0, r0 = items[0]
    kind = "tier2" if r0.startswith(TIER2) else "folds" if r0.startswith("folds of ") else ""
    return dict(out, f=float(f0), reason=r0, items=items, kind=kind, radiation=r0.startswith(RADIATION))
