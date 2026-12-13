"""Tier 1 directivity: polars, sonograms and off-axis responses from the radiating sources of the 1D network.

Every opening that radiates (driver sides facing the outside, port ends, mouths) is a source at its surface
centre with the volume velocity Tier 1 solved for it, as in AkAbak. Each source has a directivity:
    "piston"  (default)  full space, a rigid piston's beaming 2 J1(ka sin t) / (ka sin t) about its outward normal
                         (t the angle from the normal); behind its plane the output fades as ka grows (by
                         1 / (1 + (ka)^2): omnidirectional while ka << 1, front only at high ka). On axis it
                         equals the SPL of the Tier 1 plots (no baffle-step gain: that is Tier 2)
    "baffle"             half space: twice the pressure in front of its baffle plane, nothing behind
    "omni"               full space, no beaming (the point source of the Tier 1 SPL)
A slot (an opening more than twice as long as it is wide) beams as a rectangular piston, sinc(k L/2 sin) sinc(k W/2
sin) along its two axes, instead of a circle of the same area. A rigid floor adds image sources. A source given a reduced radiation space (half space, quarter, eighth) radiates
4 / space times the full-space pressure in front of its plane and nothing behind it. Interference between the
sources is exact for this source model.

What it leaves out is the cabinet: diffraction at its edges (the baffle step), sources shadowed by the box, the
shape of a horn mouth. `accuracy_limit` gives the frequency above which that matters (the lowest of the baffle
step, the box size and the 1D limit of the lines that radiate); above it Tier 2 (3D) is needed.
"""
from __future__ import annotations

import numpy as np
from scipy.special import j1

from .medium import AIR, Air
from .radiation import image_sources

DIRECTIVITY = {"piston": "Piston, full space", "baffle": "Piston in a baffle, half space", "omni": "Point source"}


def sources(build, definition, model) -> list[dict]:
    """The radiating sources of a Tier 1 model: name (as in the result's U), position, outward normal, radius."""
    from .driver import driver_from_entry
    from .tier1 import radiation_spaces
    spaces = radiation_spaces(definition)
    out = []
    for name, rad in model.radiators.items():
        space = spaces.get(name, 4.0)
        if rad["kind"] == "driver":
            dn, side = name.split(":")
            s = build.surfaces[dn]
            d = definition.get(dn)
            sign = 1 if s.get("method") == "faces" else d.params.get("front_sign", 1)
            n = np.asarray(s["normal"], float) * sign
            if side == "rear":
                n = np.asarray(s.get("rear_normal", -n), float)
            if d.kind == "passive_radiator":
                from .passive import pr_from_entry
                a = np.sqrt(pr_from_entry(d.params["pr"]).Sp / np.pi)
            else:
                a = np.sqrt(driver_from_entry(d.params["driver"]).Sd / np.pi)
            space = float(d.params.get("space" if side == "front" else "space_rear") or 4.0)
        else:
            s = build.surfaces[name]
            n = np.asarray(s["normal"], float) * (1 if s["plus"] == "Exterior" else -1)
            a = np.sqrt(rad["area"] / np.pi)
        shape = None if rad["kind"] == "driver" else build.surfaces.get(name, {}).get("shape")
        out.append(dict(name=name, position=np.asarray(rad["position"], float), normal=n / np.linalg.norm(n), radius=a,
                        space=space, rect=shape if shape and shape["short"] > 0 and shape["long"] / shape["short"] > 2
                        else None, path=float(rad.get("path") or 0.0)))
    return out


def _rect_directivity(k, rect, d, n):
    """Far-field pattern of a rigid rectangular piston (long x short) for unit directions d (points, 3) and normal
    n: sinc(k L/2 d.u) sinc(k W/2 d.v), u the long axis, v across."""
    u = np.asarray(rect["long_axis"], float)
    v = np.cross(n, u)
    du, dv = d @ u, d @ v
    sinc = lambda x: np.sinc(x / np.pi)                # noqa: E731 - sin(x)/x
    return sinc(k[:, None] * rect["long"] / 2 * du[None]) * sinc(k[:, None] * rect["short"] / 2 * dv[None])


def _directivity(z):
    z = np.asarray(z, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(z) < 1e-6, 1.0, 2 * j1(z) / z)


def field(f, U: dict, srcs: list[dict], points, mirrors=(), mode: dict | None = None, air: Air = AIR):
    """Complex pressure (len(f), len(points)) of the sources with volume velocities U[name] (arrays over f)."""
    f = np.asarray(f, float)
    pts = np.atleast_2d(np.asarray(points, float))
    w = 2 * np.pi * f
    k = w / air.c
    p = np.zeros((len(f), len(pts)), complex)
    mode = mode or {}
    for s in srcs:
        u = np.asarray(U[s["name"]])
        kind = mode.get(s["name"], "piston")
        rect = s.get("rect")
        images = [(s["position"], s["normal"], rect)]
        for m in image_sources(mirrors):
            planes = m.planes if hasattr(m, "planes") else (m,)
            x, n = s["position"].copy(), s["normal"].copy()
            ua = None if rect is None else np.asarray(rect["long_axis"], float).copy()
            for q in planes:
                x[q.axis] = 2 * q.value - x[q.axis]
                n[q.axis] = -n[q.axis]
                if ua is not None:
                    ua[q.axis] = -ua[q.axis]
            images.append((x, n, None if rect is None else dict(rect, long_axis=ua)))
        path = float(s.get("path") or 0.0)            # B-148: an open baffle's face, round the board's edge behind
        for x, n, rect in images:
            d = pts - x
            r = np.linalg.norm(d, axis=1)
            cos = np.clip(d @ n / r, -1, 1)
            sin = np.sqrt(1 - cos ** 2)
            rg = np.where(cos < 0, np.linalg.norm(pts - (x + n * path), axis=1), r) if path > 0 else r
            G = 1j * w[:, None] * air.rho * np.exp(-1j * k[:, None] * rg[None]) / (4 * np.pi * rg[None])
            ka = k[:, None] * s["radius"]
            beam = (_rect_directivity(k, rect, d / r[:, None], n) if rect is not None
                    else _directivity(ka * sin[None]))    # a slot beams like a rectangle, not a circle
            if s.get("space", 4.0) < 4.0 and path > 0:  # an open baffle's face in a reduced space: round the edge
                D = (4.0 / s["space"]) * (1.0 if kind == "omni" else np.where(cos[None] >= 0, beam, beam / (1 + ka ** 2)))
            elif s.get("space", 4.0) < 4.0:           # radiating into a reduced space: in front of its plane only
                D = (4.0 / s["space"]) * (1.0 if kind == "omni" else beam) * (cos[None] > 0)
            elif kind == "omni":
                D = 1.0
            else:
                D = beam
                if kind == "baffle":
                    D = 2 * D * (cos[None] > 0)
                else:                                  # behind the source's plane: fades with ka
                    D = np.where(cos[None] >= 0, D, D / (1 + ka ** 2))
            p += u[:, None] * G * D
    return p


def arc(centre, axis, up, plane: str, radius: float, angles_deg):
    """Points on a circle around `centre`: 0 degrees along `axis`; "horizontal" turns about `up`, "vertical" in
    the plane of `axis` and `up`."""
    axis = np.asarray(axis, float)
    up = np.asarray(up, float)
    axis = axis - (axis @ up) * up if plane == "horizontal" and abs(axis @ up) < 0.99 else axis
    axis = axis / np.linalg.norm(axis)
    side = np.cross(up, axis) if plane == "horizontal" else up - (up @ axis) * axis
    if np.linalg.norm(side) < 1e-9:                    # axis along up: any perpendicular will do
        side = np.cross(axis, [1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0, 0, 1.0])
    side = side / np.linalg.norm(side)
    t = np.radians(np.asarray(angles_deg, float))
    return np.asarray(centre)[None] + radius * (np.cos(t)[:, None] * axis[None] + np.sin(t)[:, None] * side[None])


FOLDS = "folds of "                  # the reason of a fold limit (B-005): the plots label it "folds"


def accuracy_limit(build, definition, model, air: Air = AIR, fem: dict | None = None, frange=None) -> dict:
    """Frequency above which Tier 1 directivity (and on-axis SPL) is not reliable, with the reason: the lowest of
    the baffle step of the driver's baffle c/(pi W), the box size (ka = 1 for a sphere of the model's outer
    volume) and the first cross-mode of the lines that radiate (c/2w); a folded line's fold limit too (B-005,
    tier1.fold_limit: kind "folds" when it is the lowest).
    fem {air space: (lo, hi)}: spaces solved by the Tier 2 FEM over lo-hi; a space's own limit inside that range
    moves to hi (none when hi reaches the top of frange (f lo, f hi), the plotted range). all_fem: every inside
    space is FEM over the whole frange, the limit left is the exterior radiation (still Tier 1)."""
    items = []
    fem = fem or {}
    top = float(frange[1]) if frange is not None else np.inf

    def space(name, f, reason):
        """A space's own limit, moved by its FEM range."""
        if name in fem:
            lo, hi = fem[name]
            if lo * (1 - 1e-9) <= f <= hi * (1 + 1e-9):
                if hi >= top * (1 - 1e-9):
                    return
                f, reason = hi, f"{reason}, Tier 2 up to {hi:.0f} Hz"
        items.append((f, reason))
    size = build.size
    if size is not None:
        a = (3 * float(np.prod(size)) / (4 * np.pi)) ** (1 / 3)
        items.append((air.c / (2 * np.pi * a), f"box size, ka = 1 at an equivalent radius of {a * 1e3:.0f} mm"))
        for d in definition.driver_like():
            s, bd = build.surfaces.get(d.name), build.drivers.get(d.name)
            if s is None or not bd or bd.get("front") != "Exterior":
                continue
            k = int(np.argmax(np.abs(s["normal"])))
            W = min(size[i] for i in range(3) if i != k)
            items.append((air.c / (np.pi * W), f"baffle step of the {W * 1e3:.0f} mm wide baffle"))
    if model is not None:
        for ln, d in model.lines.items():               # every line, radiating or inside (E5): above its first
            r = model.regions[ln]                        # cross-mode the 1D model of it is not reliable
            H = r.info.get("height")
            Smax = r.info.get("S_max") or float(d["profile"].S.max())
            ends = [build.surfaces.get(x, {}).get("width", 0.0) for x in (d["a"], d["b"])]
            w = max([max(Smax / H, H) if H else 2 * np.sqrt(Smax / np.pi)] + ends)
            space(ln, air.c / (2 * w), f"1D limit of {ln}, first cross-mode across {w * 1e3:.0f} mm")
            try:                                         # B-005: a folded line reads high above its fold limit
                from .tier1 import fold_limit, folds
                pS, pdx = r.info.get("path_S"), r.info.get("path_dx")   # the passage's own sections (B-269)
                fl = (folds(r.info.get("centre"), pS, pdx) if pS else
                      folds(r.info.get("centre"), d["profile"].S, d["profile"].dx))
                ff = fold_limit(fl, air)
            except Exception:                            # noqa: BLE001 - no centreline: no fold limit
                ff = None
            if ff is not None:
                e = max(f["E"] for f in fl)
                space(ln, ff, f"{FOLDS}{ln}, the widest turn {e * 1e3:.0f} mm wider than its legs")
        for rg in build.regions:                         # a chamber is one pressure up to its first standing wave
            rm = model.regions.get(rg["name"])
            if rm is None or rm.kind != "chamber" or rg.get("exterior") or rg.get("volume", 0) < 1e-4:
                continue
            bb = np.asarray(rg.get("bbox", ()), float)
            if bb.size == 6:
                L = float(np.max(bb[3:] - bb[:3]))
                space(rg["name"], air.c / (2 * L), f"first standing wave of {rg['name']} along {L * 1e3:.0f} mm")
    inside = [n for n, r in (model.regions.items() if model is not None else ()) if r.kind != "exterior"]
    all_fem = bool(inside) and frange is not None and all(
        n in fem and fem[n][0] <= float(frange[0]) * (1 + 1e-9) and fem[n][1] >= top * (1 - 1e-9) for n in inside)
    if not items:
        return dict(f=None, reason="", items=[], all_fem=all_fem)
    items.sort()
    return dict(f=float(items[0][0]), reason=items[0][1], items=items, all_fem=all_fem,
                kind="folds" if items[0][1].startswith(FOLDS) else "")
