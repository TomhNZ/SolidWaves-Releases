"""The path network of an enclosure: the middle path of its air from every closed end (or the driver on it) to the
middle of the mouth, with the joins, the mirror images of a symmetric design and the driver taps. Check paths draws
it; validation/middle_paths draws it as the section images of the "Mathematical Middle Path Lines" artifact.

The method (independent of the per-space quick solve and of Tier 1):
  1. The definition's drivers, mouths and ports only (interfaces, throats and braces left out), without the drivers'
     motor proxies: the lines are the middle path of the cabinet's air, the same for any driver in it (B-372). The
     inside air is one space, each diaphragm a wall (two voxels thick, grown at its rim) between its sides.
  2. The air voxelised (4-10 mm). A 2.5D design (an extrusion) is worked in the extrusion's middle layer, along the
     most uniform axis whose middle layer reaches the mouth (none: 3D); air of that layer that reaches the mouth only
     off the plane (the large model's short channel) gets its line by a 3D route.
  3. Route lengths from the middle part of the mouth (Dijkstra; a mouth over several ports: the middle of each
     opening): the closed ends are their local maxima, found through the air only (not across a diaphragm).
  4. From each closed end, deepest first: the start is the middle of the closed end (the widest air of the strip
     along its end wall), or the driver when it sits on that wall, or the driver when the space behind it is a
     chamber opening into a narrower line (ICX) and the part behind the driver is under a fifth of the line (an
     offset driver's closed part is the line's own: an MLTL). A driver whose chamber a drawn line already passes
     through, with no constriction between, is a tap on that line and starts none. The line follows the middle of
     the channels (each step costs more the farther it is from the channel's ridge: strongly in a narrow channel,
     weakly across a wide space) to the middle of the mouth. A later line stops where it meets an earlier one's
     channel (a join, along the air), or where it runs beside it across a sheet-like channel (alongside); lines
     meeting at the mouth both reach it; a branch shorter than 0.1 m or 1.5 channel half-widths is left out (a
     driver's own feed line only under 0.1 m).
  5. In a design symmetric about a plane (the air, the drivers and the mouth map onto themselves), a line that leaves
     the plane gets its mirror image when the image lies in the air and ends in the mouth or at a join. Of the images
     across every plane and pair of planes only those that add a passage are kept, the one adding most first: each
     passage is drawn once (the Multi axis horn: the line over the divider to one mouth and its image across both
     planes, under it to the other; the two other images run where these two do). An off-plane route of a 2.5D
     design (step 2) also gets its image across the extrusion's own mirror plane (PHstandard: the line through
     Port 1, its dotted image through Port 2).
  6. The lines on the flow centre (the user 7.12: the line the sound takes, not the widest air): Tier 1's line
     potential on the air (0 at a zone across each line's start, 1 at the mouth), its slabs of equal potential,
     each slab's centre of its flowing air (its still air left out; a symmetric design's slab on the line's side of
     the plane). Where the route leaves these centres for a long stretch (round the wide middle of a mouth chamber)
     the line takes them, where they stay in the air and in the passage's core; elsewhere the route is the middle
     already and stays (a fold, a U-bend: the centres scatter; drawn lines stay inside the closed air, B-186).
  The window draws the network with one line per air space (one_per_space) and without the parts in a space Tier 1
  runs as a chamber (clip_chambers: a line from a chamber's far wall starts at the port it leaves by). The view keeps
  the flow-centre points where they are (viewer.centred, "centre").
  7. Driver taps: each side of each diaphragm taps the line that passes its slab of equal potential, where it
     passes (Tier 1's tap: "tapped at 0.27 m from the closed end"); a side in a pocket taps the line nearest along
     the air where its potential is, however far (B-338, B-350). A thin plate across the middle of a mouth is air
     for the lines, defined as a brace or not (B-350).
  A Port element's outer end is a mouth of the lines and its bore the air of the space it leaves (B-359): the air
  behind a port gets its line through the port, a design with ports only gets its network.
"""
import numpy as np

import os as _os
DRIVER_LINES = _os.environ.get("SOLIDWAVES_DRIVER_LINES", "1") != "0"   # driver lines (rule B, 2026-11-06); 0 turns off
PLANE_DRIVERS_FIRST = True   # V5: rule B's driver lines from the driver sides nearest the mirror planes first
MIRROR_ARMS = _os.environ.get("SOLIDWAVES_MIRROR_ARMS", "1") != "0"     # B-287: a line on a mirror plane, its image an arm
FED_SHARE = 0.45   # a driver line when the nearest drawn line passes farther than this share of the cone's way out
TAP_REACH = 0.25   # m: a driver side taps the nearest line within this, along the air
FED_TAPS = True    # B-338, B-350: every driver side in a line's air space taps its nearest line, however far
DUMMY = dict(name="test", Re=6.0, Le=5e-4, Bl=10.0, Mms=0.03, Sd=0.02, Fs=40.0, Qms=5.0)
DRIVER_GEOMETRY = ("surface", "front_sign", "front_dir")   # a driver's parameters the lines use: its surface only


def _reduced(definition):
    """Drivers, mouths, caps and ports only, and the braces the user fills with air (mode ignore or loss): the
    cabinet's air as the lines see it. A driver is its surface only: no motor proxy and the placeholder parameters,
    so the lines and their memo key are the same for any driver in the cabinet (B-372: with the proxy a wall of the
    lines' routes, Othorn's line went over the motor with one driver and through it with another). An ignored plate
    left out stayed a wall and the line went round it (B-168, TLBOX1's two braces on its mirror plane: the line
    wiggled 60 mm to each side). A port stays: its outer end is a mouth of the lines, its inner end no wall (B-359:
    left out, the port's opening joined the box's air to the outside, and the air behind a port got no line)."""
    from .definition import Definition, sealed_rear
    dd = definition.to_dict()
    roles = definition.surface_roles()
    keep = []
    for e in dd["elements"]:
        if e["kind"] in ("driver", "passive_radiator"):   # a PR is a moving surface on the path like a driver
            sealed = e["kind"] == "driver" and sealed_rear(definition.get(e["name"]))
            e["kind"] = "driver"
            e["params"] = {k: v for k, v in e["params"].items() if k in DRIVER_GEOMETRY}
            e["params"]["driver"] = dict(DUMMY, sealed_rear=True) if sealed else dict(DUMMY)
            keep.append(e)
        elif e["kind"] == "boundary" and roles.get(e["name"]) in ("mouth", "cap"):   # a cap: a wall of the air
            keep.append(e)
        elif e["kind"] == "brace" and e["params"].get("mode", "keep") != "keep":     # filled with air
            keep.append(e)
        elif e["kind"] == "port":
            keep.append(e)
    dd["elements"] = keep
    dd["region_models"], dd["region_names"] = [], []
    return Definition.from_dict(dd)


def _seams(occ) -> np.ndarray:
    """Air one voxel thin between solid on both sides along an axis: a CAD seam a voxel centre fell in, no passage
    (a real one is two voxels or more at these cells). TL5, B-213: the inner panel's leg stands on the shelf
    with a 0.75 mm seam at z 129.3 mm; a row of voxel centres in it joined the closed end inside the panel to the
    channel outside, so the line started at a corner of the top chamber."""
    out = np.zeros_like(occ)
    for ax in range(3):
        if occ.shape[ax] < 3:
            continue
        sol = np.pad(~occ, [(1, 1) if a == ax else (0, 0) for a in range(3)], constant_values=True)
        lo_ = np.take(sol, range(occ.shape[ax]), axis=ax)
        hi_ = np.take(sol, range(2, occ.shape[ax] + 2), axis=ax)
        out |= occ & lo_ & hi_
    return out


PLANE_PLATE = 0.030                  # m: a plate on a mirror plane this thin or thinner, with windows, is a brace


def plane_braces(occ, lo, g, planes, tmax=PLANE_PLATE) -> np.ndarray:
    """The solid voxels of thin plates lying on the mirror planes [(axis, value m)] that have windows: braces of a
    symmetric passage, air for its line, as a brace the user fills with air (B-168). B-237, TH2 as built: the user
    filled two of the four 18 mm spine plates on z = 305 mm, the two others stayed walls, and the line left the plane
    by 80 mm to pass them through the upper folds; it was drawn off the middle, its mirror half beside it. A plate
    column: solid on the plane, air on both sides within tmax / 2. A window: air on the plane bordered mostly by
    plate columns, not by walls that cross the plane. A plate without a window (a divider between two passages)
    stays a wall."""
    from scipy import ndimage
    out = np.zeros(occ.shape, bool)
    for ax, val in planes:
        n = occ.shape[ax]
        x = lo[ax] + (np.arange(n) + 0.5) * g
        kc = np.flatnonzero(np.abs(x - val) <= 0.5 * g + 1e-9)
        if not len(kc):
            continue
        O = np.moveaxis(occ, ax, 0)
        a0, a1 = int(kc.min()), int(kc.max())
        reach = int(np.ceil(0.5 * tmax / g)) + 1
        on = ~O[a0:a1 + 1].all(0)                        # solid on the plane
        up_fill, dn_fill = np.ones(on.shape, bool), np.ones(on.shape, bool)
        up_air, dn_air = np.zeros(on.shape, bool), np.zeros(on.shape, bool)
        fill_up, fill_dn = [], []
        for t in range(1, reach + 1):
            for k, fill, air, lst in ((a1 + t, up_fill, up_air, fill_up), (a0 - t, dn_fill, dn_air, fill_dn)):
                if not 0 <= k < n:
                    lst.append((k, np.zeros(on.shape, bool)))
                    continue
                a = O[k]
                air |= fill & a                          # the first air beyond the plane
                lst.append((k, fill & ~a))
                fill &= ~a
        plate = on & up_air & dn_air
        if not plate.any():
            continue
        wall_ = on & ~plate
        lab, nl = ndimage.label(~on)                     # air on the plane: its pieces
        win = np.zeros(on.shape, bool)
        for q in range(1, nl + 1):
            piece = lab == q
            rim = ndimage.binary_dilation(piece) & ~piece
            if rim.any() and np.count_nonzero(rim & plate) >= 0.5 * np.count_nonzero(rim):
                win |= piece
        if not win.any():
            continue
        lp, npl = ndimage.label(plate, np.ones((3, 3)))
        near = ndimage.binary_dilation(win, np.ones((3, 3)))
        keep = np.isin(lp, np.unique(lp[near & plate]))
        keep &= lp > 0
        F = np.moveaxis(out, ax, 0)
        for k in range(a0, a1 + 1):
            F[k] |= keep & ~O[k]
        for lst in (fill_up, fill_dn):
            for k, m_ in lst:
                if 0 <= k < n:
                    F[k] |= keep & m_
        _ = wall_
    return out & ~occ


def _on_mesh(X2, P2, T) -> np.ndarray:
    """Points (n, 2) inside any triangle of a planar mesh given in the same two coordinates."""
    A, B, C = P2[T[:, 0]], P2[T[:, 1]], P2[T[:, 2]]
    out = np.zeros(len(X2), bool)
    e = 1e-9
    for k in range(0, len(T), 512):
        a, b_, c = A[k:k + 512], B[k:k + 512], C[k:k + 512]
        v0, v1 = b_ - a, c - a
        den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        ok = np.abs(den) > 1e-14
        if not ok.any():
            continue
        a, v0, v1, den = a[ok], v0[ok], v1[ok], den[ok]
        w = X2[:, None, :] - a[None]
        s = (w[..., 0] * v1[None, :, 1] - w[..., 1] * v1[None, :, 0]) / den
        t = (v0[None, :, 0] * w[..., 1] - v0[None, :, 1] * w[..., 0]) / den
        out |= ((s >= -e) & (t >= -e) & (s + t <= 1 + e)).any(1)
    return out


def mouth_plates(occ, lo, g, mouths, tmax=PLANE_PLATE) -> np.ndarray:
    """The solid voxels of thin plates across the middle of a mouth [surface dicts]: braces, air for the lines (B-350).
    Lonely TH18: a 15 mm plate 15 mm behind the mouth, across its whole width at mid-height. A wall, it split the
    mouth chamber into an upper and a lower way of equal cost, and the line flipped between them as the user defined
    the brace or not; kept off, the line hooked onto the mouth's middle at its edge (B-354). Air, the line runs
    through it straight to the mouth's middle, the flow divided evenly round it. A plate: solid at most tmax thick along an axis across the mouth's normal, air on
    both sides; seen along the normal it lies inside the opening, its middle within the middle half of the opening
    across it, and it runs across at least 0.8 of the opening. It lies behind the mouth within two half-widths of the
    channel there (half the opening across the plate): a divider that runs deeper is a wall."""
    from scipy import ndimage
    out = np.zeros(occ.shape, bool)
    nmax = int(np.floor(tmax / g + 1e-9)) + 1
    for s in mouths:
        msh = s.get("mesh") or {}
        P, T = np.asarray(msh.get("points", []), float), np.asarray(msh.get("triangles", []), int)
        n = np.asarray(s.get("normal", (0, 0, 0)), float)
        if len(T) == 0 or np.linalg.norm(n) < 0.5:
            continue
        n = n / np.linalg.norm(n)
        nax = int(np.argmax(np.abs(n)))
        if abs(n[nax]) < 0.95:                           # (an axis-aligned mouth only)
            continue
        val = float(np.mean(P[:, nax]))
        ins = -np.sign(n[nax])                           # into the enclosure
        for ax in [a for a in range(3) if a != nax]:
            lax = 3 - nax - ax                           # the plate's length runs along lax
            ext_t, ext_l = float(np.ptp(P[:, ax])), float(np.ptp(P[:, lax]))
            if ext_t <= 0 or ext_l <= 0:
                continue
            hw = 0.5 * ext_t
            sol = np.moveaxis(~occ, ax, 0)
            m = np.zeros(sol.shape, bool)
            N = sol.shape[0]
            for t in range(1, nmax + 1):                 # a solid run of t cells with air at both ends
                if N < t + 2:
                    break
                run = ~sol[:N - t - 1] & ~sol[t + 1:]
                for k in range(1, t + 1):
                    run = run & sol[k:N - t - 1 + k]
                for k in range(1, t + 1):
                    m[k:N - t - 1 + k] |= run
            cand = np.moveaxis(m, 0, ax)
            if not cand.any():
                continue
            lab, _ = ndimage.label(cand, np.ones((3, 3, 3)))
            for q, sl in enumerate(ndimage.find_objects(lab), start=1):
                I = np.argwhere(lab[sl] == q) + np.array([s_.start for s_ in sl])
                X = lo + (I + 0.5) * g
                depth = (X[:, nax] - val) * ins
                if depth.min() < -g or depth.max() > 2.0 * hw:
                    continue
                if abs(0.5 * (X[:, ax].min() + X[:, ax].max()) - float(np.mean(P[:, ax]))) > 0.25 * ext_t:
                    continue
                if np.ptp(X[:, lax]) + g < 0.8 * ext_l:
                    continue
                pick = X[:: max(1, len(X) // 400)]
                if not _on_mesh(pick[:, [ax, lax]], P[:, [ax, lax]], T).all():
                    continue
                out[tuple(I.T)] = True
    return out & ~occ


FLOW_CENTRE = _os.environ.get("SOLIDWAVES_FLOW_CENTRE", "1") != "0"   # the lines on the flow centre (the user 7.12)
FLOW_STEP = 2.0                      # band of equal potential: about this many cells thick along a line
FLOW_VOXELS = 150_000                # the flow's potential on at most about this many cells (a coarser grid)
FLOW_STILL = 0.4                     # |grad phi| below this share of its slab's flux-weighted mean: still air (a
#                                      box's slabs from a corner span wall to wall, their still ends left out)
FLOW_DEV = 0.35                      # the route this share of the channel's half-width off the flow centre ...
FLOW_FAR = 3.0                       # ... or this many cells (a wide space: TH18's route 38 mm off the centre)
FLOW_RUN = 0.15                      # ... over this many metres (and three half-widths) or more: the centre drawn
FLOW_CUT = 0.85                      # ... and at least this share of the route's length there (no corner cut)
FLOW_REACH = 1.5                     # a flow centre at most this many channel half-widths from the route
FLOW_CORE = 0.7                      # ... and in the channel's core: this share of its half-width from the walls (in
#                                      a fold the flux crowds the inner wall: the route through the middle there)
END_ALONG = 0.85                     # a closed end's face across a channel: the way to the mouth shortens by at
#                                      least this share of a step along the channel (end_face)
END_SPAN = 4.0                       # a line end's offset from the centre taken up over this many times it
#                                      (at most 21 deg off the passage on the way to the mouth's middle or a join)


def _flow_potential(grid, starts, mouth, g):
    """phi on the air of `grid` connected to the mouth: 0 at the line starts, 1 at the mouth, the walls closed
    (Tier 1's line potential). A large 3D grid is solved on cells of 2 or more of its cells (at most about
    FLOW_VOXELS: a cell is air where more than half of it is; the starts and the mouth's cells kept), as Tier 1's
    quick solve is coarser than its mesh. Returns (phi (nan off the air), |grad phi|, its grid), or None."""
    from scipy import ndimage
    from .paths_voxel import Grid, _grad, _laplacian, _solve
    if not len(starts) or not len(mouth):
        return None
    occ, pg = grid.occ, grid
    starts, mouth = np.asarray(starts, int), np.asarray(mouth, int)
    f = int(np.ceil((occ.sum() / FLOW_VOXELS) ** (1 / 3))) if occ.sum() > FLOW_VOXELS else 1
    if f > 1:
        sh = -(-np.array(occ.shape) // f)
        pad = np.zeros(sh * f, bool)
        pad[:occ.shape[0], :occ.shape[1], :occ.shape[2]] = occ
        cnt = pad.reshape(sh[0], f, sh[1], f, sh[2], f).sum(axis=(1, 3, 5))
        occ = cnt > 0.5 * f ** 3
        starts, mouth = np.unique(starts // f, axis=0), np.unique(mouth // f, axis=0)
        occ[tuple(starts.T)] = True
        occ[tuple(mouth.T)] = True
        pg = Grid(occ, grid.lo, grid.g * f)
    lab, _ = ndimage.label(occ, np.ones((3, 3, 3)))
    keep = np.unique(lab[tuple(mouth.T)])
    keep = keep[keep > 0]
    occ = np.isin(lab, keep) & occ
    L, idx, I3 = _laplacian(occ)
    if not len(I3):
        return None
    N = len(I3)
    fixed, val = np.zeros(N, bool), np.zeros(N)
    s_ = idx[np.ravel_multi_index(tuple(starts.T), occ.shape)]
    m_ = idx[np.ravel_multi_index(tuple(mouth.T), occ.shape)]
    s_, m_ = s_[s_ >= 0], m_[m_ >= 0]
    if not len(s_) or not len(m_):
        return None
    fixed[m_] = True
    fixed[s_] = True
    val[m_] = 1.0
    x = np.clip(_solve(L, fixed, val, np.zeros(N)), 0.0, 1.0)
    phi = np.full(occ.shape, np.nan)
    phi[tuple(I3.T)] = x
    gp = np.zeros(occ.shape)
    gp[tuple(I3.T)] = _grad(x, I3, occ.shape, pg.g)
    return phi, gp, Grid(occ, pg.lo, pg.g)


def _flow_bands(phi, gp, g):
    """The slabs of equal potential: (band labels per cell (-1 off the air), the centre of each slab's flowing air
    (cell units), the bands' potential edges). The bands are of about equal length along Tier 1's line coordinate
    (x(phi) = flux below phi / Q, coarea), FLOW_STEP cells each; a slab is a connected piece of a band (26
    neighbours). Weights |grad phi| (each cell's share of the equal-potential surface), the still air of a slab left
    out (below FLOW_STILL of its flux-weighted mean: a pocket, a box's far corners)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    air = np.isfinite(phi)
    I3 = np.argwhere(air)
    v, w = phi[air], gp[air]
    o = np.argsort(v, kind="stable")
    G = np.cumsum(w[o])                                  # the flux below each level (dV = 1 cell)
    Q = float((w * w).sum())
    if Q <= 0 or G[-1] <= 0:
        return None
    X = G[-1] / Q                                        # Tier 1's line length (m), coarea
    nb = int(np.clip(np.ceil(X / (FLOW_STEP * g)), 8, 4000))
    edges = np.interp(np.linspace(0.0, G[-1], nb + 1), G, v[o])
    edges[0], edges[-1] = -1.0, 2.0
    band = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nb - 1)
    shape = phi.shape
    idx = -np.ones(phi.size, np.int64)
    flat = np.ravel_multi_index(tuple(I3.T), shape)
    idx[flat] = np.arange(len(I3))
    rows, cols = [], []
    for off in [(a, b_, c) for a in (-1, 0, 1) for b_ in (-1, 0, 1) for c in (-1, 0, 1) if (a, b_, c) > (0, 0, 0)]:
        J = I3 + np.array(off)
        ok = np.all((J >= 0) & (J < np.array(shape)), axis=1)
        tgt = np.full(len(I3), -1, np.int64)
        tgt[ok] = idx[np.ravel_multi_index(tuple(J[ok].T), shape)]
        good = tgt >= 0
        good[good] = band[good] == band[tgt[good]]
        rows.append(np.flatnonzero(good))
        cols.append(tgt[good])
    r, c = np.concatenate(rows), np.concatenate(cols)
    n, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(len(I3),) * 2), directed=False)
    ref = np.bincount(band, weights=w * w, minlength=nb) / np.maximum(np.bincount(band, weights=w, minlength=nb),
                                                                     1e-30)   # the slab's area where the air flows
    ww = w * np.clip((w / np.maximum(ref[band], 1e-30) - 0.5 * FLOW_STILL) / FLOW_STILL, 0.0, 1.0) + 1e-30
    #                                                      (still air left out, faded in: paths_voxel.STILL, pockets)
    cen = np.column_stack([np.bincount(lab, weights=ww * I3[:, k], minlength=n) for k in range(3)])
    cen /= np.bincount(lab, weights=ww, minlength=n)[:, None]
    out = -np.ones(shape, np.int64)
    out[air] = lab
    o2 = np.argsort(lab, kind="stable")                  # the cells of each slab (a side's centre on demand)
    cuts = np.r_[0, np.cumsum(np.bincount(lab, minlength=n))]
    return out, cen, edges, dict(order=o2, cuts=cuts, I3=I3, ww=ww)


def _resampled(P, step):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if arc[-1] <= 0:
        return P.copy(), arc
    s = np.linspace(0.0, arc[-1], max(2, int(np.ceil(arc[-1] / step)) + 1))
    return np.column_stack([np.interp(s, arc, P[:, j]) for j in range(3)]), s


def _smooth_ramp(d, span):
    """1 at d = 0, 0 from d = span on, with no kink at either end (smoothstep): a line end's offset taken up."""
    t = np.clip(1.0 - np.asarray(d, float) / max(span, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _box(x, k):
    """A moving mean over 2k + 1 points, k one number or one per point. Beyond an end the values are reflected
    through the end value (odd), so an end keeps its value and the points near it are smoothed as the others, along
    the line's direction there (a window cut at the end pulled the end in along the line, TH18's centre 0.12 m short
    of its mouth; a window shrunk to the end left the last points raw, Othorn's hook at its mouth: B-354)."""
    x = np.asarray(x, float)
    k = np.broadcast_to(np.asarray(k), x.shape).astype(int)
    if np.all(k < 1) or len(x) < 3:
        return x.copy()
    K = int(min(k.max(), len(x) - 1))
    k = np.minimum(k, K)
    xp = np.r_[2.0 * x[0] - x[K:0:-1], x, 2.0 * x[-1] - x[-2:-K - 2:-1]]
    c = np.cumsum(np.r_[0.0, xp])
    i = np.arange(len(x)) + K
    return (c[i + k + 1] - c[i - k]) / (2 * k + 1)


_DEBUG = None                        # a list: flow_centred's working data kept (validation/middle_paths review)


def flow_centred(P, grid, fb, dbf, W, pins=(), fgrid=None, soft=None, shared=frozenset()):
    """A line (m) moved onto the flow centre of its passage (the user 7.12: the line the sound takes, not the widest
    air). Each point takes the centre of flux of its slab of equal potential (_flow_bands: Tier 1's slices) where
    that centre stays in the air: in the same passage (the straight way to it in the air), in the channel's core
    (FLOW_CORE), within FLOW_REACH half-widths of the route or of its own channel. The centre is taken only where the
    route leaves it for a long stretch (FLOW_DEV, FLOW_RUN) and is not much shorter there (FLOW_CUT: no cut across
    the inside of a bend); elsewhere (a fold, a U-bend, a slab that wraps round a wall's tip) the route through the
    middle of the air is kept: drawn lines stay inside the closed air (B-186). The two blend over about a channel
    half-width, and the line is smoothed over one half-width. pins: [(axis, value m)] mirror planes a point on keeps
    (the middle of a symmetric passage). The ends stay where the route has them (a closed end, a driver, the mouth's
    middle, a join): the line on the centre is shifted onto them smoothly (end_shift). soft: the plates on a mirror plane that are air for the route (plane_braces): the
    centre keeps out of them (FT30: through a spine plate's window, across the plate in the section). shared: the
    slabs another line passes too (two flows that merge: their slab's centre is neither line's; Type R's two lines
    over their last 0.15 m to the mouth). Returns (points, share on the centre per point of the resampled route,
    share of the line on the centre)."""
    lab, cen, _, ex = fb
    g = grid.g
    occ_c = grid.occ if soft is None or not soft.any() else grid.occ & ~soft   # (the air the centre may take)
    fgrid = grid if fgrid is None else fgrid             # the potential's grid (coarser for a large 3D space)
    shape = np.array(grid.occ.shape)
    fshape = np.array(lab.shape)
    R, s = _resampled(np.asarray(P, float), 0.75 * g)
    n = len(R)
    if n < 6:
        return np.asarray(P, float), np.zeros(len(P)), 0.0
    J = np.clip(grid.index(R)[0], 0, shape - 1)
    Jf = np.clip(fgrid.index(R)[0], 0, fshape - 1)
    L_ = lab[tuple(Jf.T)]
    for i in np.flatnonzero(L_ < 0):                     # a route point on a wall cell: the nearest air within 2 cells
        best = None
        for d in np.argwhere(np.ones((5, 5, 5), bool)) - 2:
            K = np.clip(Jf[i] + d, 0, fshape - 1)
            if lab[tuple(K)] >= 0 and (best is None or np.abs(d).sum() < best[0]):
                best = (np.abs(d).sum(), K)
        if best is not None:
            L_[i] = lab[tuple(best[1])]
    C = np.where((L_ >= 0)[:, None], fgrid.lo + (cen[np.maximum(L_, 0)] + 0.5) * fgrid.g, R)
    if pins:                                             # a symmetric design: the centre of the slab's part on the
        memo_ = {}                                       # route's side of each mirror plane (a slab across a plane
        Xc = fgrid.lo + (ex["I3"] + 0.5) * fgrid.g       # holds the flow of both sides: C2E's two channels meet
        for i in np.flatnonzero(L_ >= 0):                # above the mouth), then as far off the plane as the route is
            sg = tuple(0 if abs(R[i, ax] - val) <= 1.5 * g else int(np.sign(R[i, ax] - val)) for ax, val in pins)
            if not any(sg):
                continue
            key_ = (int(L_[i]), sg)
            if key_ not in memo_:
                ii = ex["order"][ex["cuts"][L_[i]]:ex["cuts"][L_[i] + 1]]
                m_ = np.ones(len(ii), bool)
                for (ax, val), s_ in zip(pins, sg):
                    if s_:
                        m_ &= (Xc[ii, ax] - val) * s_ >= -0.75 * fgrid.g
                w_ = ex["ww"][ii][m_]
                memo_[key_] = (Xc[ii][m_] * w_[:, None]).sum(0) / w_.sum() if m_.any() and w_.sum() > 0 else None
            if memo_[key_] is not None:
                C[i] = memo_[key_]
        for ax, val in pins:                             # (in a passage across the plane: a channel beside a
            off_c = np.abs(C[:, ax] - val)               # divider on it has its own centre, THAM15, B-374)
            f_ = np.clip(np.abs(R[:, ax] - val) / np.maximum(off_c, 1e-9), 0.0, 1.0)
            Jp = np.clip(grid.index(R)[0], 0, np.array(grid.occ.shape) - 1)
            f_ = np.where(_reaches_plane(grid.occ, grid.lo, g, ax, val)[tuple(Jp.T)], f_, 1.0)
            C[:, ax] = val + (C[:, ax] - val) * f_
    Wr = np.maximum(W[tuple(J.T)], 2 * g)
    dbg = {} if _DEBUG is None else _DEBUG.append({}) or _DEBUG[-1]
    dbg.update(R=R, C=C.copy(), L=L_.copy(), lo=grid.lo, g=g)
    ok = L_ >= 0
    Jc, okc = grid.index(C)
    Jc = np.clip(Jc, 0, shape - 1)
    Wc = np.maximum(W[tuple(Jc.T)], 2 * g)
    r1 = np.linalg.norm(C - R, axis=1) <= FLOW_REACH * np.maximum(Wr, Wc) + g
    r2 = okc & occ_c[tuple(Jc.T)]
    r3 = dbf[tuple(Jc.T)] >= FLOW_CORE * np.minimum(Wc, dbf[tuple(J.T)]) - 0.5 * g   # (as far in as the route)
    ok &= r1 & r2 & r3
    if shared:
        ok &= ~np.isin(L_, np.fromiter(shared, np.int64))
    dbg.update(r1=r1, r2=r2, r3=r3)
    for i in np.flatnonzero(ok):                         # the same passage: the straight way in the air
        m_ = int(np.ceil(np.linalg.norm(C[i] - R[i]) / (0.5 * g))) + 1
        S = R[i] + (C[i] - R[i]) * np.linspace(0, 1, m_)[:, None]
        Js, oks = grid.index(S)
        ok[i] = bool(np.all(oks) and occ_c[tuple(np.clip(Js, 0, shape - 1).T)].all())
    ds = float(s[1] - s[0]) if n > 1 else g
    W0 = float(np.median(Wr))
    k = int(np.clip(round(0.5 * W0 / ds), 2, 40))      # the blend's ramp
    kc = np.clip(np.round(np.minimum(Wc, 4 * Wr) / ds), 2, 80).astype(int)   # the centre smoothed over its
    Cs = np.column_stack([_box(C[:, j], kc) for j in range(3)])   # channel's half-width (a wide space's slabs scatter)
    i_ = 0                                               # a gap of under a ramp in the centre: the centre (a slab
    while i_ < n:                                        # wrapping a wall's tip for a step is no fold; the steps
        if ok[i_]:                                       # are checked in the air below)
            i_ += 1
            continue
        j_ = i_
        while j_ < n and not ok[j_]:
            j_ += 1
        if 0 < i_ and j_ < n and j_ - i_ < k:
            ok[i_:j_] = True
        i_ = j_
    dev = np.linalg.norm(Cs - R, axis=1)               # where the route leaves the flow centre for a long stretch
    far = ok & (dev > np.minimum(FLOW_DEV * np.maximum(Wr, 2 * g), FLOW_FAR * g))   # (across the wide middle of a
    #                                                      mouth chamber: TH18's and
    take = np.zeros(n, bool)                             # Othorn's) the centre; elsewhere the route, which is
    dbg.update(far=far.copy(), dev=dev.copy(), okpre=ok.copy(), W0=W0, Cs=Cs.copy(), k=k, kc=kc)   # (the review)
    i_ = 0                                               # the middle already (a channel, a fold: the slabs' centres
    while i_ < n:                                        # scatter there, B-186)
        if not far[i_]:
            i_ += 1
            continue
        j_ = i_
        while j_ < n and far[j_]:
            j_ += 1
        if s[min(j_, n - 1)] - s[i_] >= max(FLOW_RUN, 3.0 * W0):
            a_, b_ = i_, j_                              # widened while the centre holds, to blend in
            while a_ > 0 and ok[a_ - 1] and i_ - a_ < 3 * k:
                a_ -= 1
            while b_ < n and ok[b_] and b_ - j_ < 3 * k:
                b_ += 1
            lr_, lc_ = _poly_len(R[a_:b_]), _poly_len(Cs[a_:b_])
            dbg.setdefault("stretch", []).append((a_, b_, lr_, lc_))
            if lc_ >= FLOW_CUT * lr_:                    # (much shorter: the centre cuts the inside of a bend,
                take[a_:b_] = True                       # Lonely TLS12, Steele POC#7, the paraflex stress designs)
        i_ = j_
    ok = ok & take
    dbg.update(take=take.copy())
    w = ok.astype(float)
    w[0], w[-1] = w[1], w[-2]                            # an end's own point lies on a wall or the opening: it takes
    #                                                      its neighbour's (end_shift puts it back in place)
    arc_ = s - s[0]                                      # (along the line from its start, and to its end)
    to_end = arc_[-1] - arc_

    def end_shift(e, d):
        """The share of an end's offset e (m) from the centre a point d metres from that end takes: 1 at the end, 0 from
        END_SPAN times the offset on, smooth at both (the line meets its end point along its passage: B-354, B-376,
        no hook onto the mouth's middle or a join)."""
        return _smooth_ramp(d, min(max(END_SPAN * float(np.linalg.norm(e)), 2.0 * k * ds), 0.5 * arc_[-1]))

    def blended(w):
        """The route moved by w onto the centre, smoothed, shifted at its ends back onto the route's (end_shift);
        the route kept with its ramp where a step leaves the air (w cut there)."""
        for _ in range(6):
            we = np.minimum.reduce([np.r_[w[j:], np.full(j, 1.0)] if j >= 0 else np.r_[np.full(-j, 1.0), w[:j]]
                                    for j in range(-k, k + 1)])   # eroded: a short stretch on the centre is none
            we = np.minimum(we, w)
            wr = np.clip(_box(we, k), 0.0, 1.0)
            Q = R + wr[:, None] * (Cs - R)
            Q = np.column_stack([_box(Q[:, j], k) for j in range(3)])
            for i0, d_ in ((0, arc_), (-1, to_end)):
                e_ = R[i0] - Q[i0]
                Q += end_shift(e_, d_)[:, None] * e_
            Q[0], Q[-1] = R[0], R[-1]
            for ax, val in pins:
                on = np.abs(R[:, ax] - val) <= 1.5 * g
                Q[on, ax] = R[on, ax]
            st = ~steps_in_air(Q)                        # (the ends lie on a wall or on the opening: the mouth's
            for i0 in (0, len(Q) - 2):                   # middle; the step to them half way in the air, the steps
                Jm, okm = grid.index(0.5 * (Q[i0] + Q[i0 + 1]))   # within 1.5 cells of them not checked)
                st[i0] = not (okm and grid.occ[tuple(np.clip(Jm, 0, shape - 1))])
            for e_ in (R[0], R[-1]):
                nr = np.linalg.norm(Q - e_, axis=1) <= 1.5 * g
                st &= ~(nr[:-1] & nr[1:])
            bad = np.r_[st, False] | np.r_[False, st]
            bad &= wr > 1e-9                             # (the route's own steps as they are)
            if not bad.any():
                return Q, wr
            for i in np.flatnonzero(bad):                # the route kept there, with its ramp
                w[max(0, i - k):i + k + 1] = 0.0
        return R.copy(), np.zeros(n)

    def steps_in_air(Q):
        """Per step of the line: it stays in the air the centre may take."""
        out = np.ones(max(len(Q) - 1, 0), bool)
        for i in range(len(Q) - 1):
            m_ = int(np.ceil(np.linalg.norm(Q[i + 1] - Q[i]) / (0.4 * g))) + 1
            S = Q[i] + (Q[i + 1] - Q[i]) * np.linspace(0, 1, m_)[:, None]
            Js, oks = grid.index(S)
            out[i] = bool(np.all(oks) and occ_c[tuple(np.clip(Js, 0, shape - 1).T)].all())
        return out

    Q, wr = blended(w)
    dbg.update(ok=ok.copy(), wr=wr.copy())
    return Q, wr, float(np.mean(wr))


def _reaches_plane(occ, lo, g, ax, val) -> np.ndarray:
    """The air cells joined to the mirror plane (axis ax, at val m) by a straight column of air along ax: the
    passages across the plane, not a channel beside a divider on it."""
    O = np.moveaxis(occ, ax, 0)
    k0 = int(np.clip(np.floor((val - lo[ax]) / g), 0, O.shape[0] - 1))
    out = np.zeros(O.shape, bool)
    out[k0:] = np.logical_and.accumulate(O[k0:], axis=0)
    out[:k0 + 1] |= np.logical_and.accumulate(O[:k0 + 1][::-1], axis=0)[::-1]
    return np.moveaxis(out, 0, ax)


def _local_max(D, occ, k):
    from scipy import ndimage
    Dm = np.where(occ & np.isfinite(D), D, -1.0)
    M = Dm.copy()
    for _ in range(k):                                   # the largest D within k steps through the air (a window
        M = ndimage.maximum_filter(M, size=3)            # through a wall would see the far side's distances: the
        M[~occ] = -1.0                                   # short channel under the large model's diaphragm)
    peak = occ & (Dm > 0) & (Dm >= M - 1e-12)
    lab, n = ndimage.label(ndimage.binary_dilation(peak, iterations=1) & peak | peak, np.ones((3, 3, 3)))
    out = []
    for q in range(1, n + 1):
        I = np.argwhere(lab == q)
        j = int(np.argmax(Dm[tuple(I.T)]))
        out.append((float(Dm[tuple(I[j])]), I[j]))
    return sorted(out, key=lambda t: -t[0])


def _mirror_planes(occ, lo, g, min_overlap=0.97):
    """Planes the air maps onto itself (a share min_overlap of its voxels), each at the best of the planes within a
    voxel of the middle of the air's extent (paths_voxel._mirror_planes keeps 0.97 too). B-239: the user's large compound horn STEP
    maps 97.8 % about x = 0, its slivers and a 5 mm lip at one side off; at 0.98 its mirror was not seen, and the
    main channel's two halves were drawn as two lines."""
    out = []
    n = occ.sum()
    I = np.argwhere(occ)
    for k in range(3):
        a, b = I[:, k].min(), I[:, k].max()
        best = (0.0, 0)
        for sh in (0, -1, 1, -2, 2):                     # (half voxels: the plane on a voxel's middle or its face)
            J = I.copy()
            J[:, k] = a + b + sh - J[:, k]
            ok = (J[:, k] >= 0) & (J[:, k] < occ.shape[k])
            ov = float(occ[tuple(J[ok].T)].sum() / n)
            if ov > best[0] + 1e-9:
                best = (ov, sh)
        if best[0] >= min_overlap:
            out.append((k, float(lo[k] + (a + b + best[1] + 1) / 2 * g)))
    return out


def _extrusion_axis(occ, frac=0.95, skip=()):
    """The axis along which the air's layers are most alike (paths_voxel._extruded takes the first that passes; a
    folded design is often nearly uniform along two axes: TH_box along z (all layers) and x (95 %))."""
    best = None
    for k in range(3):
        if occ.shape[k] < 6 or k in skip:
            continue
        mid = np.take(occ, occ.shape[k] // 2, axis=k)
        if mid.sum() < 20:
            continue
        diffs = [(np.take(occ, i, axis=k) ^ mid).sum() / mid.sum() for i in range(2, occ.shape[k] - 2)
                 if np.take(occ, i, axis=k).any()]
        if diffs and np.mean(np.asarray(diffs) <= 1 - frac) >= 0.9:
            score = float(np.mean(diffs))
            if best is None or score < best[1]:
                best = (k, score)
    return None if best is None else best[0]


def surface_pieces(surface: dict, gap: float = 0.002) -> list[tuple[np.ndarray, float]]:
    """(centre, area) of each separate piece of a surface's mesh: a mouth over two port openings has two. Pieces
    closer than `gap` are one. A surface of one piece keeps its own centre. Before 26.11 a line ran to the middle of a
    mouth over two ports, through the wall between them, and the section was cut in that wall."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    one = [(np.asarray(surface["centre"], float), float(surface.get("area") or 0.0))]
    msh = surface.get("mesh") or {}
    P, T = np.asarray(msh.get("points", []), float), np.asarray(msh.get("triangles", []), int)
    if len(T) < 2:
        return one
    pairs = cKDTree(P).query_pairs(gap, output_type="ndarray")   # coincident and near points join the pieces
    rows = np.r_[T[:, 0], T[:, 1], pairs[:, 0]]
    cols = np.r_[T[:, 1], T[:, 2], pairs[:, 1]]
    n, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(P), len(P))),
                                  directed=False)
    if n < 2:
        return one
    tl = lab[T[:, 0]]
    A = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    C = P[T].mean(axis=1)
    out = []
    for q in np.unique(tl):
        w = A[tl == q]
        if w.sum() >= 0.02 * A.sum():                    # a sliver of the mesh is not an opening
            out.append(((C[tl == q] * w[:, None]).sum(0) / w.sum(), float(w.sum())))
    return out if len(out) > 1 else one


def _poly_len(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


def _smooth(P, k=3):
    if len(P) < 2 * k + 2:
        return P
    Q = P.copy()
    for i in range(k, len(P) - k):
        Q[i] = P[i - k:i + k + 1].mean(0)
    return Q


def _dist_to(P, Q):
    from scipy.spatial import cKDTree
    return cKDTree(Q).query(P)[0]


def _mirror_arm(M, ln, tol):
    """(arm, split point) when the image M of line `ln` starts on the line and leaves it for good (the line starts on
    a mirror plane, B-287): one passage with two arms, its image from where it leaves the line, starting on the line
    as a split. None otherwise: the image is the other half of a passage (a line off the plane) or lies on the line."""
    P = np.asarray(ln["points"], float)
    d = _dist_to(M, P)
    if d[0] >= tol or not (d >= tol).any():
        return None
    k = int(np.argmax(d >= tol))
    if np.mean(d[k:] < tol) >= 0.5 or _poly_len(M[k:]) < 0.1:
        return None
    sp = P[int(np.argmin(np.linalg.norm(P - M[k - 1], axis=1)))]
    return np.vstack([sp, M[k:]]), sp


def _cover(lines, cands, tol, min_new=0.10):
    """The mirror images to draw: greedily the one whose points are farthest from every line drawn so far, over the
    length it adds, until none adds min_new m (or a sixth of its length): each passage once."""
    kept, out = [ln["points"] for ln in lines], []
    todo = list(cands)
    while todo:
        def new(c):
            P = c["points"]
            seg = np.r_[np.linalg.norm(np.diff(P, axis=0), axis=1), 0.0]
            far = np.min([_dist_to(P, Q) for Q in kept], axis=0) > tol
            return float(seg[far].sum())
        gains = [new(c) for c in todo]
        k = int(np.argmax(gains))
        if gains[k] < max(min_new, todo[k]["length"] / 6):
            break
        c = todo.pop(k)
        out.append(c)
        kept.append(c["points"])
    return out


def in_closed(P, T, X) -> np.ndarray:
    """Points X (k, 3) inside the closed triangulation (P, T) (m): ray parity, the majority of three skew rays (a ray
    through an edge or a vertex counts wrong on one of them at most)."""
    P, T, X = np.asarray(P, float), np.asarray(T, int), np.atleast_2d(np.asarray(X, float))
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    E1, E2 = B - A, C - A
    votes = np.zeros(len(X), int)
    for d in (np.array([1.0, 0.0127, 0.0073]), np.array([0.0091, 1.0, 0.0133]), np.array([0.0117, 0.0061, 1.0])):
        d = d / np.linalg.norm(d)
        h = np.cross(d, E2)
        a = np.einsum("ij,ij->i", E1, h)
        ok = np.abs(a) > 1e-18
        f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
        for i, x in enumerate(X):
            s = x - A
            u = f * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, E1)
            v = f * (q @ d)
            t = f * np.einsum("ij,ij->i", E2, q)
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
            votes[i] += int(np.count_nonzero(hit)) % 2
    return votes >= 2


def space_finder(regions):
    """f(points) -> the inside air space (region name) holding each point, or None: the build's regions (display
    build: their closed meshes). The spaces Check paths and Tier 1 count, with the interfaces."""
    cand = []
    for r in regions or []:
        if r.get("exterior") or float(r.get("volume") or 0.0) < 1e-5:
            continue
        msh = r.get("mesh_closed") or r.get("mesh")
        if not msh or not len(msh.get("triangles", [])):
            continue
        P = np.asarray(msh["points"], float)
        cand.append((r["name"], P, np.asarray(msh["triangles"], int), P.min(0), P.max(0)))

    def find(X):
        X = np.atleast_2d(np.asarray(X, float))
        out = [None] * len(X)
        for name, P, T, lo, hi in cand:
            inb = np.all((X >= lo) & (X <= hi), axis=1)
            idx = [i for i in np.nonzero(inb)[0] if out[i] is None]
            if idx:
                for i, ins in zip(idx, in_closed(P, T, X[idx])):
                    if ins:
                        out[i] = name
        return out
    return find


def start_space(ln, find, reach=0.06):
    """The air space a line starts in: its first point inside a space within `reach` m of its start (a start on a
    wall or a diaphragm is a few mm off the air)."""
    P = np.asarray(ln["points"], float)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    pts = P[arc <= reach][:12]
    for sp in find(pts if len(pts) else P[:1]):
        if sp is not None:
            return sp
    return None


def line_spaces(ln, find, n=24) -> tuple:
    """(the space a line starts in, the set of spaces it passes): its start (start_space) and n points along it."""
    P = np.asarray(ln["points"], float)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    at = np.linspace(0.0, arc[-1], n)
    Q = np.column_stack([np.interp(at, arc, P[:, j]) for j in range(3)])
    sp0 = start_space(ln, find)
    return sp0, frozenset(x for x in find(Q) if x is not None) | ({sp0} - {None})


def _tap_tol(g) -> float:
    """How near a driver tap sits to the line it marks (m): a tap is a point of its line."""
    return max(3.0 * float(g or 0.0), 0.03)


def mirror_halves(lines, find, taps=(), tol=0.03) -> list[int]:
    """The mirror images that are the other half of a passage already drawn (2026-11-08, P17): a closed-end image
    (start_kind "closed end", not a driver's own line) that starts in the air space where its line, or an image of it
    kept before, starts, passes the same spaces and carries no driver tap of its own. Tier 1 models each air space as
    one line (a mirror pair summed), so one line per space is drawn (COMPOUND5: the y-images of the side chamber's line run
    92 mm off it, the passage split by the drivers and plates on the plane; its x-image, the other driver's chamber in
    the next space, stays; two arms fed from one chamber through their own line spaces both stay). An image a driver
    tap lies on (within `tol` m) and no other drawn line passes stays: that driver's path, not a half (6x6.5's
    Drivers 7-9 front, COMPOUND5's Driver 1 rear). Images that start at a driver or a split stay (their own mouth arm)."""
    seen, out = {}, []
    for k, ln in enumerate(lines):
        if not ln.get("dotted") or ln.get("own_driver") or not ln.get("closed_end", True) or \
                ln.get("start_kind", "closed end") != "closed end" or ln.get("mirror_of") is None:
            continue
        src = int(ln["mirror_of"])
        if src not in seen:
            seen[src] = [line_spaces(lines[src], find)]
        sp = line_spaces(ln, find)
        if sp[0] is not None and sp in seen[src]:
            out.append(k)
        elif sp[0] is not None:
            seen[src].append(sp)
    pts = [np.asarray(t["point"], float) for t in (taps or []) if t.get("point") is not None]
    if not out or not pts:
        return out

    def near(k, x):
        return float(np.min(np.linalg.norm(np.asarray(lines[k]["points"], float) - x, axis=1))) <= tol
    drop = list(out)
    changed = True
    while changed:                                       # a tap left with no drawn line: its image stays
        changed = False
        for k in list(drop):
            if any(near(k, x) and not any(near(j, x) for j in range(len(lines)) if j not in drop) for x in pts):
                drop.remove(k)
                changed = True
    return drop


def without_lines(net, drop) -> dict:
    """The network with the lines `drop` left out: the indices that point at lines (mirror_of, "to": "line k")
    renumbered, a line that joined a dropped image now joins that image's line. The taps stay where they are (each
    marks its driver side; mirrored onto the kept line, two drivers' taps would sit on one point)."""
    drop = {int(k) for k in drop}
    lines = list(net.get("lines") or [])
    if not drop:
        return dict(net)
    keep = [k for k in range(len(lines)) if k not in drop]
    root = {}
    for k in range(len(lines)):                          # a dropped line stands for its source
        j = k
        while j in drop and lines[j].get("mirror_of") is not None and int(lines[j]["mirror_of"]) != j:
            j = int(lines[j]["mirror_of"])
        root[k] = j
    new = {old: i for i, old in enumerate(keep)}
    out_lines = []
    for k in keep:
        ln = dict(lines[k])
        for key in ("mirror_of", "arm_of"):              # (a mirror arm's line: B-349)
            if ln.get(key) is not None:
                ln[key] = new.get(root[int(ln[key])])
        to = ln.get("to")
        if isinstance(to, str) and to.startswith("line "):
            try:
                j = root[int(to.split()[1]) - 1]
                ln["to"] = f"line {new[j] + 1}" if j in new else "mouth"
            except (ValueError, KeyError, IndexError):
                pass
        out_lines.append(ln)
    return dict(net, lines=out_lines)


def one_per_space(net, regions, halves: bool = False, kinds: dict | None = None, surfaces: dict | None = None) -> dict:
    """The network as the view draws it: one line per air space (mirror_halves left out) unless `halves`; the whole
    network is kept under "full" (the Paths panel's Mirror halves switch draws it again) and the dropped lines' count
    under "halves". kinds ({space: Tier 1 kind}): the parts of the lines in a space Tier 1 runs as a chamber left
    out (clip_chambers; surfaces: the build's, for the port end a clipped line starts at)."""
    if not net or not net.get("lines"):
        return net
    full = net.get("full") or net
    find = None
    try:
        find = space_finder(regions)
        drop = mirror_halves(full["lines"], find, full.get("taps") or (), _tap_tol(full.get("g")))
    except Exception:                                    # noqa: BLE001 - no spaces to tell: every line drawn
        drop = []
    out = dict(full) if halves else without_lines(full, drop)
    if kinds and find is not None:
        try:
            out = clip_chambers(out, find, regions, kinds, surfaces)
        except Exception:                                # noqa: BLE001 - the lines drawn whole
            pass
    out["full"], out["halves"] = full, len(drop)
    return out


CLIP_SAMPLES = 64                    # points along a line classified by air space (then the edge found by bisection)


def clip_chambers(net, find, regions, kinds: dict, surfaces: dict | None = None) -> dict:
    """The lines without their parts in a space Tier 1 runs as a chamber (VM 11.11, R12: chambers count as 0 m; the
    PHstandard line from the driver chamber's far wall through Port 1 starts at the port's inner end). A line whose
    start (or end) lies in a chamber starts (ends) where it leaves it, at the centre of the surface between the two
    spaces when it passes near it ("start_label" / "end_label": that surface, start_kind "chamber"); a line wholly in
    chambers and the port bores they open by is left out, a driver tap in a chamber too. find: space_finder(regions)."""
    ch = {n for n, k in (kinds or {}).items() if k == "chamber"}
    lines = list(net.get("lines") or [])
    if not ch or not lines:
        return net
    caps = {r["name"]: list(r.get("caps") or []) for r in regions or []}
    surfaces = surfaces or {}
    bores = {n for n, cs in caps.items() if cs and all((surfaces.get(c) or {}).get("role") == "port end" for c in cs)}

    def at(P, arc, x):
        return np.array([np.interp(x, arc, P[:, j]) for j in range(3)])

    def edge(P, arc, x_in, x_out):
        """The arc position between x_in (in a chamber) and x_out (not) where the line leaves the chamber."""
        for _ in range(7):
            xm = 0.5 * (x_in + x_out)
            sp = find(at(P, arc, xm)[None])[0]
            if sp in ch or sp is None:
                x_in = xm
            else:
                x_out = xm
        return x_out

    def cap_between(chamber, other, q):
        cs = [c for c in caps.get(chamber, []) if c in caps.get(other, []) and c in surfaces]
        if not cs:
            return None, None
        c = min(cs, key=lambda n: float(np.linalg.norm(np.asarray(surfaces[n]["centre"], float) - q)))
        cc = np.asarray(surfaces[c]["centre"], float)
        return c, (cc if float(np.linalg.norm(cc - q)) <= 0.10 else None)

    out_lines, drop = [], []
    for k, ln in enumerate(lines):
        P = np.asarray(ln["points"], float)
        if len(P) < 2:
            out_lines.append(ln)
            continue
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        xs = np.linspace(0.0, arc[-1], CLIP_SAMPLES)
        sp = find(np.array([at(P, arc, x) for x in xs]))
        inch = np.array([x in ch for x in sp])
        good = np.array([x is not None and x not in ch for x in sp])
        if not inch.any():
            out_lines.append(ln)
            continue
        if not good.any() or all(x is None or x in ch or x in bores for x in sp):   # wholly in chambers (and the
            drop.append(k)                               # ports they open by: a vented box's port keeps its own
            out_lines.append(ln)                         # line, the pair drawn alike, B-304; B-359 draws the air
            continue                                     # behind a port when it is a line)
        i0 = int(np.argmax(good))
        i1 = len(good) - 1 - int(np.argmax(good[::-1]))
        lead, trail = bool(inch[:i0].any()), bool(inch[i1 + 1:].any())
        if not lead and not trail:                       # a chamber passed on the way: drawn through
            out_lines.append(ln)
            continue
        new = dict(ln)
        x0 = edge(P, arc, xs[i0 - 1], xs[i0]) if lead else 0.0
        x1 = edge(P, arc, xs[i1 + 1], xs[i1]) if trail else arc[-1]
        keep = (arc > x0) & (arc < x1)
        Q = np.vstack([at(P, arc, x0)[None], P[keep], at(P, arc, x1)[None]])
        cw = ln.get("centre")
        if cw is not None and len(cw) == len(P):
            cw = np.asarray(cw, float)
            cw = np.r_[np.interp(x0, arc, cw), cw[keep], np.interp(x1, arc, cw)]
        else:
            cw = None
        if lead:
            c0 = next(x for x in sp[:i0][::-1] if x in ch)
            name, cc = cap_between(c0, sp[i0], Q[0])
            if cc is not None:
                Q = np.vstack([cc[None], Q])
                cw = None if cw is None else np.r_[0.0, cw]
            new["start_label"], new["start_kind"], new["split"] = name or c0, "chamber", None
        if trail:
            c1 = next(x for x in sp[i1 + 1:] if x in ch)
            name, cc = cap_between(c1, sp[i1], Q[-1])
            if cc is not None:
                Q = np.vstack([Q, cc[None]])
                cw = None if cw is None else np.r_[cw, 0.0]
            new["end_label"], new["join"] = name or c1, None
        new["points"], new["length"], new["centre"] = Q, _poly_len(Q), cw
        new["clipped"] = True
        out_lines.append(new)
    out = dict(net, lines=out_lines)
    if drop:
        out = without_lines(out, drop)
    taps = list(net.get("taps") or [])
    if taps:
        tsp = find(np.array([np.asarray(t["point"], float) for t in taps]))
        out["taps"] = [t for t, x in zip(taps, tsp) if x not in ch]
    return out


def middle_paths(step, definition) -> dict:
    """Lines (closed end -> mouth or -> a join), taps, joins and the section of one design (see the module text)."""
    from .definition import build
    d = _reduced(definition)
    b = build(step, d, display=True)
    if b.errors:
        raise ValueError(" ".join(f"{k}: {str(v).rstrip('.')}." for k, v in b.errors.items()))
    roles = d.surface_roles()
    mouths = [n for n in b.surfaces if roles.get(n) == "mouth"]
    groups, outer = port_groups(b)
    mouths += [n for n in outer if n not in mouths]
    regs = [r for r in groups if r["volume"] >= 1e-5 and any(c in mouths for c in r["caps"]) and r.get("mesh")]
    if not regs:
        raise ValueError("no inside air with a mouth")
    real = [x for x in regs if any(c in mouths and c not in outer for c in x["caps"])]   # (a true mouth: the
    big = max(x["volume"] for x in (real or regs))       # section and the size measure are its air's; the air behind
    regs = sorted([x for x in regs if x["volume"] >= 0.05 * big],   # a port joins them, B-359: S218BP's 265 L box)
                  key=lambda x: (not any(x is y for y in real), -x["volume"]))
    outs = []                                            # every inside air with a mouth (B-237: BANDPASS2's side
    for k, x in enumerate(regs):                         # channels each open to their own mouth; the second was left
        try:                                             # out and drawn as a short quick-solve line), each on its own
            outs.append(_region_lines(b, d, mouths, x))  # grid (on one grid their faceted walls hid the extrusion)
        except ValueError:
            if k == 0:
                raise
    return _merged(outs)


def port_groups(b) -> tuple[list, list]:
    """(the inside air as the lines see it, the ports' outer ends): the build's inside regions joined through the
    ports' ends that open into another inside space (a port's bore is the air of the space it leaves, B-359), and
    the port ends that open to the outside (mouths of the lines). A joined region: its names ("names"), caps without
    the ends inside it, summed volume, its regions' closed meshes ("meshes", voxelised on one lattice and joined)."""
    regs = {r["name"]: r for r in b.regions if not r["exterior"]}
    ext = {r["name"] for r in b.regions if r["exterior"]}
    parent = {n: n for n in regs}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    outer, inner = [], set()
    for info in (getattr(b, "ports", None) or {}).values():
        bore = info.get("region")
        if bore not in regs:
            continue
        for end, beyond in zip((info.get("a"), info.get("b")), info.get("joins") or ()):
            if beyond in ext:
                outer.append(end)
            elif beyond in regs:
                inner.add(end)
                parent[root(beyond)] = root(bore)
    out = {}
    for n in regs:
        out.setdefault(root(n), []).append(regs[n])
    groups = []
    for rs in out.values():
        if len(rs) == 1:
            groups.append(rs[0])
            continue
        rs = sorted(rs, key=lambda r: -float(r["volume"]))
        caps = sorted({c for r in rs for c in r["caps"]} - inner)
        bb = np.array([np.reshape(r["bbox"], (2, 3)) for r in rs])
        meshes = [r.get("mesh_closed") or r.get("mesh") for r in rs]
        groups.append(dict(rs[0], name=rs[0]["name"], names=[r["name"] for r in rs], caps=caps,
                           volume=float(sum(float(r["volume"]) for r in rs)),
                           bbox=np.r_[bb[:, 0].min(0), bb[:, 1].max(0)], meshes=[m_ for m_ in meshes if m_],
                           mesh=rs[0].get("mesh"), mesh_closed=None))
    return groups, outer


def _merged(outs) -> dict:
    """The networks of several air spaces with a mouth as one: the largest one's section and planes, every line."""
    if len(outs) == 1:
        return outs[0]
    out = dict(outs[0])
    lines, taps = [], []
    for o in outs:
        n0 = len(lines)
        for ln in o["lines"]:
            ln = dict(ln)
            for key in ("mirror_of", "arm_of"):
                if ln.get(key) is not None:
                    ln[key] = int(ln[key]) + n0
            lines.append(ln)
        taps += list(o["taps"])
    bb = np.array([np.reshape(o["bbox"], (2, 3)) for o in outs])
    out.update(lines=lines, taps=taps, mouths=sorted({m for o in outs for m in o["mouths"]}),
               plates=[x for o in outs for x in o.get("plates", [])],
               mouth_pts=[q for o in outs for q in o["mouth_pts"]], volume=float(sum(o["volume"] for o in outs)),
               bbox=np.r_[bb[:, 0].min(0), bb[:, 1].max(0)])
    return out


def _region_lines(b, d, mouths, r) -> dict:
    """middle_paths for one inside air space with a mouth (r: a display build's region)."""
    from scipy import ndimage
    from .paths_voxel import dijkstra, seeds_on, trace, voxelise, wall, widths
    names = set(r.get("names") or [r["name"]])
    V = float(r["volume"])
    g = max(float(np.clip(V ** (1 / 3) / 90, 0.004, 0.010)), (V / 1.6e6) ** (1 / 3))
    if r.get("meshes"):                                  # spaces joined through a port (B-359): one lattice
        bb = np.reshape(r["bbox"], (2, 3))
        corners = np.vstack([bb[0] - 2 * g, bb[1] + 2 * g])
        grid = None
        for m_ in r["meshes"]:
            gr = voxelise(np.vstack([np.asarray(m_["points"], float), corners]), np.asarray(m_["triangles"]), g)
            if grid is None:
                grid = gr
            else:
                grid.occ |= gr.occ
    else:
        msh = r.get("mesh_closed") or r["mesh"]          # every face: the drawn mesh leaves CAD slits out, open
        grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
    grid.occ &= ~_seams(grid.occ)
    mplate = mouth_plates(grid.occ, grid.lo, g, [b.surfaces[mn] for mn in mouths if mn in r["caps"]])   # a thin
    grid.occ |= mplate                                   # plate across the middle of the mouth: air for the lines,
    plate_boxes = [np.r_[grid.lo + (np.array([x.start for x in sl_]) - 1) * g,      # (for the view: a cell more each
                         grid.lo + (np.array([x.stop for x in sl_]) + 1) * g]       # way, the plate's rounded ends)
                   for sl_ in ndimage.find_objects(ndimage.label(mplate, np.ones((3, 3, 3)))[0])]
    #                                                      defined as a brace or not, drawn solid (B-350, B-354;
    #                                                      before the diaphragms are walls)
    drv_sides, drv_axis, drv_rad = {}, {}, {}
    for dn, bd in b.drivers.items():
        s = b.surfaces[dn]
        P, T = np.asarray(s["mesh"]["points"], float), np.asarray(s["mesh"]["triangles"])
        drv_rad[dn] = float(np.linalg.norm(P - np.asarray(s["centre"], float), axis=1).max()) if len(P) else 0.0
        nrm = np.asarray(s["normal"], float)
        prm = d.get(dn).params
        if prm.get("front_dir") is not None:
            nrm = nrm * (1.0 if nrm @ np.asarray(prm["front_dir"], float) >= 0 else -1.0)
        elif s.get("method") != "faces":
            nrm = nrm * float(prm.get("front_sign", 1) or 1)
        if bd.get("front") in names and bd.get("rear") in names:   # (two spaces joined through a port: B-359)
            c0 = P.mean(0)                               # the diaphragm grown 2 voxels at its rim: the ring of air
            rr = np.linalg.norm(P - c0, axis=1).max()    # between the disc and the cut-out's side would leak
            wall(grid, c0 + (P - c0) * (rr + 2.0 * g) / max(rr, 1e-6), T, front=nrm)
        drv_axis[dn] = nrm / max(np.linalg.norm(nrm), 1e-12)
        for side, sg in (("front", 1.0), ("rear", -1.0)):
            if bd.get(side) in names:
                drv_sides[f"{dn} {side}"] = np.asarray(s["centre"], float) + sg * 2.0 * g * nrm
    from .paths_voxel import Grid
    G3 = grid
    ext_ax = _extrusion_axis(G3.occ)
    braces = None
    if ext_ax is None:                                   # a symmetric 3D design: the braces on its mirror planes are
        dc0 = [np.asarray(b.surfaces[dn]["centre"], float) for dn in b.drivers if dn in b.surfaces]   # air for the
        mc0 = [c_ for mn in mouths for c_, _ in surface_pieces(b.surfaces[mn])]                     # lines (B-237)
        tol0 = max(3 * g, 0.02)
        pl0 = [(a, v) for a, v in _mirror_planes(G3.occ, G3.lo, g)
               if all(min(np.linalg.norm(np.where(np.arange(3) == a, 2 * v - p, p) - q) for q in pts) < tol0
                      for pts in (dc0, mc0) for p in pts)]
        braces = plane_braces(G3.occ, G3.lo, g, pl0) if pl0 else None
        if braces is not None and braces.any():          # (the design stays 3D: its line keeps to the plane by
            G3.occ |= braces                             # the symmetric routing below)

    def mseeds_on(gr):
        out = [seeds_on(gr, np.asarray(b.surfaces[mn]["mesh"]["points"], float),
                        np.asarray(b.surfaces[mn]["mesh"]["triangles"])) for mn in mouths if mn in r["caps"]]
        return np.vstack(out) if out else np.zeros((0, 3), int)
    tried = []                                           # 2.5D: the middle layer, which must reach the mouth (a
    while ext_ax is not None:                            # straight pipe is uniform along its own length too); the
        kmid = G3.occ.shape[ext_ax] // 2                 # next most uniform axis while it does not, else 3D (Ported
        lo = G3.lo.copy()                                # Flared 1: the box's y and x layers miss the port's lip:
        lo[ext_ax] += kmid * g                           # 3D; it stopped with no mouth seeds)
        lay = Grid(np.ascontiguousarray(np.take(G3.occ, [kmid], axis=ext_ax)), lo, g)
        if len(mseeds_on(lay)):
            break
        tried.append(ext_ax)
        ext_ax = _extrusion_axis(G3.occ, skip=tuple(tried))
    if ext_ax is not None:
        grid = lay
        dbf2, W2 = widths(Grid(np.take(G3.occ, kmid, axis=ext_ax), np.delete(lo, ext_ax), g))
        dbf, W = np.expand_dims(dbf2, ext_ax), np.expand_dims(W2, ext_ax)
    else:
        dbf, W = widths(grid)
    planes = _mirror_planes(G3.occ, G3.lo, g)
    dc = [np.asarray(b.surfaces[dn]["centre"], float) for dn in b.drivers if dn in b.surfaces]
    mpieces = [(mn, c_, a_) for mn in mouths for c_, a_ in surface_pieces(b.surfaces[mn])]
    mc = [c_ for _, c_, _ in mpieces]                    # the middle of each opening of each mouth

    def maps(pts, ax, val, tol):
        return all(min(np.linalg.norm(np.where(np.arange(3) == ax, 2 * val - p, p) - q) for q in pts) < tol for p in pts)
    planes = [(a, v) for a, v in planes                  # acoustically symmetric only when the drivers and the mouth
              if maps(dc, a, v, max(3 * g, 0.02)) and maps(mc, a, v, max(3 * g, 0.02))]   # map onto themselves (COMPOUND2:
    mplanes = [(a, v) for a, v in planes if a != ext_ax]                                 # the driver on one side only)
    full = grid                                          # the whole air (images, ends at the mouth, in-air checks)
    mseeds_full = mseeds_on(full)
    Xc = None
    sym3d = bool(mplanes) and ext_ax is None             # (a 2.5D design keeps the whole layer: its drivers sit on
    if sym3d:                                            # other layers; the 6x6.5's middle line stays)
                                                         # symmetric: the lines are routed on the fundamental domain
        Xc = grid.lo + (np.indices(grid.occ.shape).transpose(1, 2, 3, 0) + 0.5) * g   # (one side of every plane,
        dom = grid.occ.copy()                            # the full air's channel widths: a channel centred on a
        for ax, val in mplanes:                          # plane keeps its line on it), then mirrored (the Multi
            dom &= Xc[..., ax] >= val - 0.75 * g         # axis horn: two planes, four lines; the column on the plane in)
        grid = Grid(dom, grid.lo, g)
    mseeds = mseeds_on(grid)
    mseeds_all = mseeds
    if not len(mseeds):
        raise ValueError("the mouth has no air next to it")
    mid = []                                             # the lines end in the middle part of the mouth
    for mn, c_, a_ in mpieces:
        r_ = max(3 * g, 0.08 * np.sqrt(a_))
        X = grid.xyz(mseeds)
        if ext_ax is not None:
            X[:, ext_ax] = c_[ext_ax]
        mid.append(mseeds[np.linalg.norm(X - c_, axis=1) <= r_])
    mid = np.vstack(mid) if mid else mseeds
    mseeds = mid if len(mid) else mseeds
    D, _ = dijkstra(grid, mseeds)
    kc = 25.0 * np.clip(0.06 / np.maximum(W, g), 0.0, 1.0) ** 3   # centred in a narrow channel; straighter across a
    pen = np.where(grid.occ, 1.0 + kc * (1.0 - np.clip(dbf / np.maximum(W, g), 0, 1)) ** 2, 1.0)   # wide space (its
    for ax, val in (mplanes if sym3d else []):           # on a mirror plane where the air allows: it leaves the
        half = max(float(np.max(np.abs(Xc[..., ax][full.occ] - val))), g)   # plane only where a wall makes it (a
        on = _reaches_plane(grid.occ, grid.lo, g, ax, val)                   # gap off the middle, a split). Only in
        pen = np.where(on, pen * (1.0 + 6.0 * ((Xc[..., ax] - val) / half) ** 2), pen)   # a passage across the
        #                                                  plane: a channel beside a divider on it keeps its own
        #                                                  middle (B-374: THAM15's bottom channels ran along the
        #                                                  divider, 70 mm off their middle)
    _, pred = dijkstra(grid, mseeds, pen)                # medial axis forks there: the large model's exit)
    ends = _local_max(D, grid.occ, max(2, int(round(0.05 / g))))
    if DRIVER_LINES and len(mid) < len(mseeds_all):   # a wide mouth's own corners are far from its middle but on
        D_all, _ = dijkstra(grid, mseeds_all)          # the mouth: no dead ends (the short waveguide's lines). Nor
        ends = [(dv, I) for dv, I in ends              # is the air beside the mouth, 4 times nearer to it than to its
                if D_all[tuple(I)] > max(3 * g, 0.25 * dv)]   # middle (B-241: FLH1's 964 mm slot, the strip behind
        #                                                  its lower half drew a 0.48 m line from its corner)
    if sym3d:                                            # symmetric: the closed ends on a mirror plane first (their
        def on_planes(I):                                # line is the middle one: the 6x6.5's middle driver), then
            x = grid.xyz(np.atleast_2d(I))[0]            # the deepest
            return sum(abs(float(x[ax]) - val) <= 1.5 * g for ax, val in mplanes)
        ends = sorted(ends, key=lambda t: (-on_planes(t[1]), -t[0]))
    shape0 = np.array(grid.occ.shape)

    def to_planes(I):
        """sym3d: a point moved straight across the air onto each mirror plane it reaches without a wall, through
        a channel of the same thickness. A closed end whose start a drawn line covers there is a corner of the same
        passage at its full depth, no line of its own (TH2, B-216: the top corner of the sheet-like left channel, 0.28 m above the line on the plane, started
        a second line through the same channel)."""
        J = np.array(I, int)
        for ax, val in (mplanes if sym3d else []):
            kv = int(np.clip(np.ceil((val - 0.75 * g - grid.lo[ax]) / g - 0.5), 0, shape0[ax] - 1))
            if J[ax] <= kv:
                continue
            col = np.repeat(J[None], J[ax] - kv + 1, axis=0)
            col[:, ax] = np.arange(kv, J[ax] + 1)
            w0 = float(W[tuple(J)])
            if grid.occ[tuple(col.T)].all() and np.all(np.abs(W[tuple(col.T)] - w0) <= 0.4 * w0):
                J[ax] = kv                               # (the same sheet: its thickness kept all the way)
        return J

    def mirrored(P, ax, val):
        M = P.copy()
        M[:, ax] = 2 * val - M[:, ax]
        return M

    lines, covered = [], np.zeros(grid.occ.shape, bool)
    shape = np.array(grid.occ.shape)

    def tube(seg):
        """The channel around a line: the air within the channel's local half-width of the line's nearest point,
        reached through the air (a wide channel is covered across, not only near the line)."""
        mask = np.zeros(grid.occ.shape, bool)
        mask[tuple(seg.T)] = True
        Wmax = float(W[tuple(seg.T)].max())
        geo = ndimage.binary_dilation(mask, iterations=max(2, int(round(1.15 * Wmax / g)) + 1), mask=grid.occ)
        dist, ind = ndimage.distance_transform_edt(~mask, return_indices=True)
        return geo & (dist * g <= 1.15 * W[tuple(ind)] + 1.5 * g)

    def alongside(path):
        """The first point (index) where `path` runs alongside a drawn line through the same sheet-like channel, or
        None. The tube covers a channel's half-width (its thin side) only; across a sheet (compound_mixed: the 300 x
        80 mm side channel and the 380 x 100 mm back chamber, the pocket's line 0.11 m off the middle) a second route
        ran beside it to the window, one passage drawn twice. Alongside: the nearest drawn point within 4 half-widths,
        straight across the channel's core (every point of the way in the air, at least half the half-width from the
        walls: not round a wall), both running the same way, for three points in a row, short of the mouth."""
        if not lines or len(path) < 4:
            return None
        Q = np.vstack([ln["points"] for ln in lines])
        TQ = np.vstack([np.gradient(ln["points"], axis=0) if len(ln["points"]) > 1 else np.zeros((1, 3))
                        for ln in lines])
        from scipy.spatial import cKDTree
        X = grid.xyz(path)
        dq, jq = cKDTree(Q).query(X)
        k = max(1, int(round(0.02 / g)))
        TX = X[np.minimum(np.arange(len(X)) + k, len(X) - 1)] - X[np.maximum(np.arange(len(X)) - k, 0)]
        run = 0
        for i, I in enumerate(path):
            Wp = float(W[tuple(I)])
            ok = (D[tuple(I)] > near_mouth and dq[i] <= 4.0 * Wp
                  and float(TX[i] @ TQ[jq[i]]) >= 0.85 * np.linalg.norm(TX[i]) * np.linalg.norm(TQ[jq[i]]))
            if ok:
                n_ = int(np.ceil(dq[i] / (0.5 * g))) + 1
                S = X[i] + (Q[jq[i]] - X[i]) * np.linspace(0, 1, n_)[:, None]
                Js, oks = grid.index(S)
                Js = np.clip(Js, 0, shape - 1)
                ok = bool(np.all(oks) and grid.occ[tuple(Js.T)].all() and np.all(dbf[tuple(Js.T)] >= 0.5 * Wp))
            run = run + 1 if ok else 0
            if run == 3:
                return i - 2
        return None

    def to_mouth(P, offplane):
        """A line that ends in the mouth: its tail bent onto the middle of the mouth (the mouth mark), smoothly over
        END_SPAN times the offset (B-354: a straight ramp over three times it made a kink where it began)."""
        def off(q):
            q = np.array(q, float)
            if ext_ax is not None and not offplane:
                q[ext_ax] = P[-1][ext_ax]
            return q
        c = min((off(q) for q in mc), key=lambda q: np.linalg.norm(q - P[-1]))
        dv = c - P[-1]
        dd = float(np.linalg.norm(dv))
        if dd > 0.25 or dd < 1e-6:
            return P
        se = _poly_len(P) - np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]   # length to the end
        return P + _smooth_ramp(se, min(max(END_SPAN * dd, 0.06), 0.5 * _poly_len(P)))[:, None] * dv

    def add_line(P, seg_W, hit_join, offplane=False, start="closed end", start_join=False):
        if not hit_join and mc:
            P = to_mouth(P, offplane)
        split = None
        if start_join and lines:                         # a split line starts on the line it leaves
            ref = np.vstack([ln["points"] for ln in lines] + [mirrored(ln["points"], ax, val) for ln in lines
                                                              for ax, val in mplanes])
            split = ref[int(np.argmin(np.linalg.norm(ref - P[0], axis=1)))]
            P = np.vstack([split, P])
        L = _poly_len(P)
        join = None
        if hit_join and lines:                           # (to a drawn line or its mirror image, drawn later)
            ref = np.vstack([ln["points"] for ln in lines] + [mirrored(ln["points"], ax, val) for ln in lines
                                                              for ax, val in mplanes])
            join = ref[int(np.argmin(np.linalg.norm(ref - P[-1], axis=1)))]
            P = np.vstack([P, join])
            L = _poly_len(P)
        tol = max(6 * g, 0.6 * seg_W) if start != "driver" else max(3 * g, 0.03)   # a driver line: its own image
        src = next((li for li, o in enumerate(lines) if not o["dotted"] for ax, val in mplanes
                    if np.mean(_dist_to(mirrored(P, ax, val), o["points"]) < tol) >= 0.6), None)
        if src is None:                                  # (a mirror image of a drawn line: drawn below, exactly)
            lines.append(dict(points=P, length=L, start=P[0], join=join, dotted=False, closed_end=start != "split",
                              offplane=offplane, start_kind=start, split=split))

    drv_vox, drv_flip = {}, {}                           # driver sides as voxels of this grid (a layer: projected)
    for key, p in drv_sides.items():
        q = np.array(p, float)
        if ext_ax is not None:
            q[ext_ax] = grid.lo[ext_ax] + 0.5 * g
        flips = []
        for ax, val in (mplanes if sym3d else []):       # a driver on a mirror plane, or its image: in the
            if q[ax] < val:                              # fundamental domain
                q[ax] = 2 * val - q[ax]
                flips.append(ax)
        drv_flip[key] = flips
        for k_ in range(3):
            Iq, ok = grid.index(q)
            if ok and grid.occ[tuple(Iq)]:
                drv_vox[key] = Iq
                break
            for ax, val in mplanes:                      # on the plane's edge of the domain: half a cell in
                q[ax] += 0.5 * g
    drv_geo = {}
    near_mouth = max(0.12, 1.2 * float(np.median(W[tuple(mseeds.T)])))

    def facing(key, q, a_):
        """The driver side faces the mouth: the air ahead of the cone is nearer the mouth by most of the step."""
        a_ = a_ * (1.0 if key.endswith("front") else -1.0)
        if ext_ax is not None:
            a_ = a_.copy()
            a_[ext_ax] = 0.0
            if np.linalg.norm(a_) < 0.5:
                return False
            a_ = a_ / np.linalg.norm(a_)
        if not np.isfinite(D[tuple(q)]):
            return False
        ahead = np.round(q + a_ * min(0.10, 0.5 * float(D[tuple(q)])) / g).astype(int)
        if np.any(ahead < 0) or np.any(ahead >= shape) or not np.isfinite(D[tuple(ahead)]):
            return False
        return (float(D[tuple(q)]) - float(D[tuple(ahead)])) / max(np.linalg.norm((ahead - q) * g), 1e-9) >= 0.7

    def on_wall(key, q, I_end, Wc, zone, o_):
        """The driver side `q` on the wall of the closed end at I_end: in the end's strip, or beside the rim of a
        cone that faces the mouth, about level with the cone and in sight of it. Beside the rim: the corners of
        a wide front cavity under a cone each started a line, the passage drawn twice (the large model's short channel, the user
        26.11). Its way to the mouth runs beside the cone's: it is no deeper than the cone by 0.75 of its offset
        from the cone's axis (the large model 0.57). An end whose way runs across the cone's face is the line's own closed end
        with the cone tapped on it (COMPOUND1 1x21, B-211: the pocket in front of the cone, its top end 0.94, the
        approved line 2.41 m from the end, not 2.16 m from the cone). Either side of the cone that faces the mouth:
        the user's large compound horn has its driver turned, the rear in the short channel (P17, B-239: the short channel's line was split into two
        lines from the corners beside the cone)."""
        if np.all(q - o_ >= 0) and np.all(q - o_ < zone.shape) and zone[tuple(q - o_)]:
            return True
        dn_ = key.rsplit(" ", 1)[0]
        a_ = np.array(drv_axis.get(dn_, np.zeros(3)), float)
        for f_ in drv_flip.get(key, []):
            a_[f_] = -a_[f_]
        v_ = grid.xyz(np.atleast_2d(I_end))[0] - grid.xyz(np.atleast_2d(q))[0]
        if ext_ax is not None:
            v_[ext_ax] = 0.0
        along = abs(float(v_ @ a_))
        lateral = float(np.linalg.norm(v_ - (v_ @ a_) * a_))
        if not (along <= max(Wc, 3 * g)
                and lateral <= drv_rad.get(dn_, 0.0) + max(2 * Wc, 0.05) and facing(key, q, a_)):
            return False
        if float(D[tuple(I_end)]) - float(D[tuple(q)]) > 0.75 * lateral:
            return False
        if key.endswith("rear"):                         # a rear side: only where it opens straight to the mouth
            xq = grid.xyz(np.atleast_2d(q))[0]           # (the large model's short channel, 1.0 times the straight way), not out of a
            st_ = min(float(np.linalg.norm(np.where(np.arange(3) == ext_ax, xq, m_) - xq)) if ext_ax is not None
                      else float(np.linalg.norm(m_ - xq)) for m_ in mc)   # rear chamber whose line winds out (the
            if float(D[tuple(q)]) > 1.3 * st_ + 3 * g:   # stress compound_mini, 3.7 times: its closed end stays)
                return False
        if key not in drv_geo:                           # in sight: along the air about as far as straight
            drv_geo[key] = dijkstra(grid, q[None])[0]
        return bool(drv_geo[key][tuple(I_end)] <= 1.25 * float(np.linalg.norm((I_end - q) * g)) + 3 * g)

    def drv_tap(key):
        """A driver side in the chamber of a drawn line: a line passes through the air reached from the cone without
        a constriction (no channel under half the half-width at the cone). It is a tap on that line, not the start of
        a second line through the same chamber. compound_mixed, the user 26.11: a corner of the sheet 0.25 m below
        Driver 1's cone had the cone in its strip, and a second line ran from the cone through the chamber of the
        pocket's line."""
        if not lines:
            return False
        qk = drv_vox[key]
        lab_, _ = ndimage.label(grid.occ & (W >= 0.5 * float(W[tuple(qk)])), np.ones((3, 3, 3)))
        room = lab_ == lab_[tuple(qk)]
        J_ = np.vstack([np.clip(grid.index(ln_["points"])[0], 0, shape - 1) for ln_ in lines])
        return bool(lab_[tuple(qk)] > 0 and room[tuple(J_.T)].any())

    def smooth_in(P, k):
        """_smooth over k points each way, a point's window narrowed where its mean leaves the channel's core (in a
        wall, or nearer it than a third of the half-width where the route has it): round a thin panel's tip the
        window's mean cut through the tip (the large model's left fold, B-212: a 50 mm straight step across it)."""
        if len(P) < 2 * k + 2:
            return P
        J0, _ = grid.index(P)
        J0 = np.clip(J0, 0, shape - 1)
        floor = np.minimum(dbf[tuple(J0.T)], 0.33 * W[tuple(J0.T)])
        Q = P.copy()
        for i in range(k, len(P) - k):
            for kk in range(k, -1, -1):
                q = P[i - kk:i + kk + 1].mean(0)
                J, ok = grid.index(q)
                J = np.clip(J, 0, shape - 1)
                if kk == 0 or (ok and grid.occ[tuple(J)] and dbf[tuple(J)] >= floor[i] - 1e-12):
                    Q[i] = q
                    break
        return Q

    def _round_ridge(path, near):
        """The path with its points near the ridge (`near`) left out, the two sides joined by the straight way, when
        that way stays in the channel's core (at least half its half-width from the walls). Else the path keeps them
        and the smoothing rounds the corner. The large model's left fold, B-212: the two ways met in the fold's bottom corner
        beside the inner panel's tip, and the 50 mm chord between them crossed the tip."""
        k = np.flatnonzero(near)
        a_, b_ = int(k.min()) - 1, int(k.max()) + 1
        if a_ < 0 or b_ >= len(path):
            return path[~near]
        n_ = int(np.max(np.abs(path[b_] - path[a_]))) * 2 + 2
        S = np.clip(np.round(path[a_] + (path[b_] - path[a_]) * np.linspace(0, 1, n_)[:, None]).astype(int), 0,
                    shape - 1)
        floor = 0.5 * min(float(W[tuple(path[a_])]), float(W[tuple(path[b_])]))
        if grid.occ[tuple(S.T)].all() and np.all(dbf[tuple(S.T)] >= floor):
            return path[~near]
        return path

    def ridge_ways(I0, Wc):
        """A closed end, or a ridge: the far point of a duct with two routes to the mouths (a split's second arm, a
        loop round a block). The air at about 1.2 channel widths from I0 along the air: one piece at a closed end,
        two on a ridge. A ridge: (the first way along pred, the second with the first piece blocked). Wc: the channel's
        half-width; the air is looked at 1.5 channel widths out (past a rounded corner)."""
        R = max(3.0 * Wc, 6 * g)
        rad = int(np.ceil(R / g)) + 5
        lo_i, hi_i = np.maximum(I0 - rad, 0), np.minimum(I0 + rad + 1, shape)
        sl_ = tuple(slice(int(a_), int(b_)) for a_, b_ in zip(lo_i, hi_i))
        sub = Grid(np.ascontiguousarray(grid.occ[sl_]), grid.lo + lo_i * g, g)
        Dl = dijkstra(sub, (I0 - lo_i)[None])[0]
        lab_, n_ = ndimage.label(sub.occ & (Dl >= R) & (Dl < R + 3 * g), np.ones((3, 3, 3)))
        big = [q for q in range(1, n_ + 1) if np.count_nonzero(lab_ == q) >= 3]
        if len(big) < 2:
            return None
        p1 = trace(pred, grid.occ.shape, I0)[::-1]
        on = [int(lab_[tuple(q - lo_i)]) for q in p1 if np.all(q >= lo_i) and np.all(q < hi_i)]
        A = next((x for x in on if x in big), None)
        if A is None:
            return None
        occ2 = grid.occ.copy()
        occ2[tuple((np.argwhere(lab_ == A) + lo_i).T)] = False
        D2, pred2 = dijkstra(Grid(occ2, grid.lo, g), mseeds, pen)
        if not np.isfinite(D2[tuple(I0)]):
            return None
        return p1, trace(pred2, grid.occ.shape, I0)[::-1]

    def end_face(I, Wc, sl, o_, zone):
        """The end face of a channel's closed end at its deepest point I (a mask on the box sl): the air of the layer
        one cell either side of I across the channel's axis, joined to I. The axis: the one along which the way to the
        mouth falls most over the closed end's strip (zone), into the channel. The layer's middle is the line's
        start when the way to the mouth shortens from it by at least END_ALONG of a step along the axis, straight
        through the air over up to two half-widths, with a wall within two cells behind it (B-374: THAM15's 220 x 80
        mm bottom channel; the strip within a half-width of the deepest point held its far corner only, and the line
        started there and ran along the end wall before it turned into the channel). Returns (mask, the step into
        the channel), or (None, None): a box's corner keeps the strip along its end wall (the slot box's chamber:
        towards its port 0.68-0.73 of a step either way)."""
        Jz = np.argwhere(zone) + o_                      # the slope of the way to the mouth over the strip
        gr_ = np.zeros(3)
        for a_ in range(3):
            st_ = np.eye(3, dtype=int)[a_]
            hi_, lo_ = np.minimum(Jz + st_, shape - 1), np.maximum(Jz - st_, 0)
            with np.errstate(invalid="ignore"):          # (a step off the reached air: inf - inf, left out)
                dv = (D[tuple(hi_.T)] - D[tuple(lo_.T)]) / np.maximum((hi_ - lo_)[:, a_], 1)
            dv = dv[np.isfinite(dv)]
            gr_[a_] = float(np.mean(dv)) if len(dv) else 0.0
        if not np.any(gr_):
            return None, None
        a_ = int(np.argmax(np.abs(gr_)))
        e = -np.eye(3, dtype=int)[a_] * int(np.sign(gr_[a_]))   # (the way to the mouth falls along e)
        sh_ = [1, 1, 1]
        sh_[a_] = -1
        k_ = np.arange(grid.occ[sl].shape[a_]).reshape(sh_) + o_[a_] - I[a_]
        lay = grid.occ[sl] & (np.abs(k_) <= 1)
        lb, _ = ndimage.label(lay, np.ones((3, 3, 3)))
        q = lb[tuple(I - o_)]
        if q <= 0:
            return None, None
        m_ = lb == q
        Jm = np.argwhere(m_)
        Ic = Jm[int(np.argmin(np.linalg.norm(Jm - Jm.mean(0), axis=1)))] + o_
        Ic[a_] = I[a_]
        if not inside(Ic) or not grid.occ[tuple(Ic)]:
            return None, None
        if not any(not inside(Ic - k * e) or not grid.occ[tuple(Ic - k * e)] for k in (1, 2)):
            return None, None                            # (no wall behind the middle: no end face)
        kmax = max(3, int(round(2.0 * Wc / g)))
        run = 0
        while run < kmax and inside(Ic + (run + 1) * e) and grid.occ[tuple(Ic + (run + 1) * e)]:
            run += 1
        if run < 3 or not np.isfinite(D[tuple(Ic + run * e)]) or not np.isfinite(D[tuple(Ic)]):
            return None, None
        if (float(D[tuple(Ic)]) - float(D[tuple(Ic + run * e)])) / (run * g) < END_ALONG:
            return None, None
        return m_, e

    def inside(q):
        return bool(np.all(q >= 0) and np.all(q < shape))

    for depth, I in ends:
        if covered[tuple(I)]:
            continue
        p0 = trace(pred, grid.occ.shape, I)[::-1][:max(4, int(0.3 / g))]   # the width of the channel the line runs in
        I0, Wc = I, max(float(np.max(W[tuple(p0.T)])), 2 * g)
        ways = ridge_ways(I, Wc) if lines else None      # (the first line starts at the deepest end: a closed end)
        if ways is not None:                             # a ridge: one line through it, from the split (or a mouth)
            p1, p2 = ways                                # to the mouth or the join, the end nearer the mouth last
            segs = []
            for pw in (p1, p2):
                h_ = np.nonzero(covered[tuple(pw.T)] & (D[tuple(pw.T)] > near_mouth))[0]
                segs.append((pw[:(int(h_[0]) if len(h_) else len(pw) - 1) + 1], len(h_) > 0))
            (s1, j1), (s2, j2) = segs
            if max(_poly_len(grid.xyz(s1)), _poly_len(grid.xyz(s2))) < max(0.2, 3.0 * Wc + 0.05):
                covered |= tube(np.vstack([s2[::-1], s1[1:]]))   # a dead corner of a junction (short both ways): no
                continue                                          # line (a loop's ridge near its split: one way short)
            path = np.vstack([s2[::-1], s1[1:]])
            dI = np.linalg.norm((path - I) * g, axis=1)  # the two ways meet at the ridge, in a corner: the points
            for f_ in (1.5, 1.0, 0.6):                   # round it out (no kink), fewer where the shortcut leaves
                near = dI < max(f_ * Wc, 3 * g)          # the channel (B-212)
                if np.count_nonzero(~near) < 4:
                    break
                p_ = _round_ridge(path, near)
                if len(p_) < len(path):
                    path = p_
                    break
            if (D[tuple(path[-1])] if j1 else 0.0) > (D[tuple(path[0])] if j2 else 0.0):
                path, j1, j2 = path[::-1], j2, j1
            Wl = float(np.median(W[tuple(path.T)]))
            ks = int(np.clip(round(0.5 * Wl / g), 3, 8))
            P = smooth_in(grid.xyz(path), ks)
            if _poly_len(P) >= max(0.10, 1.5 * Wl):
                add_line(P, Wl, j1, start="split", start_join=j2)
            covered |= tube(path)
            continue
        rad = max(2, int(round(0.6 / g)))                # the closed end: the air within one channel half-width of
        sl = tuple(slice(max(0, c - rad), c + rad + 1) for c in I0)   # the deepest point's depth, joined to it (the
        o_ = np.array([s_.start for s_ in sl])           # strip along a wide end wall, the cap of a narrow one); the
        for _ in range(4):                               # start is its widest air nearest its middle; the strip
            zone = grid.occ[sl] & (D[sl] >= depth - Wc)  # grows while the channel it opens into is wider (a corner
            lb, _ = ndimage.label(zone, np.ones((3, 3, 3)))   # of a wide end wall is no closed end of its own)
            zone = lb == lb[tuple(I0 - o_)]
            Wz = float(W[sl][zone].max())
            if Wz <= 1.05 * Wc:
                break
            Wc = Wz
        def pick_in(m_):                                 # the widest air of a mask nearest its middle
            J = np.argwhere(m_)
            dz = dbf[sl][tuple(J.T)]
            J = J[dz >= 0.9 * dz.max()]
            return J[int(np.argmin(np.linalg.norm(J - np.argwhere(m_).mean(0), axis=1)))] + o_
        I_end, I_zone = I, pick_in(zone)
        face, e_in = end_face(I, Wc, sl, o_, zone)
        if face is not None and float(W[tuple(pick_in(face))]) < 0.5 * Wc:   # a tapering tip (COMPLEX_TH's wedge
            face = None                                  # under the diaphragm): the strip's pick, out of the tip
        I = pick_in(face) if face is not None else I_zone
        for _ in range(3 if face is not None else 0):    # (the face's middle on the end wall)
            if not inside(I - e_in) or not grid.occ[tuple(I - e_in)]:
                break
            I = I - e_in
        for ax, val in (mplanes if sym3d else []):       # an end on a mirror plane keeps its start on it (the zone
            if abs(float(grid.xyz(np.atleast_2d(I_end))[0][ax]) - val) <= 1.5 * g:   # is half of the strip here)
                I2 = I.copy()
                I2[ax] = I_end[ax]
                if grid.occ[tuple(I2)]:
                    I = I2
        J_ = to_planes(I)                                # the end's start across the passage's depth from a line
        if lines and not np.array_equal(J_, I) and covered[tuple(J_)]:
            covered[sl] |= zone
            continue
        if grid.occ[tuple(J_)]:                          # the start in the middle of the end wall, on the plane
            I = J_                                       # (B-237: TH2's sheet-like end started at its side wall,
        #                                                  0.28 m off the plane)
        on_end = [q for key, q in drv_vox.items() if on_wall(key, q, I_end, Wc, zone, o_)]   # a driver on the
        #                                                  closed end's wall: the line starts there (the large model's short channel)
        start0 = "closed end"
        if on_end:
            I, start0 = min(on_end, key=lambda q: np.linalg.norm(q - np.argwhere(zone).mean(0) - o_)), "driver"
        path = trace(pred, grid.occ.shape, I)[::-1]      # closed end -> mouth
        if len(path) > 4 and start0 == "closed end" and face is None:   # (a channel's end: its face's middle)
            k0 = min(len(path) - 1, max(3, int(1.5 * Wc / g)))   # from the end wall: straight from a point of the
            v = (path[0] - path[k0]).astype(float)              # line in the channel's middle back to the wall,
            v = v / max(np.linalg.norm(v), 1e-9)                # along the nearest axis when within 25 degrees (the
            #                                                     start square in the middle of the end wall)
            a_ = int(np.argmax(np.abs(v)))
            if abs(v[a_]) >= 0.9:
                v = np.sign(v[a_]) * np.eye(3)[a_]
            head = []
            for t_ in range(1, k0 + int(3 * Wc / g) + 3):
                q_ = np.round(path[k0] + v * t_).astype(int)
                if np.any(q_ < 0) or np.any(q_ >= shape) or not grid.occ[tuple(q_)]:
                    break
                head.append(q_)
            if head:
                path = np.vstack([np.array(head[::-1]), path[k0:]])
        start = start0
        cands = []
        for key, q in drv_vox.items():                   # a chamber behind a driver that opens into a narrower
            if key not in drv_geo:                       # line: the line starts at the driver (ICX)
                drv_geo[key] = dijkstra(grid, q[None])[0]
            dd = drv_geo[key][tuple(path.T)]
            jq = int(np.argmin(dd))
            if jq < 2 or not dd[jq] <= 1.5 * max(float(W[tuple(path[jq])]), 2 * g) + 0.05:
                continue
            ahead = path[jq:jq + max(3, int(0.3 / g))]
            if np.median(W[tuple(path[:jq].T)]) >= 1.5 * np.median(W[tuple(ahead.T)]) and \
                    _poly_len(grid.xyz(path[:jq + 1])) < 0.2 * _poly_len(grid.xyz(path)):   # (the Multi axis horn's
                xq = grid.xyz(np.atleast_2d(q))[0]               # rear chamber: 1.6 x). A closed part of a fifth of
                #                                                  the line or more is the line's own: an offset
                #                                                  driver (TL7: 0.45 of 1.32 m, the user 26.11)
                off = sum(abs(float(xq[ax]) - val) for ax, val in mplanes)
                cands.append((round(off / g), jq, key, q))
        if cands:                                        # several drivers: the one on the mirror planes (the
            off, jq, key, q = min(cands, key=lambda c: (c[0], c[1]))   # 6x6.5's middle driver), its own route
            path = trace(pred, grid.occ.shape, q)[::-1] if off == 0 and sym3d else path[jq:]
            start = "driver"
        if start0 == "driver" and drv_tap(next(k_ for k_, q_ in drv_vox.items() if np.array_equal(q_, I))):
            covered |= tube(path)                        # the driver is a tap on the line through its chamber
            continue
        if (start == "driver" or face is not None and start == "closed end") and len(path) > 4:   # from the driver
            k0 = min(len(path) - 1, max(3, int(1.5 * Wc / g)))   # (or the end face's middle) straight to the
            #                                                      channel's middle (no curl where a symmetric
            #                                                      chamber has two ways, no voxel step out of a wedge)
            n_ = int(np.max(np.abs(path[k0] - path[0]))) + 1
            st_ = np.round(path[0] + (path[k0] - path[0]) * np.linspace(0, 1, n_ + 1)[:, None]).astype(int)
            if grid.occ[tuple(st_.T)].all():
                path = np.vstack([st_[:-1], path[k0:]])
        hit =np.nonzero(covered[tuple(path.T)] & (D[tuple(path.T)] > near_mouth))[0]   # (lines meeting at the mouth
        k_al = alongside(path)                                                          # both reach it)
        if k_al is not None and (not len(hit) or k_al < hit[0]):
            hit = np.r_[k_al, hit[hit > k_al]]           # alongside a drawn line in a sheet: it joins there
        seg = path[:(int(hit[0]) if len(hit) else len(path) - 1) + 1]
        Wl = float(np.median(W[tuple(seg.T)])) if len(seg) else g
        ks = int(np.clip(round(0.5 * Wl / g), 3, 8))   # smoothing over about one channel half-width (voxel steps)
        P = smooth_in(grid.xyz(seg), ks)
        if lines and _poly_len(P) < max(0.10, 1.5 * Wl, 0.25 if len(hit) and start != "driver" else 0.0):
            covered |= tube(seg)
            continue                                     # a corner or a bump of the wall, not a branch (a joining
                                                         # stub under 0.25 m: a dead corner of a junction; a driver's
                                                         # own feed is no corner: compound_mixed's Driver 2 rear)
        if len(hit) and lines:                           # the join: along the air to the nearest drawn line (or its
            ref = np.vstack([ln["points"] for ln in lines] + [mirrored(ln["points"], ax, val) for ln in lines
                                                              for ax, val in mplanes])    # mirror image), not across
            Xp = grid.xyz(path[int(hit[0]):])                                             # a wall
            dref = _dist_to(Xp, ref)
            k_ = int(np.argmax(dref < 3 * g)) if np.any(dref < 3 * g) else 0
            if k_ and k_al != int(hit[0]):               # (alongside: it joins straight across the sheet)
                P = smooth_in(grid.xyz(path[:int(hit[0]) + k_ + 1]), ks)
        add_line(P, Wl, len(hit) > 0, start=start)
        covered |= tube(path[:(int(hit[0]) if len(hit) else len(path) - 1) + 1] if start == "closed end" else seg)
    if DRIVER_LINES and lines:                           # rule B (2026-11-06): a driver side that faces the
        def off_plane(key):                              # (the driver sides nearest the mirror planes first: their
            x = grid.xyz(np.atleast_2d(drv_vox[key]))[0]  # line is the middle one, the others tap it. The 6x6.5:
            return round(sum(abs(float(x[a_]) - v_) for a_, v_ in mplanes if a_ != ext_ax) / (3 * g)) \
                if PLANE_DRIVERS_FIRST else 0                                                               # one line
        for key in sorted(drv_vox, key=lambda k_: (off_plane(k_), k_)):   # in the middle, not two from its sides)
            q = drv_vox[key]                             # mouth across its space, which no line comes near (the
            #                                              compound horn's front cavity), starts a line of its own
            if key not in drv_geo:
                drv_geo[key] = dijkstra(grid, q[None])[0]
            dq = drv_geo[key]
            if not covered.any() or not np.isfinite(D[tuple(q)]):
                continue
            d_line = np.inf                              # along the air to the nearest point of a drawn line (its
            for ln_ in lines:                            # channel's tube is as wide as a wide space: no measure)
                Jl, okl = grid.index(ln_["points"])
                vals = np.where(okl, dq[tuple(np.clip(Jl, 0, np.array(grid.occ.shape) - 1).T)], np.inf)
                d_line = min(d_line, float(np.min(vals)))
            dn_, sg_ = key.rsplit(" ", 1)
            ax_ = drv_axis.get(dn_)
            if ax_ is None:
                continue
            ax_ = ax_ * (1.0 if sg_ == "front" else -1.0)
            ax_ = ax_.copy()
            for a_ in drv_flip.get(key, []):
                ax_[a_] = -ax_[a_]
            if ext_ax is not None:                       # a layer: the axis in its plane
                ax_[ext_ax] = 0.0
                if np.linalg.norm(ax_) < 0.5:
                    continue
                ax_ /= np.linalg.norm(ax_)
            ahead = np.round(q + ax_ * min(0.10, 0.5 * float(D[tuple(q)])) / g).astype(int)
            if np.any(ahead < 0) or np.any(ahead >= np.array(grid.occ.shape)) or not grid.occ[tuple(ahead)]:
                continue
            n_ = int(np.max(np.abs(ahead - q))) + 1          # the straight way ahead stays in the air (not into
            st_ = np.round(q + (ahead - q) * np.linspace(0, 1, n_ + 1)[:, None]).astype(int)   # another channel)
            if not grid.occ[tuple(st_.T)].all():
                continue
            gain = (float(D[tuple(q)]) - float(D[tuple(ahead)])) / max(np.linalg.norm((ahead - q) * g), 1e-9)
            if d_line < max(0.05, FED_SHARE * float(D[tuple(q)])) or gain < 0.7:
                continue                                 # a line passes the cone, or the cone does not face the mouth
            path = trace(pred, grid.occ.shape, q)[::-1]
            Xp, tol_ = grid.xyz(path), max(3 * g, 0.03)  # joins where it meets a drawn line (a wide space's channel
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Xp, axis=0), axis=1))]   # tube holds the cone); a drawn
            near_ = (_dist_to(Xp, np.vstack([ln_["points"] for ln_ in lines])) < tol_) & (arc >= d_line - 2 * tol_)
            img = [mirrored(ln_["points"], a_, v_) for ln_ in lines for a_, v_ in mplanes]   # line is d_line away
            if img:                                      # along the air: nearer is across the diaphragm (the same
                near_ |= _dist_to(Xp, np.vstack(img)) < tol_   # driver's rear line 26 mm behind the cone, compound_mixed)
            hit = np.nonzero(near_ & (D[tuple(path.T)] > near_mouth))[0]
            seg = path[:(int(hit[0]) if len(hit) else len(path) - 1) + 1]
            Wl = float(np.median(W[tuple(seg.T)])) if len(seg) else g
            P = smooth_in(grid.xyz(seg), int(np.clip(round(0.5 * Wl / g), 3, 8)))
            if _poly_len(P) >= 0.05:
                n0 = len(lines)
                add_line(P, Wl, len(hit) > 0, start="driver")
                for ln_ in lines[n0:]:
                    ln_["own_driver"] = True             # a driver line of this rule (mirrored per driver)
                covered |= tube(seg)
    if not lines:
        raise ValueError("no closed end found")
    if ext_ax is not None:                               # air of the layer that reaches the mouth only off the plane
        lab, n = ndimage.label(grid.occ & ~np.isfinite(D))   # (the short channels of the large model and COMPOUND1): its line by a 3D route
        sizes = np.bincount(lab.ravel())
        big = [q for q in range(1, n + 1) if sizes[q] >= 0.02 * grid.occ.sum()]
        if big:
            dbf3, W3 = widths(G3)
            pen3 = np.where(G3.occ, 1.0 + 25.0 * np.clip(0.06 / np.maximum(W3, g), 0.0, 1.0) ** 2
                            * (1.0 - np.clip(dbf3 / np.maximum(W3, g), 0, 1)) ** 2, 1.0)
            zc = (np.arange(G3.occ.shape[ext_ax]) + 0.5) / G3.occ.shape[ext_ax] * 2 - 1
            sh = [1, 1, 1]
            sh[ext_ax] = -1
            pen3 = pen3 * (1.0 + 6.0 * zc.reshape(sh) ** 2)  # keep to the middle plane where the air allows
            m3 = mseeds_on(G3)
            D3, _ = dijkstra(G3, m3)
            _, pred3 = dijkstra(G3, m3, pen3)
            cov_l = covered.any(axis=ext_ax)
            for q in big:
                Iq = np.argwhere(lab == q)
                Iq[:, ext_ax] = kmid
                dq = D3[tuple(Iq.T)]
                if not np.isfinite(dq).any():
                    continue
                I = Iq[int(np.nanargmax(np.where(np.isfinite(dq), dq, -1)))]
                path = trace(pred3, G3.occ.shape, I)[::-1]
                pj = np.delete(path, ext_ax, axis=1)
                hit = np.nonzero(cov_l[tuple(pj.T)] & (np.arange(len(path)) > 3))[0]
                seg = path[:(int(hit[0]) if len(hit) else len(path) - 1) + 1]
                P = _smooth(G3.xyz(seg))
                if _poly_len(P) >= 0.1:
                    add_line(P, float(np.median(W3[tuple(seg.T)])), len(hit) > 0, offplane=True)
    fb, pot, pgrid = None, None, grid
    if FLOW_CENTRE:                                      # the lines on the flow centre (the user 7.12)
        st_ = []
        for ln in lines:
            if ln.get("offplane") or ln.get("start_kind") not in ("closed end", "driver"):
                continue
            Is, oks = grid.index(np.asarray(ln["points"][0], float))
            Is = np.clip(Is, 0, shape - 1)
            if not grid.occ[tuple(Is)]:
                near = np.argwhere(grid.occ[tuple(slice(max(0, c - 2), c + 3) for c in Is)])
                if not len(near):
                    continue
                Is = near[np.argmin(np.linalg.norm(near - 2, axis=1))] + np.maximum(Is - 2, 0)
            st_.append(Is)
        pg0 = full if sym3d else grid                    # a symmetric design: the whole air, the starts mirrored (a
        if sym3d and st_:                                # slab across a mirror plane whole: its centre on the plane)
            from itertools import combinations as _cb
            X0 = grid.xyz(np.array(st_))
            for k_ in range(1, len(mplanes) + 1):
                for sub_ in _cb(mplanes, k_):
                    Xm = X0.copy()
                    for ax, val in sub_:
                        Xm[:, ax] = 2 * val - Xm[:, ax]
                    Jm, okm = pg0.index(Xm)
                    Jm = Jm[okm]
                    st_ += [J_ for J_ in Jm if pg0.occ[tuple(J_)]]
        if st_:                                          # each start a zone across its channel, as Tier 1's closed
            from scipy import ndimage as _nd             # end (a point start's potential fans out: a big space's
            zone = np.zeros(pg0.occ.shape, bool)         # slabs one piece, PX2x8)
            for Is in st_:
                one = np.zeros(pg0.occ.shape, bool)
                one[tuple(Is)] = True
                rz = max(1, int(round(0.5 * float(W[tuple(Is)]) / g)))
                zone |= _nd.binary_dilation(one, np.ones((3, 3, 3)), iterations=rz, mask=pg0.occ) | one
            st_ = list(np.argwhere(zone))
        pot = _flow_potential(pg0, np.array(st_), mseeds_full if sym3d else mseeds_all, g) if st_ else None
        fb = _flow_bands(pot[0], pot[1], pot[2].g) if pot is not None else None
        pgrid = pot[2] if pot is not None else grid
        if _DEBUG is not None:
            _DEBUG.append(dict(pot=pot, fb=fb, grid=grid, starts=np.array(st_)))
        if fb is not None:
            pins = list(mplanes)                         # (2.5D too: the planes across its layer)
            PB = braces & grid.occ if braces is not None and ext_ax is None else None      # (the spine plates: B-237)
            labs = []                                    # the slabs each line passes (a slab two lines pass: their
            for ln in lines:                             # flows merge there)
                Jl, okl = pgrid.index(np.asarray(ln["points"], float))
                L_l = fb[0][tuple(np.clip(Jl, 0, np.array(fb[0].shape) - 1).T)][okl]
                labs.append(set(L_l[L_l >= 0].tolist()))
            for li, ln in enumerate(lines):
                if ln.get("offplane"):
                    continue
                shared = frozenset(set().union(*[x for lj, x in enumerate(labs) if lj != li]) & labs[li]) \
                    if len(lines) > 1 else frozenset()
                Q, cw, share = flow_centred(ln["points"], grid, fb, dbf, W, pins, fgrid=pgrid, soft=PB,
                                            shared=shared)
                if _DEBUG is not None:
                    ln["route"] = ln["points"]
                if share <= 0.0:                         # the route kept whole: its own points
                    Q, cw = np.asarray(ln["points"], float), np.zeros(len(ln["points"]))
                Q = np.array(Q, float)
                for ax, val in pins:                     # on a mirror plane: the route's cells either side of a
                    z_ = Q[:, ax]                        # plane between two cell centres smoothed along the line, no
                    Q[:, ax] = np.where(np.abs(z_ - val) <= 1.05 * g, _box(z_, 3), z_)   # step (FT30: a 9 mm jog
                #                                          across z = 305 mm at its start)
                ln["points"], ln["length"] = Q, _poly_len(Q)
                ln["centre"], ln["centre_share"] = np.round(np.asarray(cw, float), 3), share   # (the view keeps
                #                                                  these points where they are: viewer.centred)
            for ln in lines:                             # a join on the line it joins, as that line now runs
                if ln.get("join") is None or ln.get("offplane"):
                    continue
                ref = [o["points"] for o in lines if o is not ln] + [mirrored(o["points"], ax, val) for o in lines
                                                                     for ax, val in mplanes]
                ref = np.vstack(ref)
                P_ = ln["points"]
                if float(np.min(np.linalg.norm(ref - np.asarray(ln["join"], float), axis=1))) <= 1e-6:
                    continue                             # (the line it joins runs as it did)
                j_ = ref[int(np.argmin(np.linalg.norm(ref - P_[-1], axis=1)))]
                dv = j_ - P_[-1]
                if np.linalg.norm(dv) > 1e-9:
                    se = _poly_len(P_) - np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]
                    ramp = _smooth_ramp(se, min(max(END_SPAN * float(np.linalg.norm(dv)), 0.05), 0.5 * _poly_len(P_)))
                    ln["points"] = P_ + ramp[:, None] * dv
                    ln["length"] = _poly_len(ln["points"])
                ln["join"] = j_
    mouth_xyz = full.xyz(mseeds_full)
    pts0 = np.vstack([ln["points"] for ln in lines])
    view = ext_ax if ext_ax is not None else int(np.argmin(np.ptp(pts0, axis=0) / np.maximum(
        np.ptp(np.reshape(r["bbox"], (2, 3)), axis=0), 1e-6)))
    from itertools import combinations
    subsets = [c for k in range(1, len(mplanes) + 1) for c in combinations(mplanes, k)]
    eplanes = [(a, v) for a, v in planes if ext_ax is not None and a == ext_ax]   # the extrusion's mirror plane:
    esubsets = [c for k in range(1, len(planes) + 1) for c in combinations(mplanes + eplanes, k)   # an off-plane
                if any(a == ext_ax for a, _ in c)] if eplanes else []    # route's image across it (PHstandard's
    cands = []                                                           # Port 2: VM 11.11, R12), dotted
    for li, ln in [(i, x) for i, x in enumerate(lines) if not x["dotted"]]:   # each line's images across every plane
        for sub in subsets + (esubsets if ln.get("offplane") else []):       # and every pair of planes (the other
            M = ln["points"]                                                 # halves, routed by symmetry)
            for ax, val in sub:
                M = mirrored(M, ax, val)
            end_ok = (np.min(np.linalg.norm(mouth_xyz - M[-1], axis=1)) < 4 * g if ln["join"] is None else
                      any(np.min(np.linalg.norm(o["points"] - M[-1], axis=1)) < 4 * g for o in lines if o is not ln))
            if not end_ok and ln.get("own_driver") and ln["join"] is not None:   # a driver line's join
                end_ok = any(np.min(np.linalg.norm(mirrored(o["points"], a_, v_) - M[-1], axis=1)) < 4 * g   # on an
                             for o in lines if o is not ln for a_, v_ in mplanes)                  # image, drawn below
            if ln.get("offplane"):                       # an off-plane route: in the whole 3D air
                Jm, okm = G3.index(M)
                in_air = np.mean(okm & G3.occ[tuple(np.clip(Jm, 0, np.array(G3.occ.shape) - 1).T)]) >= 0.98
            else:
                Jm, okm = full.index(M if ext_ax is None else np.where(np.arange(3) == ext_ax,
                                                                        full.lo[ext_ax] + 0.5 * g, M))
                in_air = np.mean(okm & full.occ[tuple(np.clip(Jm, 0, np.array(full.occ.shape) - 1).T)]) >= (
                    0.98 if not ln.get("own_driver") else 0.9)   # a driver line's start touches its diaphragm
            if not end_ok or not in_air or np.mean(_dist_to(M, ln["points"]) < 6 * g) >= 0.9 or any(
                    o is not ln and np.mean(_dist_to(M, o["points"]) < max(6 * g, 0.03)) >= 0.9 for o in lines):
                continue                                 # on the plane itself, or its image is drawn (the pockets)
            join = None
            if ln["join"] is not None:
                join = np.atleast_2d(ln["join"])
                for ax, val in sub:
                    join = mirrored(join, ax, val)
                join = join[0]
            closed = ln.get("start_kind", "closed end") == "closed end" and not ln.get("offplane") and \
                all(a_ != ext_ax for a_, _ in sub)       # (an image of a driver's line or across the extrusion: drawn)
            arm = _mirror_arm(M, ln, max(6 * g, 0.03)) if MIRROR_ARMS and closed else None
            if arm is not None:                          # a closed end on the plane: its image is the line's other
                A, sp = arm                              # arm (B-287: a horn to both openings of its mouth)
                cw_ = ln.get("centre")
                cands.append(dict(points=A, length=_poly_len(A), start=A[0], dotted=False, closed_end=False,
                                  centre=None if cw_ is None else np.r_[0.0, np.asarray(cw_)[-(len(A) - 1):]],
                                  offplane=ln.get("offplane", False), join=join, mirror_of=None,
                                  start_kind="split", split=sp, planes=[int(ax) for ax, _ in sub], own_driver=False,
                                  arm_of=li))           # drawn as its line's mirror image (B-349)
                continue
            cands.append(dict(points=M, length=ln["length"], start=M[0], dotted=True, closed_end=ln["closed_end"],
                              centre=ln.get("centre"),
                              offplane=ln.get("offplane", False), join=join, mirror_of=li,
                              start_kind=ln.get("start_kind", "closed end"), planes=[int(ax) for ax, _ in sub],
                              own_driver=bool(ln.get("own_driver"))))
    drv_c = [c for c in cands if c.get("own_driver")]   # a driver line's image: the other driver's
    lines.extend(_cover(lines, [c for c in cands if not c.get("own_driver")], max(6 * g, 0.03)))
    for c in drv_c:                                      # own line, drawn even where other lines run near it
        if not any(np.mean(_dist_to(c["points"], o["points"]) < max(3 * g, 0.03)) >= 0.9 for o in lines):
            lines.append(c)
    grid = G3                                            # taps: along the air in 3D (the potential on pgrid)
    from .paths_voxel import dijkstra as _dj
    taps = []

    def on_layer(x):                                     # 2.5D: the lines lie in the middle layer; a driver on
        x = np.array(x, float)                           # another layer is measured from its place on it (B-045:
        if ext_ax is not None:                           # the 6x6.5's Drivers 1, 3, 7, 9 rear, 0.2 m off it, ended
            x[ext_ax] = lay.lo[ext_ax] + 0.5 * g         # 0.26-0.27 m from the lines through the air and had no tap)
        return x
    def to_dom(X):                                       # points of the lines' grid (a layer, a symmetric half)
        X = np.array(np.atleast_2d(X), float)
        if ext_ax is not None:
            X[:, ext_ax] = pgrid.lo[ext_ax] + 0.5 * g
        for ax, val in (mplanes if sym3d else []):
            m_ = X[:, ax] < val
            X[m_, ax] = 2 * val - X[m_, ax]
        return X

    def field_at(F, X, miss):
        J, ok = pgrid.index(to_dom(X))
        return np.where(ok, F[tuple(np.clip(J, 0, np.array(pgrid.occ.shape) - 1).T)], miss)

    def flow_tap(xs, near):
        """The tap of a driver side at xs (m): the point of a line on the side's own slab of equal potential (the
        line passes the slab the side lies on: where it joins the flow), the nearest such point; else the point of
        the line through `near` (its nearest point along the air) at the side's potential, the one nearest `near`
        along that line (a side in a pocket joins where the pocket opens). Else `near`."""
        lq = int(field_at(fb[0], xs, -1)[0])
        cands = []
        for ln_ in lines:
            if ln_.get("offplane"):
                continue
            P_ = np.asarray(ln_["points"], float)
            if lq >= 0:
                hit_ = np.flatnonzero(field_at(fb[0], P_, -1) == lq)
                cands += [P_[j] for j in hit_]
        if cands:
            C_ = np.array(cands)
            return C_[int(np.argmin(np.linalg.norm(C_ - xs, axis=1)))]
        fq = float(field_at(pot[0], xs, np.nan)[0])
        own = next((ln_ for ln_ in lines if np.any(np.all(np.asarray(ln_["points"], float) == near, axis=1))), None)
        if not np.isfinite(fq) or own is None or own.get("offplane"):
            return near
        P_ = np.asarray(own["points"], float)
        f_ = field_at(pot[0], P_, np.nan)
        step = float(np.max(np.diff(fb[2][1:-1]))) if len(fb[2]) > 3 else 0.05
        ok_ = np.isfinite(f_) & (np.abs(f_ - fq) <= step)
        if not ok_.any():
            return near
        j0 = int(np.argmin(np.linalg.norm(P_ - near, axis=1)))
        js = np.flatnonzero(ok_)
        return P_[js[int(np.argmin(np.abs(js - j0)))]]

    for key, p in drv_sides.items():                     # the nearest line point along the air (not through a wall)
        p = on_layer(p)
        Ip, ok = grid.index(p)
        if not ok or not grid.occ[tuple(Ip)]:            # in a cut-out or a thin gap: farther out on its side
            dn_, sg_ = key.rsplit(" ", 1)
            q0 = on_layer(b.surfaces[dn_]["centre"])
            v_ = (np.asarray(p, float) - q0) / max(np.linalg.norm(np.asarray(p, float) - q0), 1e-9)
            for k_ in (1.0, 1.5, 2.5, 3, 4, 5, 6, 8, 10, 12):   # (nearest first: a thin channel in front)
                Ip, ok = grid.index(q0 + k_ * g * v_)
                if ok and grid.occ[tuple(Ip)]:
                    break
            else:
                continue
        dd_ = _dj(grid, Ip[None])[0]
        best = None
        for ln in lines:
            Jl, okl = grid.index(ln["points"])
            vals = np.where(okl, dd_[tuple(np.clip(Jl, 0, np.array(grid.occ.shape) - 1).T)], np.inf)
            j = int(np.argmin(vals))
            if np.isfinite(vals[j]) and (best is None or vals[j] < best[0]):
                best = (float(vals[j]), ln["points"][j])
        if best is not None and fb is not None:          # where the side joins the flow: the line's point on the
            best = (best[0], flow_tap(grid.xyz(Ip), best[1]))   # side's slab of equal potential (Tier 1's tap)
        if best is not None and (best[0] < TAP_REACH or FED_TAPS):
            taps.append(dict(label=key, point=best[1]))  # (B-338: Type C v2's rear line runs 0.26 m off the cone.
            #                                              B-350: Lonely TH18's rear 0.31 m off the line; rule B had
            #                                              not marked it fed)
    pts = np.vstack([ln["points"] for ln in lines])
    at = float(lo[view] + 0.5 * g) if ext_ax is not None else float(np.median(pts[:, view]))
    kk = int(np.clip(np.floor((at - G3.lo[view]) / g), 0, G3.occ.shape[view] - 1))
    sec = np.take(G3.occ & ~mplate, kk, axis=view)
    mouth_pts = list(mc)
    return dict(lines=lines, taps=taps, view=view, section=sec, lo=G3.lo, g=g, at=at, mouths=mouths,
                mouth_pts=mouth_pts, planes=planes, extruded=ext_ax, volume=V, bbox=np.asarray(r["bbox"], float),
                plates=plate_boxes)
