"""Figures for About SolidWaves: clean diagrams for print, written to packaging/guides/about/images/.

Run:  python packaging/guides/about/make_figures.py packaging/guides/about/images packaging/guides/user_guide/images
The second folder holds the User Guide screenshots this script crops or copies."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, FancyArrowPatch
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from PIL import Image

OUT = Path(sys.argv[1])
UG = Path(sys.argv[2])
INK, MUTED, RULE, ACC = "#1d2126", "#5b6470", "#c9d0d8", "#2b6cb0"
ACC_L = "#e3edf8"
ORANGE, ORANGE_L = "#d0661f", "#fbe9dc"
GREEN, GREEN_L = "#1f8a5b", "#e1f3ea"
GREY_L = "#f2f4f6"
WOOD = "#c9b79c"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
DPI = 220


def box(ax, x, y, w, h, fc, ec, lw=1.2, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, a, b, color=MUTED, lw=1.3, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


# ---- Figure: the tiers ------------------------------------------------------------------------------------------
def tiers():
    fig, ax = plt.subplots(figsize=(9.4, 3.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    cols = [(0.1, 1.8, "Signal chain\nand amplifier", "Crossover, DSP,\ndrive voltage"),
            (2.2, 1.8, "Driver", "Electrical and\nmechanical model"),
            (4.3, 4.4, "Air inside the cabinet", None),
            (9.0, 1.9, "Radiation\noutside", "Pistons and\nmirror sources")]
    for x, w, title, sub in cols:
        inside = sub is None
        box(ax, x, 0.45, w, 3.3, ACC_L if inside else GREY_L, ACC if inside else RULE, lw=1.4 if inside else 1.0)
        ax.text(x + w / 2, 3.4, title, ha="center", va="center", fontsize=10.5, weight="bold",
                color=ACC if inside else INK, linespacing=1.2)
        if sub:
            ax.text(x + w / 2, 2.1, sub, ha="center", va="center", fontsize=9, color=MUTED, linespacing=1.4)
            ax.text(x + w / 2, 0.8, "the same in\nevery tier", ha="center", va="center", fontsize=8.3,
                    color=MUTED, style="italic", linespacing=1.3)
    rows = [("Tier 0", "Textbook formulas.\nNo mesh and no solve.", GREY_L, RULE),
            ("Tier 1", "1D network of chambers and lines,\nmeasured from the CAD air.", "#ffffff", ACC),
            ("Tier 2", "3D FEM of the air,\ncoupled to the same network.", "#ffffff", ACC)]
    for i, (t, d, fc, ec) in enumerate(rows):
        y = 2.45 - i * 0.92
        box(ax, 4.5, y, 4.0, 0.78, fc, ec, lw=1.0, r=0.04)
        ax.text(4.65, y + 0.39, t, ha="left", va="center", fontsize=9.8, weight="bold", color=ACC if i else MUTED)
        ax.text(5.5, y + 0.39, d, ha="left", va="center", fontsize=8.6, color=INK, linespacing=1.3)
    for xa, xb in ((1.9, 2.2), (4.0, 4.3), (8.7, 9.0)):
        arrow(ax, (xa, 2.1), (xb, 2.1), color=MUTED)
    ax.text(10.9, 0.12, "Ear: the sum of all sources", ha="right", va="bottom", fontsize=8.3, color=MUTED)
    fig.savefig(OUT / "tiers.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---- Figure: air spaces of a 4th-order bandpass ----------------------------------------------------------------
def air_spaces():
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.set_xlim(-0.16, 1.22)
    ax.set_ylim(-0.10, 0.66)
    ax.set_aspect("equal")
    ax.axis("off")
    t = 0.03
    W, H = 0.7, 0.56
    ax.add_patch(Rectangle((-0.16, -0.10), 1.38, 0.76, fc="#fbfcfd", ec="none"))
    ax.add_patch(Rectangle((0, 0), W, H, fc=WOOD, ec="#8a7a62", lw=1.0))
    # Air 1: rear chamber, left. Divider at x = 0.30. Air 2: front chamber, right.
    ax.add_patch(Rectangle((t, t), 0.27 - t, H - 2 * t, fc=GREEN_L, ec="none"))
    ax.add_patch(Rectangle((0.30, t), W - 0.30 - t, H - 2 * t, fc=ACC_L, ec="none"))
    # port tube through the top panel of Air 2
    px, pw, pl = 0.47, 0.07, 0.20
    ax.add_patch(Rectangle((px - 0.012, H - t - pl + 0.0), pw + 0.024, pl + t, fc=WOOD, ec="#8a7a62", lw=0.8))
    ax.add_patch(Rectangle((px, H - t - pl), pw, pl + t, fc=ORANGE_L, ec="none"))
    # driver on the divider: a cone and a motor
    dy0, dy1 = 0.15, 0.41
    ax.plot([0.30, 0.30], [dy0, dy1], color="#c0392b", lw=3.2, solid_capstyle="butt")
    ax.add_patch(Polygon([[0.30, dy0], [0.30, dy1], [0.24, 0.32], [0.24, 0.24]], closed=True, fc="#e8c4c0",
                         ec="#c0392b", lw=0.8))
    ax.add_patch(Rectangle((0.185, 0.245), 0.055, 0.07, fc="#9aa3ad", ec="#5b6470", lw=0.8))
    # port ends
    for y, lab in ((H - t - pl, "Port 1 end A"), (H, "Port 1 end B")):
        ax.plot([px, px + pw], [y, y], color=ACC, lw=3.0, solid_capstyle="butt")
        ax.annotate(lab, (px + pw, y), (0.80, y + (0.05 if y >= H else -0.03)), fontsize=8.6, color=ACC,
                    va="center", arrowprops=dict(arrowstyle="-", color=ACC, lw=0.8))
    ax.annotate("Driver 1: front in Air 2,\nrear in Air 1", (0.30, dy0 + 0.02), (0.80, 0.12), fontsize=8.6,
                color="#c0392b", va="center", arrowprops=dict(arrowstyle="-", color="#c0392b", lw=0.8))
    ax.annotate("Motor: its volume is\ntaken from Air 1", (0.212, 0.245), (-0.15, -0.06), fontsize=8.0,
                color=MUTED, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.text(0.13, 0.47, "Air 1\nchamber", ha="center", fontsize=9.5, weight="bold", color=GREEN)
    ax.text(0.40, 0.07, "Air 2\nchamber", ha="center", fontsize=9.5, weight="bold", color=ACC)
    ax.text(px + pw / 2, H - t - pl / 2 - 0.015, "Air 3\nport", ha="center", va="center", fontsize=8.0,
            weight="bold", color=ORANGE)
    ax.text(-0.13, 0.60, "Exterior", ha="left", fontsize=10, color=MUTED, style="italic")
    ax.text(0.69, -0.03, "Wood", ha="right", fontsize=8.0, color="#8a7a62")
    fig.savefig(OUT / "air_spaces.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---- Figure: the middle path of a folded line, from its potential flow -----------------------------------------
def middle_path():
    h = 0.0025
    X, Y = 0.36, 0.70
    nx, ny = int(X / h), int(Y / h)
    xc = (np.arange(nx) + 0.5) * h
    yc = (np.arange(ny) + 0.5) * h
    XX, YY = np.meshgrid(xc, yc, indexing="ij")
    # leg 1: x 0.02-0.10, y 0.02-0.60 (closed end at the bottom: the throat); turn at the top;
    # leg 2: a flaring leg, x 0.13-(0.20..0.34), y 0.02-0.60, open at the bottom: the mouth
    leg1 = (XX > 0.02) & (XX < 0.10) & (YY > 0.02) & (YY < 0.60)
    turn = (XX > 0.02) & (YY > 0.60) & (YY < 0.68) & (XX < 0.02 + 0.32 * 0 + 0.30)
    right = 0.20 + (0.34 - 0.20) * (0.60 - YY) / 0.58
    leg2 = (XX > 0.13) & (XX < right) & (YY > 0.0) & (YY < 0.60)
    turn = (XX > 0.02) & (XX < 0.20) & (YY >= 0.60) & (YY < 0.68)
    air = leg1 | leg2 | turn
    idx = -np.ones(air.shape, int)
    idx[air] = np.arange(air.sum())
    n = int(air.sum())
    A = sp.lil_matrix((n, n))
    b = np.zeros(n)
    a_end = air & (YY < 0.02 + 1.5 * h) & leg1          # throat: phi = 0
    b_end = air & (YY < 1.5 * h) & leg2                 # mouth: phi = 1
    I, J = np.nonzero(air)
    for i, j in zip(I, J):
        k = idx[i, j]
        if a_end[i, j] or b_end[i, j]:
            A[k, k] = 1.0
            b[k] = 1.0 if b_end[i, j] else 0.0
            continue
        diag = 0.0
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, jj = i + di, j + dj
            if 0 <= ii < nx and 0 <= jj < ny and air[ii, jj]:
                A[k, idx[ii, jj]] = -1.0
                diag += 1.0
        A[k, k] = diag
    phi = np.full(air.shape, np.nan)
    phi[air] = spl.spsolve(A.tocsr(), b)
    # Q from the edge energies between air cells, S(phi) as the length of each iso-line, the centre of each slab
    Q = 0.0
    for d in (0, 1):
        a = np.diff(np.nan_to_num(phi), axis=d)
        both = air & np.roll(air, -1, axis=d)
        both = both.take(range(phi.shape[d] - 1), axis=d)
        Q += float(np.sum(np.where(both, a, 0.0) ** 2))
    levels = np.linspace(0.0125, 0.9875, 40)
    cs = plt.figure().add_subplot().contour(xc, yc, np.ma.masked_invalid(phi.T), levels=levels)
    S = np.array([sum(np.sum(np.hypot(*np.diff(v, axis=0).T)) for v in segs) for segs in cs.allsegs])
    plt.close("all")
    edges = np.linspace(0, 1, 41)
    cen = np.array([(XX[m].mean(), YY[m].mean()) for m in (air & (phi >= lo) & (phi < hi)
                                                            for lo, hi in zip(edges[:-1], edges[1:]))])
    x = np.concatenate([[0], np.cumsum(S * (levels[1] - levels[0])) / Q])
    fig = plt.figure(figsize=(8.4, 4.4))
    ax = fig.add_axes([0.02, 0.04, 0.40, 0.92])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0.0), 0.36, 0.70, fc=WOOD, ec="none"))
    shown = np.ma.masked_invalid(phi.T)
    ax.imshow(np.where(air, 1.0, np.nan).T, origin="lower", extent=(0, X, 0, Y), cmap="Blues", vmin=0, vmax=8, zorder=2)
    ax.contour(xc, yc, shown, levels=np.linspace(0.025, 0.975, 20), colors=ACC, linewidths=0.8, zorder=3)
    ax.plot(cen[:, 0], cen[:, 1], color=ORANGE, lw=2.2, zorder=4)
    ax.plot([0.02, 0.10], [0.02, 0.02], color=INK, lw=2.5, zorder=5)
    ax.text(0.06, 0.005, "closed end", ha="center", va="top", fontsize=8, color=INK)
    ax.text(0.235, -0.005, "mouth", ha="center", va="top", fontsize=8, color=INK)
    ax.set_xlim(-0.01, 0.37)
    ax.set_ylim(-0.04, 0.71)
    ax.text(0.37, 0.67, "φ = const:\nwavefronts", fontsize=9.5, color=ACC, ha="left", va="top")
    ax.text(0.37, 0.52, "middle path", fontsize=9.5, color=ORANGE, ha="left", va="top")
    ax2 = fig.add_axes([0.60, 0.16, 0.37, 0.72])
    xm = 0.5 * (x[:-1] + x[1:])
    ax2.plot(xm, S * 100, color=ACC, lw=2)
    ax2.set_xlabel("Path length x (m)")
    ax2.set_ylabel("Width across the flow (cm)")
    ax2.set_xlim(0, x[-1])
    ax2.set_ylim(0, None)
    ax2.grid(color="#e6e9ed", lw=0.6)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.set_title("S(x) = width × depth W", fontsize=9.5, loc="left", color=INK)
    fig.savefig(OUT / "middle_path.png", dpi=DPI, facecolor="white")
    plt.close(fig)
    print("middle path length", x[-1])


# ---- Figure: the Tier 1 network of a vented box ----------------------------------------------------------------
def network():
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    def blk(x, y, w, h, title, sub, fc="#ffffff", ec=ACC):
        box(ax, x, y, w, h, fc, ec, lw=1.1, r=0.05)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.2, weight="bold")
        if sub:
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.0, color=MUTED)

    blk(0.1, 2.6, 1.5, 1.0, "Amplifier", "E, signal chain", GREY_L, RULE)
    blk(2.0, 2.6, 1.6, 1.0, "Voice coil", "Re, Le, L2, R2")
    blk(4.0, 2.6, 1.7, 1.0, "Cone", "Bl, Mms, Cms, Rms")
    blk(6.6, 3.0, 1.5, 0.9, "Front face", "radiation Z", ACC_L)
    blk(4.0, 0.5, 1.7, 1.0, "Box: chamber", r"$C_A = V/\rho c^2$, QB")
    blk(6.1, 0.5, 1.7, 1.0, "Port: line", "slices of S(x), L")
    blk(8.3, 0.5, 1.5, 1.0, "Port end", "radiation Z, QP", ACC_L)
    blk(8.5, 2.55, 1.4, 1.0, "Ear", "p = Σ sources", GREY_L, RULE)
    arrow(ax, (1.6, 3.1), (2.0, 3.1))
    arrow(ax, (3.6, 3.1), (4.0, 3.1))
    ax.text(3.8, 3.25, "i", ha="center", fontsize=8.5, color=MUTED, style="italic")
    arrow(ax, (5.7, 3.35), (6.6, 3.45))
    ax.text(6.15, 3.12, "front · Sd", ha="center", fontsize=8, color=MUTED)
    arrow(ax, (4.85, 2.6), (4.85, 1.5))
    ax.text(4.95, 2.05, "rear · Sd", ha="left", fontsize=8, color=MUTED)
    arrow(ax, (5.7, 1.0), (6.1, 1.0))
    arrow(ax, (7.8, 1.0), (8.3, 1.0))
    ax.text(5.9, 1.12, "U", ha="center", fontsize=8.5, color=MUTED, style="italic")
    arrow(ax, (8.1, 3.45), (8.75, 3.4), color=ACC)
    arrow(ax, (9.05, 1.5), (9.15, 2.55), color=ACC)
    fig.savefig(OUT / "network.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def screenshots():
    im = Image.open(UG / "blh03_check_paths.png")
    im.crop((770, 335, 1230, 1235)).save(OUT / "check_paths_blh.png")
    for name in ("pb12_spl.png", "pb17_tier2_popup.png"):
        Image.open(UG / name).save(OUT / name)


tiers()
air_spaces()
middle_path()
network()
screenshots()
