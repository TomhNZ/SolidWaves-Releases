"""Back_Loaded_Horn.step: SolidWaves' own back-loaded horn for a 6.5 in driver. In mm, Z up, the front on -Y.

The cabinet is 300 wide (X), 400 deep (Y) and 900 high (Z), in 18 mm panels. All inside panels run the full inside
width, so the horn is a 2.5D channel 264 mm wide: its area is 264 mm times the channel's width in the side profile.

    rear chamber  behind the driver at the top of the front baffle: 100 deep, 160 high, 4.2 L. The driver cut-out is
                  Ø 144 mm at z 802, the cut-out of a 6.5 in woofer such as the Dayton Audio DCS165-4.
    throat        the 35 mm gap over the chamber's back panel, 92 cm².
    horn          the top leg runs back over a sloping panel, 35 to 50 mm. It turns down the back, 62 to 78 mm,
                  turns up the middle, 90 to 120 mm, and turns down the front, 146 to 158 mm.
    mouth         264 x 180 mm in the front baffle at the bottom, 475 cm², below the driver.

The channel widens at every stage, the turns included: 35-50, 56, 62-78, 85, 90-120, 133, 146-158 and 180 mm. No step
is more than 1.33 times the one before. The two dividers lean so that each leg widens along its length, and each
turn's gap lies between the legs on either side. The middle leg's roof is the chamber floor's level, z 704. The void
over it, between the chamber and the back divider, is sealed and modelled as solid wood. The path from the throat to
the mouth is about 2.3 m. Each panel is one flat face, the cut-out one cylinder, and both
cut-outs go through the front baffle.

Run:  python packaging/examples/make_back_loaded_horn.py   writes Back_Loaded_Horn.step next to this script.
"""
from pathlib import Path

import gmsh

W, D, H, T = 300.0, 400.0, 900.0, 18.0            # outside size and panel thickness
YI, ZI = (T, D - T), (T, H - T)                   # inside: y 18-382, z 18-882
CHAMBER_D = 100.0                                 # rear chamber depth, y 18-118
FLOOR_Z = 704.0                                   # the chamber floor's underside, z 704-722
THROAT = 35.0                                     # gap over the chamber's back panel
TOP_END = 50.0                                    # the top leg's height at the sloping panel's back end
BACK_TURN = 56.0                                  # the sloping panel ends this far from the back wall
BACK_LEG = (61.0, 80.0)                           # the back leg's width on the roof line and on the floor
BOTTOM_TURN = 85.0                                # the back divider's bottom over the floor
FRONT_LEG = (139.0, 158.0)                        # the front leg's width on the roof line and on the floor
TOP_TURN = 133.0                                  # the gap over the front divider, up to the middle leg's roof
MOUTH_H = 180.0
DRIVER = dict(z=802.0, d=144.0)


def lean(top, bottom):
    """A leg's width at height z: linear from `bottom` on the floor (z 18) to `top` under the roof (z 882)."""
    return lambda z: bottom + (top - bottom) * (z - ZI[0]) / (ZI[1] - ZI[0])


def profile_panels(o):
    """The inside panels as YZ polygons (y, z), extruded across the inside width. The middle leg's width is what the
    two dividers leave: 328 mm less the back and front legs, 88 mm at the floor to 118 mm at the top."""
    cb = CHAMBER_D + T                           # chamber back panel: y 118-136
    p_top_front = ZI[1] - THROAT                 # 847: the throat is z 847-882 over the back panel
    p_end_y = YI[1] - BACK_TURN                  # 326: the sloping panel's back end
    p_back_z = ZI[1] - TOP_END                   # 832: its top there
    z_under = lambda y: p_top_front - T + (p_back_z - p_top_front) * (y - (T + cb)) / (p_end_y - (T + cb))
    back, front = lean(*BACK_LEG), lean(*FRONT_LEG)
    bd_back = lambda z: YI[1] - back(z)          # the back divider's back face
    fd_front = lambda z: YI[0] + front(z)        # the front divider's front face
    bd_bottom = ZI[0] + BOTTOM_TURN              # 101
    fd_top = FLOOR_Z - TOP_TURN                  # the middle leg's roof is the chamber floor's underside, z 704
    yb_top = bd_back(ZI[1])                      # the back divider meets the sloping panel's underside: solve z there
    for _ in range(20):
        z_top = z_under(bd_back(z_top)) if _ else z_under(yb_top)
    polys = [
        [(T, FLOOR_Z), (T + cb, FLOOR_Z), (T + cb, FLOOR_Z + T), (T, FLOOR_Z + T)],               # chamber floor
        [(T + CHAMBER_D, FLOOR_Z + T), (T + cb, FLOOR_Z + T), (T + cb, p_top_front),
         (T + CHAMBER_D, p_top_front)],                                                           # chamber back
        [(T + cb, p_top_front - T), (p_end_y, p_back_z - T), (p_end_y, p_back_z),
         (T + cb, p_top_front)],                                                                  # sloping panel
        [(fd_front(ZI[0]), ZI[0]), (fd_front(ZI[0]) + T, ZI[0]), (fd_front(fd_top) + T, fd_top),
         (fd_front(fd_top), fd_top)],                                                             # front divider
        [(bd_back(bd_bottom) - T, bd_bottom), (bd_back(bd_bottom), bd_bottom),
         (bd_back(z_top), z_under(bd_back(z_top))), (bd_back(z_top) - T, z_under(bd_back(z_top) - T))],  # back divider
        [(T + cb, FLOOR_Z), (bd_back(FLOOR_Z) - T, FLOOR_Z), (bd_back(z_top) - T, z_under(bd_back(z_top) - T)),
         (T + cb, z_under(T + cb))],                                  # the void over the middle leg, filled
    ]
    mid = [bd_back(z) - T - (fd_front(z) + T) for z in (ZI[0], FLOOR_Z)]
    print(f"legs: back {back(z_top):.0f}-{back(bd_bottom):.0f}, middle {mid[0]:.0f}-{mid[1]:.0f}, "
          f"front {front(fd_top):.0f}-{front(ZI[0]):.0f}; turns: back {BACK_TURN:.0f}, bottom {BOTTOM_TURN:.0f}, "
          f"top {TOP_TURN:.0f}; front divider top z {fd_top:.0f}, back divider z {bd_bottom:.0f}-{z_top:.0f}")
    out = []
    for poly in polys:
        pts = [o.addPoint(0.0, y, z) for y, z in poly]
        loop = o.addCurveLoop([o.addLine(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts))])
        s = o.addPlaneSurface([loop])
        out += [e for e in o.extrude([(2, s)], W, 0, 0) if e[0] == 3]
    return out


def build(out: Path):
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("back_loaded_horn")
        o = gmsh.model.occ

        def box(x0, x1, y0, y1, z0, z1):
            return (3, o.addBox(x0, y0, z0, x1 - x0, y1 - y0, z1 - z0))

        shell, _ = o.cut([box(0, W, 0, D, 0, H)], [box(T, W - T, *YI, *ZI)])
        body, _ = o.fuse(shell, profile_panels(o))
        holes = [box(T, W - T, -1.0, T, ZI[0], ZI[0] + MOUTH_H),                     # the mouth
                 (3, o.addCylinder(W / 2, -1.0, DRIVER["z"], 0, T + 2.0, 0, DRIVER["d"] / 2))]  # the driver cut-out
        body, _ = o.cut(body, holes)
        o.synchronize()
        o.removeAllDuplicates()
        o.synchronize()
        vols = gmsh.model.getEntities(3)
        if len(vols) != 1:
            raise RuntimeError(f"{len(vols)} solid bodies, expected one")
        faces = gmsh.model.getEntities(2)
        small = [t for _, t in faces if o.getMass(2, t) < 100.0]
        bb = gmsh.model.getBoundingBox(*vols[0])
        print(f"Back_Loaded_Horn: 1 solid, {bb[3] - bb[0]:.0f} x {bb[4] - bb[1]:.0f} x {bb[5] - bb[2]:.0f} mm, "
              f"{len(faces)} faces, {len(small)} under 1 cm², wood {o.getMass(*vols[0]) / 1e6:.2f} L")
        gmsh.write(str(out))
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    build(Path(__file__).with_name("Back_Loaded_Horn.step"))
