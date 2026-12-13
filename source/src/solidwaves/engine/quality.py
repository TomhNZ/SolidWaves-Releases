"""Model quality (block K, 29.11): how far a model is from the model rule (docs/rules/model_rule.md), as a result for
the user. The user, 29.11: "it is also ok to give a result to the user that a model is of poor quality (many faces,
tiny thin bodies etc) and will produce poor results." A poor model is reported, not worked round.

What is counted, from the imported model (project.GeometryDocument), its build (definition.BuildResult) and the
faceted-surface check (engine.facets.find at its default 1 mm):
- faces under 1 cm²: the model rule's own limit;
- slivers: faces whose mean width 2·area/perimeter is under 2 mm. 2 mm is the model check's gap limit
  (geometry.StepModel.GAP_MM, B-197). Narrower, a face is a slit of the solid and the mesh refines round it;
- strips: the faces facets.simplify would merge at 1 mm. Its detection, not a second one;
- separate solids left after the bodies are joined, and thin bodies: a mean thickness 2·volume/area under 2 mm;
- gaps between panels: the model check's near-flush joints inside the air (geometry.near_contacts), and its sliver
  air spaces. A joint of 1 mm or more lowers the grade: B-197's 1.5 mm slit joined three chambers. Narrower joints
  leak little air and are named only.

The grade, from the user's corrected models (all "good": TH5 24 faces, TH6 36, BANDPASS2 112 faces in 2
bodies with 7 faces under 2 mm wide and 8 joints of 0.52-0.89 mm) and the kept faceted ones (all "poor": 36-307
faces under 1 cm² or 118-836 strips):
- poor: facets.MIN_FACES strips or more (Simplify faceted surfaces is offered), or more than POOR_FLAWS faces under
  1 cm² or under 2 mm wide;
- fair: more than GOOD_FLAWS such faces, several solids, a thin body, or a joint of 1 mm or more;
- good: otherwise.
"""
from __future__ import annotations

import re

import numpy as np

SMALL_FACE = 1e-4            # m²: 1 cm², the model rule
SLIVER_WIDTH = 2e-3          # m: mean width 2A/P under this is a sliver face (the model check's GAP_MM)
THIN_BODY = 2e-3             # m: a body thinner than this on average is a thin body
WIDE_GAP = 1.0               # mm: a joint this wide or wider lowers the grade
GOOD_FLAWS = 10              # faces under 1 cm² or under 2 mm wide that a good model may have (BANDPASS2: 7)
POOR_FLAWS = 30              # more than this: poor (the faceted models: 36 and more)
GRADES = ("good", "fair", "poor")

_GAP = re.compile(r"faces ([\d.]+) mm apart at \([^)]*\) mm(?:, between inside air faces of [^.]+)?\. "
                  r"This nearly flush joint leaves a thin gap the air can pass")


def gap_widths(warnings) -> list[float]:
    """The widths (mm) of the near-flush joints inside the air, from the model check's warnings (geometry.gap_text)."""
    return [float(m.group(1)) for w in warnings or [] if (m := _GAP.match(w))]


_GAP_AT = re.compile(r"faces ([\d.]+) mm apart at \(([^)]*)\) mm(?:, between inside air faces of ([^.]+))?\. "
                     r"This nearly flush joint leaves a thin gap the air can pass")
_GAP_OUT = re.compile(r"faces ([\d.]+) mm apart at \(([^)]*)\) mm, on the outside of the cabinet\.")


def _first_up(t: str) -> str:
    return t[:1].upper() + t[1:]


def check_tip(warnings, infos=()) -> tuple[list[str], int]:
    """The Workflow tab's Model check tooltip (B-326): one sentence per space for its near-flush joints, as the Log
    has it, then each place once. geometry.near_contacts gives one gap per face pair, so one place came up to three
    times. The other warnings as they are, each starting with a capital. Returns (lines, warnings counted)."""
    groups: dict = {}                                    # space name (None: not known) -> widths, places
    out_d, out_at = [], []
    rest = []
    for w in warnings or []:
        m = _GAP_AT.match(w)
        if m:
            ds, at = groups.setdefault(m.group(3), ([], []))
            ds.append(float(m.group(1)))
            if m.group(2) not in at:
                at.append(m.group(2))
        else:
            rest.append(_first_up(w))
    notes = []
    for t in infos or []:
        m = _GAP_OUT.match(t)
        if m:
            out_d.append(float(m.group(1)))
            if m.group(2) not in out_at:
                out_at.append(m.group(2))
        else:
            notes.append("Info: " + _first_up(t))
    lines = []
    for name, (ds, at) in groups.items():
        n, where = len(ds), f" in {name}" if name else ""
        lines.append(f"{n} nearly flush joints{where} leave {span(ds)} gaps the air can pass. Close them in the CAD "
                     "model." if n > 1 else
                     f"A nearly flush joint{where} leaves a {span(ds)} gap the air can pass. Close it in the CAD model.")
        lines += [f"At ({p}) mm." for p in at]
    count = len(groups) + len(rest)
    lines += rest
    if out_d:
        n = len(out_d)
        lines.append(f"Info: {n} nearly flush joints of {span(out_d)} on the outside of the cabinet. They do not "
                     "affect the enclosed air." if n > 1 else
                     f"Info: A nearly flush joint of {span(out_d)} on the outside of the cabinet. It does not affect "
                     "the enclosed air.")
        lines += [f"At ({p}) mm." for p in out_at]
    return lines + notes, count


def span(ds) -> str:
    """'0.52 mm' or '0.52 to 0.89 mm'."""
    lo, hi = min(ds), max(ds)
    return f"{lo:.2f} mm" if abs(hi - lo) < 0.005 else f"{lo:.2f} to {hi:.2f} mm"


def measure(doc, build=None, strips: int | None = None) -> dict:
    """The counts of a model. doc: project.GeometryDocument (faces, perimeters, part_widths, solids). build: its
    BuildResult or None. strips: facets.find's faces_merged at 1 mm, None while not known."""
    faces = list(getattr(doc, "faces", {}).values())
    per = getattr(doc, "perimeters", None) or {}
    area = np.array([f.area for f in faces], float)
    perim = np.array([per.get(f.tag, 0.0) for f in faces], float)
    width = np.where(perim > 0, 2 * area / np.maximum(perim, 1e-12), np.inf)
    small, thin = area < SMALL_FACE, width < SLIVER_WIDTH
    gaps = gap_widths(build.check.get("warnings") if build is not None else [])
    air_slivers = ([r["volume"] for r in build.regions if not r["exterior"] and r["volume"] < 1e-5]
                   if build is not None else [])
    return dict(faces=len(faces), small=int(small.sum()), slivers=int(thin.sum()), flaws=int((small | thin).sum()),
                strips=strips, solids=len(getattr(doc, "solids", []) or []), parts=int(getattr(doc, "parts", 1) or 1),
                thin_bodies=sum(1 for w in getattr(doc, "part_widths", None) or [] if w < THIN_BODY),
                gaps=gaps, wide_gaps=[d for d in gaps if d >= WIDE_GAP], air_slivers=air_slivers)


def _findings(m: dict) -> list[tuple[str, str, str]]:
    """(grade, finding, advice) for each thing found, worst first."""
    out = []
    if (m["strips"] or 0) >= _min_strips():
        out.append(("poor", f"{m['strips']} of {m['faces']} faces are thin strips.",
                    "To simplify: right-click Model quality > Simplify faceted surfaces..."))
    if m["flaws"] > GOOD_FLAWS:
        out.append(("poor" if m["flaws"] > POOR_FLAWS else "fair",
                    f"{m['flaws']} of {m['faces']} faces are under 1 cm² or under 2 mm wide.",
                    "Rebuild each panel as one face in the CAD model."))
    if m["solids"] > 1:
        out.append(("fair", f"The model has {m['solids']} separate solids.", "Join them into one solid."))
    if m["thin_bodies"]:
        n = m["thin_bodies"]
        out.append(("fair", f"{n} bod{'ies are' if n != 1 else 'y is'} under 2 mm thick.",
                    "Remove thin bodies in the CAD model."))
    if m["gaps"]:
        n = len(m["gaps"])
        out.append(("fair" if m["wide_gaps"] else "good",
                    (f"{n} nearly flush joints leave gaps of {span(m['gaps'])} the air can pass." if n > 1 else
                     f"A nearly flush joint leaves a gap of {span(m['gaps'])} the air can pass."),
                    "Close them in the CAD model." if n > 1 else "Close it in the CAD model."))
    if m["air_slivers"]:
        vs = [v * 1e6 for v in m["air_slivers"]]
        n = len(vs)
        lo, hi = min(vs), max(vs)
        size = f"{lo:.2f} cm³" if hi - lo < 0.005 else f"{lo:.2f} to {hi:.2f} cm³"
        out.append(("good", f"{n} sliver air space{'s' if n != 1 else ''} of {size} where faces nearly touch.", ""))
    return sorted(out, key=lambda x: -GRADES.index(x[0]))


def _min_strips() -> int:
    from .facets import MIN_FACES
    return MIN_FACES


def grade(m: dict) -> dict:
    """grade ("good" | "fair" | "poor"), text (the tree row: the grade and one sentence of advice), tip (the counts),
    log (the Log line: the grade, the main finding and its advice; "" for a good model with nothing found)."""
    found = _findings(m)
    g = found[0][0] if found else "good"
    text = f"{g.capitalize()}. " + (found[0][2] if g != "good" else "The model suits Tier 1 and Tier 2.")
    parts = [f"{m['faces']} faces", f"{m['small']} under 1 cm²", f"{m['slivers']} under 2 mm wide"]
    if m["strips"] is not None:
        parts.append(f"{m['strips']} strips")
    parts.append(f"{m['solids']} solid{'s' if m['solids'] != 1 else ''}")
    if m["parts"] > 1:
        parts.append(f"{m['parts']} bodies read")
    if m["thin_bodies"]:
        parts.append(f"{m['thin_bodies']} thin bod{'ies' if m['thin_bodies'] != 1 else 'y'}")
    parts.append(f"{len(m['gaps'])} gap{'s' if len(m['gaps']) != 1 else ''}")
    tip = ", ".join(parts) + "." + "".join(f"\n{f}" for _, f, _ in found)
    log = ""
    if found:
        main = found[0]
        log = f"Model quality: {g}. {main[1]}" + (f" {main[2]}" if main[2] else "")
    return dict(grade=g, text=text, tip=tip, log=log, findings=found)


def result_note(q: dict | None) -> str:
    """The results header's note for a run on a poor model, else ""."""
    return "poor model" if q and q.get("grade") == "poor" else ""
