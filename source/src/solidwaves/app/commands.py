"""Undoable edits of the enclosure definition (Qt undo stack).

Every command changes the window's Definition and asks the window to rebuild; undo restores the
previous Definition exactly.  Rebuilds of a definition seen before come from a cache, so undo/redo is
instant.
"""
from __future__ import annotations

import copy

from PySide6.QtGui import QUndoCommand

from ..engine.definition import Element


class _DefinitionCommand(QUndoCommand):
    def __init__(self, window, text):
        super().__init__(text)
        self.w = window
        self.before = window.definition.copy()
        self.after = None

    def apply(self, d):
        """Change `d` in place (the copy that becomes the new definition)."""
        raise NotImplementedError

    def redo(self):
        first = self.after is None
        if first:
            self.after = self.before.copy()
            self.apply(self.after)
            carry = getattr(self.w, "_carry_region_models", None)   # the settings follow their air (R4, B-259)
            if carry is not None and self.after.build_json() != self.before.build_json():
                carry(self.before, self.after)
        try:
            self.w.set_definition(self.after.copy())
        except Exception as ex:                          # noqa: BLE001 - the geometry kernel failed on this step:
            self.w.set_definition(self.before.copy())    # the model as it was, the step dropped, the reason said
            self.setObsolete(True)
            self.w._inform(self.text(), f"The model could not be built with this step, so it was not made. "
                                        f"{type(ex).__name__}: {ex}")

    def undo(self):
        self.w.set_definition(self.before.copy())


class AddElement(_DefinitionCommand):
    def __init__(self, window, element: Element):
        super().__init__(window, f"Add {element.kind} '{element.name}'")
        self.e = element

    def apply(self, d):
        d.add(Element(self.e.kind, self.e.name, dict(self.e.params)))


class AddElements(_DefinitionCommand):
    """Several elements in one step (drivers on several surfaces): one build, one undo."""
    def __init__(self, window, elements: list, text: str | None = None):
        kind = elements[0].kind
        super().__init__(window, text or f"Add {len(elements)} {kind[:-1] + 'ies' if kind.endswith('y') else kind + 's'}")
        self.es = list(elements)

    def apply(self, d):
        for e in self.es:
            d.add(Element(e.kind, e.name, dict(e.params)))


class EditElements(_DefinitionCommand):
    """One element replaced by several in one step: an interface over pieces between different spaces, made one per
    pair of spaces (B-120). The first keeps the old element's place."""
    def __init__(self, window, old_name: str, elements: list):
        super().__init__(window, f"Split '{old_name}' into {len(elements)} elements")
        self.old, self.es = old_name, list(elements)

    def apply(self, d):
        first, *rest = self.es
        d.replace(self.old, Element(first.kind, first.name, dict(first.params)))
        if self.old != first.name:
            for r in d.region_names:
                r["caps"] = sorted(first.name if c == self.old else c for c in r["caps"])
        for e in rest:
            d.add(Element(e.kind, e.name, dict(e.params)))


class EditElement(_DefinitionCommand):
    def __init__(self, window, old_name: str, element: Element):
        super().__init__(window, f"Edit {element.kind} '{element.name}'")
        self.old, self.e = old_name, element

    def apply(self, d):
        d.replace(self.old, Element(self.e.kind, self.e.name, dict(self.e.params)))
        if self.old != self.e.name:                      # region names refer to surfaces by name
            for r in d.region_names:
                r["caps"] = sorted(self.e.name if c == self.old else c for c in r["caps"])
            for o in (d.signal or {}).get("outputs", []):   # and the DSP outputs to drivers
                o["drivers"] = [self.e.name if x == self.old else x for x in o.get("drivers", [])]
                if o.get("reverse"):
                    o["reverse"] = [self.e.name if x == self.old else x for x in o["reverse"]]


class RemoveElement(_DefinitionCommand):
    def __init__(self, window, name: str):
        super().__init__(window, f"Delete '{name}'")
        self.name = name

    def apply(self, d):
        d.remove(self.name)


class RemoveElements(_DefinitionCommand):
    """Several elements deleted together (tree multi-selection): one undo step."""
    def __init__(self, window, names: list[str]):
        super().__init__(window, f"Delete {len(names)} elements")
        self.names = list(names)

    def apply(self, d):
        for n in self.names:
            d.remove(n)


class FlipFront(_DefinitionCommand):
    """Front and rear of drivers swapped (tree multi-selection, right-click): one undo step."""
    def __init__(self, window, names: list[str]):
        super().__init__(window, f"Flip front of {len(names)} driver{'s' if len(names) != 1 else ''}")
        self.names = list(names)

    def apply(self, d):
        for n in self.names:
            e = d.get(n)
            if e is not None and e.kind == "driver":
                e.params["front_sign"] = -int(e.params.get("front_sign", 1) or 1)


class UpdateFromLibrary(_DefinitionCommand):
    """Library entries saved: the drivers / passive radiators using them take the new values ({element: (param key,
    value)}), one undo step."""
    def __init__(self, window, changes: dict, text: str):
        super().__init__(window, text)
        self.changes = copy.deepcopy(changes)

    def apply(self, d):
        for name, (key, val) in self.changes.items():
            e = d.get(name)
            if e is not None:
                e.params[key] = copy.deepcopy(val)


class RenameRegion(_DefinitionCommand):
    def __init__(self, window, caps: list[str], name: str):
        super().__init__(window, f"Name air region '{name}'")
        self.caps, self.name = caps, name

    def apply(self, d):
        d.set_region_name(self.caps, self.name)


class SetRegionModel(_DefinitionCommand):
    def __init__(self, window, caps: list[str], model: str | None):
        super().__init__(window, "Model air region as " + {None: "automatic", "tier2": "Tier 2 (FEM)"}.get(model, model))
        self.caps, self.model = caps, model

    def apply(self, d):
        d.set_region_model(self.caps, self.model)


class SetRegionModels(_DefinitionCommand):
    """Several spaces' models in one step (Air domains > Model > All inside spaces)."""
    def __init__(self, window, items: list, text: str):
        super().__init__(window, text)
        self.items = [(list(c), m) for c, m in items]

    def apply(self, d):
        for caps, model in self.items:
            d.set_region_model(caps, model)


class PruneRegionModels(_DefinitionCommand):
    """Stored models and stuffing whose surfaces bound no space dropped (Air domains > Remove unused)."""
    def __init__(self, window, caps_list: list):
        super().__init__(window, f"Remove {len(caps_list)} unused setting{'s' if len(caps_list) != 1 else ''}")
        self.keys = [sorted(c) for c in caps_list]

    def apply(self, d):
        d.region_models = [r for r in d.region_models if sorted(r["caps"]) not in self.keys]


class ReplaceRegionModels(_DefinitionCommand):
    """The stored models and stuffing of the spaces replaced as a whole (Air domains > Place unused stuffing)."""
    def __init__(self, window, region_models: list, text: str):
        super().__init__(window, text)
        self.models = copy.deepcopy(region_models)

    def apply(self, d):
        d.region_models = copy.deepcopy(self.models)


class SetRegionLosses(_DefinitionCommand):
    def __init__(self, window, caps: list[str], losses: dict | None):
        super().__init__(window, "Set losses and stuffing" if losses else "Remove losses and stuffing")
        self.caps, self.losses = caps, losses

    def apply(self, d):
        d.set_region_losses(self.caps, self.losses)


class SetUpAxis(_DefinitionCommand):
    def __init__(self, window, axis: int):
        super().__init__(window, f"Up axis {'XYZ'[axis]}")
        self.axis = axis

    def apply(self, d):
        d.up_axis = self.axis


class SetEnvironment(_DefinitionCommand):
    """The rigid planes round the cabinet (the Environment dialog, the Results space switch): every floor and wall
    replaced by the given ones in one step."""
    def __init__(self, window, planes: list, text: str = "Environment"):
        super().__init__(window, text)
        self.planes = list(planes)

    def apply(self, d):
        for e in [e for e in d.elements if e.kind in ("floor", "wall")]:
            d.remove(e.name)
        for e in self.planes:
            d.add(Element(e.kind, e.name, dict(e.params)))


class SetSignal(QUndoCommand):
    """The DSP signal chain replaced (a preset, a block edit, bypass): one undo step; the results follow live (the
    drivers' solutions are kept, only their weights change)."""

    def __init__(self, window, signal, text="Signal chain"):
        super().__init__(text)
        self.w = window
        self.old = copy.deepcopy(window.definition.signal)
        self.new = copy.deepcopy(signal)

    def _apply(self, sig):
        d = self.w.definition.copy()
        d.signal = copy.deepcopy(sig)
        self.w.set_definition(d)

    def redo(self):
        self._apply(self.new)

    def undo(self):
        self._apply(self.old)


KEEP = object()                                          # ReplaceGeometry: the window's healing record as it is


class ReplaceGeometry(QUndoCommand):
    """File > Replace geometry: the new STEP and the definition moved onto it, in one step; undo brings back the
    old STEP (kept beside the new one in the project) and the old definition. Healing an assembly is one too: the
    healed solid of `source` with its healing record (window_healing); undo brings back the record before."""

    def __init__(self, window, new_path, definition, source=None, healing=KEEP, text=None, facets=KEEP):
        from pathlib import Path
        super().__init__(text or f"Replace geometry with {Path(source or new_path).name}")
        self.w = window
        self.before = (window.doc, window.definition.copy())
        self.healing_before = getattr(window, "healing", None)
        self.healing_after = self.healing_before if healing is KEEP else healing
        self.facets_before = getattr(window, "facets", None)     # faceted surfaces simplified (window_facets)
        self.facets_after = self.facets_before if facets is KEEP else facets
        self.new_path, self.after_def, self.source = new_path, definition.copy(), source
        self.after_doc = None

    def redo(self):
        self.w.healing = self.healing_after
        self.w.facets = self.facets_after
        if self.facets_after and getattr(self.w, "tree", None) is not None:
            self.w.tree.facets_offer = False
        self.after_doc = self.w._swap_geometry(self.new_path, self.after_def.copy(), self.after_doc, source=self.source)

    def undo(self):
        self.w.healing = self.healing_before
        self.w.facets = self.facets_before
        if self.facets_after and not self.facets_before and getattr(self.w, "tree", None) is not None:
            self.w.tree.facets_offer = True              # the faceted model back: offered again
        doc, d = self.before
        self.w._swap_geometry(None, d.copy(), doc)
