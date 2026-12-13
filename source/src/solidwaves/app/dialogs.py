"""Element dialogs: boundaries, drivers, ports, floor and ears.

Boundaries and drivers are made on a surface in the air, chosen with the shared `SurfacePicker`: an opening
found by the model check, the closed edge loop through an edge (hover shows the edge, a click takes it), or
a piece of a section plane.  The section plane is an axis plane or the plane of a face clicked in the model
(moved by an offset); the pieces of inside air it cuts are shown in the view, hover highlights them and a
click chooses one.  The plane in the dialog and the section plane of the view are the same plane: moving
either moves both.  A driver whose diaphragm is modelled as a solid is placed on its faces instead: the front
faces and the rear faces, clicked in the view.  A port is made of two such surfaces (end A and end B).
The dialogs are modeless and preview with a trial build before anything is committed.

The dialogs live in dialog_base, picker, element_dialogs, analysis_dialogs and paths_panel; this module
re-exports them (imports elsewhere stay as they were)."""
from .dialog_base import (AXES, _spin, _opening_of, _toggle, _note, _dir, _room, _piece_containing, _ToolKeys, _describe_surface, _still_open)  # noqa: F401
from .picker import (SurfacePicker)  # noqa: F401
from .element_dialogs import (BoundaryDialog, END_COLOURS, PortDialog, _extras, _merge_meshes, MODIFIED, TS_FIELDS, DriverDialog, PassiveRadiatorDialog, BRACE_MODES, BraceDialog, FloorDialog, WallDialog, EarDialog)  # noqa: F401
from .analysis_dialogs import (materials_file, load_materials, MaterialsDialog, LossesDialog, Tier1SettingsDialog, LargeModelDialog, MEMORY_SHARE, _minutes)  # noqa: F401
from .paths_panel import (swatch, _cut_text, PROPOSAL_LABELS, _space_text, _by_plane, PathsDialog)  # noqa: F401
