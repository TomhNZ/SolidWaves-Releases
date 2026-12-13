"""Start SolidWaves:  python -m solidwaves.app [model.step | project file | project folder of an earlier version]

    --selftest STEP   import STEP, save a project in a temporary folder, reopen it, print a summary
                      and exit (no window; used by the portable-build check)
    --tier2-selftest OUT  the Tier 2 FEM self-check (gmsh + scikit-fem + SuperLU), its line written to OUT and
                      printed; exit code 0 when it passed (no window; the portable-build check)
    --opengl MODE     auto (default), native or software (Mesa llvmpipe, portable Windows build)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def selftest(step: str) -> int:
    from ..project import PROJECT_SUFFIX, GeometryDocument, Project
    doc = GeometryDocument.load(step)
    with tempfile.TemporaryDirectory() as tmp:
        p = Project.create(Path(tmp) / f"selftest{PROJECT_SUFFIX}", step)
        face = next(iter(doc.faces.values()))
        p.selection = [face.fingerprint()]
        p.save()
        q = Project.open(p.file)
        doc2 = GeometryDocument.load(q.geometry_path)
        ok = doc2.n_faces == doc.n_faces and doc2.resolve(q.selection[0]) == face.tag
    from .. import build_id
    print(json.dumps(dict(ok=ok, build=build_id(), solids=len(doc.solids), faces=doc.n_faces, face_types=doc.face_types,
                          size_mm=[round(float(x) * 1e3, 2) for x in doc.size],
                          triangles=int(len(doc.display["triangles"])))))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="solidwaves", description="SolidWaves")
    ap.add_argument("path", nargs="?", help="STEP file to import or project folder to open")
    ap.add_argument("--selftest", metavar="STEP", help="headless import/save/open check, then exit")
    ap.add_argument("--tier2-selftest", metavar="OUT", help="headless Tier 2 FEM check, result line to OUT, then exit")
    ap.add_argument("--screenshot", metavar="PNG", help="after loading, save a window image and exit. A build check")
    ap.add_argument("--opengl", choices=("auto", "native", "software"), help="OpenGL for the 3D view. Default: auto")
    ap.add_argument("--gl-probe", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    from . import gl
    if a.gl_probe:
        return gl.probe()
    if a.selftest:
        return selftest(a.selftest)
    if a.tier2_selftest:
        from ..engine.tier2 import self_check
        ok, text = self_check()
        Path(a.tier2_selftest).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if ok else 1
    gl.select(a.opengl)                      # before Qt and VTK load opengl32.dll
    from ..engine.memo import start_session
    start_session()                          # one build of the air per session: the workers read the window's
    from PySide6.QtWidgets import QApplication
    from . import theme
    from ..project import is_project_file
    from .main_window import MainWindow
    if sys.platform == "win32":                  # own taskbar entry and icon (not the Python host's)
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SolidWaves.EnclosureAcousticsWorkbench")
        except (AttributeError, OSError):
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("SolidWaves")
    from importlib import resources
    from PySide6.QtGui import QIcon, QPixmap
    pm = QPixmap()
    pm.loadFromData(resources.files("solidwaves.app").joinpath("solidwaves_icon.png").read_bytes())
    app.setWindowIcon(QIcon(pm))
    theme.apply(app)
    w = MainWindow()
    from . import errors
    errors.install(w)                            # an uncaught error: Log line and popup, not the console only
    w.setWindowIcon(app.windowIcon())
    w.show_at_start()                            # maximised, or as the user left it (inside the screen's area)
    w.report_opengl()
    if a.path:
        p = Path(a.path)
        proj = p.is_dir() or is_project_file(p) or p.name == "project.json"   # command line / file association:
        w._guarded(f"{'Open' if proj else 'Import'} {p.name}",      # a failure is logged and shown, not lost
                   w.open_project if proj else w.import_step, p)
    if a.screenshot:
        from PySide6.QtCore import QTimer

        def _shot():
            w.view.set_section(enabled=True, axis=2, value=float((w.doc.bbox[2] + w.doc.bbox[5]) / 2 * 1e3)) if w.doc else None
            w.screenshot(a.screenshot)
            w.dirty = False
            app.quit()
        QTimer.singleShot(1500, _shot)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
