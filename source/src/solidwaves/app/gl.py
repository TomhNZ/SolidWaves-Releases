"""OpenGL selection for the 3D view.

VTK needs OpenGL 3.2.  Machines without a suitable driver (virtual machines without 3D acceleration,
remote desktops, CI runners) fall back to Mesa's llvmpipe software renderer, which the portable Windows
build ships in a "mesa" folder next to SolidWaves.exe.  The choice must be made before Qt or VTK load
opengl32.dll: a probe in a child process tries the native driver, and when it fails Mesa's opengl32.dll
is loaded first, so every later load of "opengl32.dll" in this process resolves to it.

    SOLIDWAVES_OPENGL=auto (default) | native | software      or the command-line flag --opengl
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

MODE = "native"            # what was chosen: "native", "software" or "unavailable"


def mesa_dir() -> Path:
    return Path(sys.executable).parent / "mesa" if getattr(sys, "frozen", False) else Path(os.environ.get("SOLIDWAVES_MESA", ""))


def probe() -> int:
    """Child-process check: 0 when VTK can render a (hidden) window with OpenGL 3.2 or later.

    The window takes the same path as the 3D view (WGL pixel format, context, function loading);
    SupportsOpenGL() alone reports success on machines where that path then fails.
    """
    import re

    from vtkmodules.vtkCommonCore import vtkOutputWindow, vtkStringOutputWindow
    out = vtkStringOutputWindow()                    # collects messages, no pop-up
    vtkOutputWindow.SetInstance(out)
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401 - registers the OpenGL render window
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow
    rw = vtkRenderWindow()
    rw.SetShowWindow(False)
    rw.SetSize(64, 64)
    rw.AddRenderer(vtkRenderer())
    rw.Render()
    msgs = out.GetOutput().lower()
    m = re.search(r"opengl version string:\s*(\d+)\.(\d+)", rw.ReportCapabilities() or "", re.I)
    ok = m is not None and (int(m[1]), int(m[2])) >= (3, 2) and "error" not in msgs and "failed" not in msgs
    rw.Finalize()
    return 0 if ok else 3


def _native_works() -> bool:
    cmd = [sys.executable] + ([] if getattr(sys, "frozen", False) else ["-m", "solidwaves.app"]) + ["--gl-probe"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(cmd, timeout=60, creationflags=flags, capture_output=True)
    except (OSError, subprocess.TimeoutExpired) as ex:
        _note(f"OpenGL probe did not run: {ex}")
        return False
    if r.returncode not in (0, 3):
        _note(f"OpenGL probe exit code {r.returncode}: {r.stderr.decode(errors='replace')[-300:]}")
    return r.returncode == 0


def _load_mesa(d: Path) -> bool:
    # opengl32.dll loads the gallium megadriver by name at run time, and the mesa folder is not on the
    # DLL search path: load the megadriver by full path first so that later load resolves to it
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    try:
        import ctypes
        for name in ("libgallium_wgl.dll", "opengl32.dll"):
            if (d / name).is_file():
                ctypes.WinDLL(str(d / name))
        return True
    except OSError as ex:
        _note(f"Mesa could not be loaded: {ex}")
        return False


def select(mode: str | None = None) -> str:
    """Choose the OpenGL implementation for this process (call before importing Qt or VTK)."""
    global MODE
    mode = (mode or os.environ.get("SOLIDWAVES_OPENGL", "auto")).lower()
    d = mesa_dir()
    have_mesa = sys.platform == "win32" and (d / "opengl32.dll").is_file()
    native = None
    if mode == "native" or not have_mesa:
        native = mode == "native" or sys.platform != "win32" or _native_works()
        MODE = "native" if native else "unavailable"
    elif mode == "software" or not (native := _native_works()):
        MODE = "software" if _load_mesa(d) else "unavailable"
    else:
        MODE = "native"
    if getattr(sys, "frozen", False):
        _log_vtk_to_file()
    _note(f"OpenGL: requested {mode}, native probe {native}, Mesa folder {'found' if have_mesa else 'absent'} -> {MODE}")
    return MODE


def log_folder() -> Path:
    folder = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "SolidWaves"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _note(text: str):
    """Start-up notes for the portable build (%LOCALAPPDATA%/SolidWaves/solidwaves.log)."""
    if getattr(sys, "frozen", False):
        import datetime
        with open(log_folder() / "solidwaves.log", "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {text}\n")


def _log_vtk_to_file():
    """VTK messages go to a log file instead of the vtkOutputWindow pop-up."""
    from vtkmodules.vtkCommonCore import vtkFileOutputWindow, vtkOutputWindow
    w = vtkFileOutputWindow()
    w.SetFileName(str(log_folder() / "vtk.log"))
    w.SetFlush(1)
    vtkOutputWindow.SetInstance(w)


def renderer(render_window) -> str:
    """The OpenGL renderer string of a render window that has rendered once."""
    for line in (render_window.ReportCapabilities() or "").splitlines():
        if "renderer string" in line.lower():
            return line.split(":", 1)[1].strip()
    return ""
