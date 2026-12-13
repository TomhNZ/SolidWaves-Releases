# PyInstaller spec for the portable SolidWaves build (one folder, no installer, no admin rights).
#   pyinstaller packaging/solidwaves.spec --noconfirm
# Output: dist/SolidWaves/ (SolidWaves.exe on Windows). Zip that folder to distribute.
import os
import sys

import gmsh
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None
datas = collect_data_files("qtawesome") + collect_data_files("solidwaves", includes=["**/*.json", "**/*.png", "**/*.frd", "**/*.zma",
                                                                               "_build.txt"])   # the build id (ci.yml)
hidden = collect_submodules("vtkmodules.qt") + ["matplotlib.backends.backend_qtagg", "vtkmodules.util.numpy_support",
          "vtkmodules.vtkRenderingOpenGL2",
          "vtkmodules.vtkInteractionStyle", "vtkmodules.vtkRenderingFreeType"]
hidden += collect_submodules("skfem")    # Tier 2 FEM (engine/tier2.py): elements and quadrature loaded by name
hidden += ["pydiso", "pydiso.mkl_solver", "pydiso._mkl_solver"]   # Tier 2 sparse solver (engine/sparse_solve.py)


BUNDLE_MKL = os.environ.get("SOLIDWAVES_BUNDLE_MKL") == "1"   # MKL in the zip only on purpose: GPL-3 with Gmsh and a
#                                                   proprietary MKL is the user's licence decision (19.11). Without it
#                                                   Tier 2 runs on SuperLU, as the self-check says.


def mkl_binaries():
    """The Intel MKL libraries PARDISO needs with MKL's sequential layer, from the mkl wheel, into the folder's top
    level (beside mkl_rt, where MKL loads them from): mkl_rt, mkl_core, mkl_sequential and every CPU kernel (MKL picks
    one by the CPU at the first solve and ends the process when it is missing; engine/sparse_solve.MKL_KERNELS);
    Linux also mkl_intel_lp64. B-284 (1.12): also MKL's Intel OpenMP layer, mkl_intel_thread with libiomp5md from the
    intel-openmp wheel, so a FEM group's factorisation runs on several threads (engine/sparse_solve._layer picks it
    only when both files are there). Not the TBB layer, the vector math (mkl_vml_*), ScaLAPACK, BLACS or the static
    .lib files: about 410 MB
    unpacked, 126 MB in the zip, against 1.2 GB for the whole wheel. Empty without the mkl wheel: the build then
    runs Tier 2 on SuperLU (the self-check says so)."""
    import importlib.metadata as md
    if not BUNDLE_MKL:
        return []
    try:
        dist = md.distribution("mkl")
    except md.PackageNotFoundError:
        return []
    want = {"mkl_rt", "mkl_core", "mkl_sequential", "mkl_def", "mkl_mc3", "mkl_avx2", "mkl_avx512", "mkl_avx10",
            "mkl_intel_lp64", "mkl_intel_thread", "iomp5md"}
    dists = [dist]
    try:
        dists.append(md.distribution("intel-openmp"))
    except md.PackageNotFoundError:
        pass
    out = []
    for d in dists:
        for f in d.files or ():
            name = os.path.basename(str(f))
            low = name.lower()
            stem = low.split(".")[0]
            stem = stem[3:] if stem.startswith("lib") else stem
            if stem in want and (low.endswith(".dll") or ".so" in low):
                out.append((str(d.locate_file(f)), "."))
    return out


def mkl_licence():
    """The Intel Simplified Software License of the bundled MKL (its terms must ship with it; THIRD-PARTY.txt)."""
    import importlib.metadata as md
    if not BUNDLE_MKL:
        return []
    try:
        dist = md.distribution("mkl")
    except md.PackageNotFoundError:
        return []
    return [(str(dist.locate_file(f)), "licenses/intel-mkl") for f in dist.files or ()
            if os.path.basename(str(f)).upper().startswith("LICENSE")]


datas += mkl_licence()


a = Analysis(
    ["solidwaves_launcher.py"],
    pathex=["../src"],
    binaries=[(gmsh.libpath, ".")] + mkl_binaries(),   # gmsh.py looks for its library next to itself
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtPdf",
              "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml", "IPython", "pytest"],
    noarchive=False,
)
sys.path.insert(0, SPECPATH)
from bundle_filter import filter_binaries   # noqa: E402

a.binaries = filter_binaries(a.binaries, BUNDLE_MKL)   # B-136: PyInstaller collects mkl_rt.3.dll as pydiso's dependency
#                                                   by itself. Without SOLIDWAVES_BUNDLE_MKL=1 no MKL file goes into the build
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SolidWaves", icon=os.path.join(SPECPATH, "solidwaves.ico"), console=False, debug=False, strip=False, upx=False)
coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=False, name="SolidWaves")
