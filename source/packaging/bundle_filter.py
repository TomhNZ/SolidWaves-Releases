"""Which binaries PyInstaller may put into the portable build (packaging/solidwaves.spec; tested by
tests/engine/test_tier2_sparse_solver.py).

Intel MKL is proprietary and SolidWaves is GPL-3: MKL goes into the zip only on purpose, with SOLIDWAVES_BUNDLE_MKL=1 (the user's
licence decision of 19.11). Without it the user installs oneMKL and SolidWaves finds it (engine/sparse_solve.py). PyInstaller
collects mkl_rt.3.dll by itself as a dependency of pydiso's _mkl_solver.pyd (build-bc5d8a0, B-136): that lone runtime,
without MKL's other files, hid a full install. pydiso itself stays: it loads MKL from the folder SolidWaves finds.
"""
import os


def is_mkl(name: str) -> bool:
    """An Intel MKL library: mkl_rt.3.dll, mkl_core.2.dll, libmkl_rt.so.3 and the like, in any folder of the build."""
    base = os.path.basename(str(name).replace("\\", "/")).lower()
    return base.startswith(("mkl_", "libmkl_"))


def filter_binaries(binaries, bundle_mkl: bool):
    """PyInstaller's binaries (TOC entries, the destination name first) without MKL's libraries unless bundle_mkl."""
    if bundle_mkl:
        return list(binaries)
    return [b for b in binaries if not is_mkl(b[0])]
