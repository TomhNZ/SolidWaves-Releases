"""Entry point for the portable build (PyInstaller)."""
import multiprocessing
import sys

from solidwaves.app.__main__ import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
