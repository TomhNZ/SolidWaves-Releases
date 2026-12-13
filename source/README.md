<img src="packaging/logo/solidwaves_logo.png" alt="SolidWaves logo" width="160" align="right">

# SolidWaves

SolidWaves simulates loudspeaker enclosures from their CAD model. You import a STEP file, define drivers, ports and
boundaries by clicking on the real geometry, and run the simulation at three levels:

- **Tier 0:** closed-form Thiele/Small results and indicators. Instant.
- **Tier 1:** a 1D acoustic network. Chambers, ports, lines and horns get their area profiles from the CAD air.
  About a second per run.
- **Tier 2:** a 3D FEM of the air inside the box, with losses from the walls, stuffing and ports. The exterior is
  still Tier 1. Seconds to minutes per run.

It runs offline on Windows as a portable program, with no installer. Results: SPL at the listening position,
impedance, excursion, port velocity, phase, group delay, polars, time response, pressure and velocity along the paths
in the 3D view, section plots and cavity modes of the FEM.

## Status

Phases 0-3 are done: import, definition by clicks, Tier 0 and Tier 1, the driver library, the signal chain.
Phase 4 brings Tier 2 into the app. Steps 1-3 are done: trust, the whole interior as one FEM, and losses.
Step 4, speed, is under way. Step 5 will add the exterior radiation.

## Running the program

```
python -m pip install -r requirements/lock-app.txt
python -m pip install --no-deps -e .
python -m solidwaves.app                                  # or: python -m solidwaves.app tests/models/ICX_test_box.step
```

Mouse: left-drag rotates, right-drag or the wheel zooms, middle-drag pans, a click picks a face. Keys: 1, 2 and 3
switch the display mode, S the section plane, F fits the view, Esc clears the selection, Ctrl+Z and Ctrl+Y undo and
redo, F5 runs Tier 1.

Portable Windows build: `pyinstaller packaging/solidwaves.spec --noconfirm`, then zip `dist/SolidWaves`. The release workflow in
`.github/workflows/ci.yml` builds and tests this zip.

## Running the tests

```
scripts/test.sh core          # under 10 minutes; must pass before a push to main
scripts/test.sh feature       # about 35 minutes; before a release
scripts/test.sh validation    # against measurements and other software; by area, monthly
scripts/test.sh tests/window/test_tool_port.py    # single files or tests
```

Window tests need a display. On a Linux server the script runs them under `xvfb-run`. Every run writes
`reports/test_summary.md`: each test with its numbers, expected value and tolerance.

## Folders

| Folder | What is in it |
|---|---|
| `src/solidwaves/engine/` | The acoustic engine, usable without the window: geometry, Tier 0, 1 and 2, losses, paths, drivers. |
| `src/solidwaves/app/` | The desktop program: window, 3D view, tools, dialogs, results. |
| `tests/` | The test suite, sorted by kind: `physics`, `engine`, `window`, `validation`. Test models in `tests/models`. |
| `validation/` | Tools for checks outside the test suite: Hornresp references, the path-line pictures, stress runs. |
| `packaging/` | The portable build: PyInstaller spec, icon, logo, user guides. |
| `requirements/` | Pinned dependencies. |
| `scripts/` | `test.sh`, the test tiers. |
| `docs/` | Project documents: handover, plans, reports. Private, not part of the public release. |

## Licence

GPL-3.0-or-later, because Gmsh is GPL. See `LICENSE`.
