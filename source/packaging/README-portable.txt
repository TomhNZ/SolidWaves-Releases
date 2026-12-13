SolidWaves, portable Windows build
==================================

Unzip the folder anywhere and run SolidWaves.exe. It needs no installer and no admin rights.

New to SolidWaves? Start with the user guide, guides\SolidWaves_User_Guide.pdf. It builds a ported box step by step,
then shows lines and horns, then describes every function. guides\About_SolidWaves.pdf explains how the engine works.
guides\SolidWaves_Reference_Suite.pdf compares SolidWaves with measurements of 15 published designs.

The 3D view needs OpenGL 3.2 or later. Without it, as over some remote desktops, SolidWaves uses
software rendering from the mesa folder. The view then turns more slowly. ? > About SolidWaves names the renderer.
To force a choice, start SolidWaves.exe --opengl software or SolidWaves.exe --opengl native. Start-up notes go to
%LOCALAPPDATA%\SolidWaves\solidwaves.log and VTK messages to vtk.log in the same folder.

Example designs
---------------
The examples folder holds seven STEP models. File > New project from STEP opens it. Each model has a starter
project of the same name, a .sbox file with the driver, the elements and a Tier 1 result. File > Open project...
opens it. The sections below set each one up from its STEP.
  Sealed_Box.step            Closed box 400 x 500 x 400 mm, 250 mm driver cut-out in the front.
  Ported_Box.step            Box 300 x 400 x 600 mm with a folded 232 x 50 mm slot port. The port panels are
                             separate solids. The import joins them.
  Bandpass_Box.step          6th-order bandpass 400 x 600 x 450 mm. The driver sits on a divider. A 70 mm port
                             joins the chambers, an 80 mm port opens to the outside.
  Transmission_Line.step     Straight line 300 x 1140 x 300 mm with an open top. The driver is 150 mm above the
                             closed end.
  Front_Loaded_Horn.step     Front-loaded horn 324 x 600 x 800 mm. 250 mm driver cut-out in a slanted baffle,
                             300 x 483 mm mouth. Z is up.
  Back_Loaded_Horn.step      Back-loaded horn 300 x 400 x 900 mm for a 6.5 in driver. 144 mm driver cut-out, 4.3 L
                             rear chamber, 264 x 180 mm mouth below the driver. Z is up.
  Compound_Horn.step         Compound horn 324 x 588 x 800 mm. 250 mm driver cut-out in a divider, 300 x 170 mm
                             mouth. Z is up.

The ribbon tabs hold the commands. File and ? sit at the ends of the tab row. To set the floor, open
Elements > Environment and click the design's bottom face in the view. The floor sets the up axis.

Quick test
----------
This test uses Sealed_Box.step. The numbers below are from a run of it in the app.
 1. File > New project from STEP (Ctrl+N). Choose Sealed_Box.step. The Log reports the import. The tree shows Model
    quality: Good.
 2. Elements > Driver (D). Click Driver Library..., click FaitalPRO 10RS350-8 and click Use. The card shows
    Fs 40.0 Hz, Qts 0.37, Vas 44.8 L and Sd 344 cm².
 3. Under Surface selection, click Detected, then the 250 mm cut-out in the list or the view. The tool shows the
    front on +Z: Exterior and Sd = 344 cm², 70 % of the surface. Click Create.
 4. The tree shows Air 1, 61.28 L, as a chamber. Driver 1 has its front on Exterior and its rear on Air 1.
 5. Elements > Environment. It opens on Half space. Click the box's bottom face in the view. The Bottom row
    shows -Y face, 0 mm gap. Click OK.
 6. Analysis > Tier 1 (F5). The status bar shows one progress bar. On the test computer the run took 4 s.
    - The Results title reads "Tier 1 · half space · 10-500 Hz".
    - The impedance peak is at 51 Hz.
    - The Log says Tier 1 is valid below 204 Hz. The red band on the plots starts there.
    - The Tier 0 tab gives the closed box: fc 52.6 Hz, Qtc 0.49, F3 84 Hz.
 7. Ctrl+Z undoes the environment, Ctrl+Y redoes it. Close a tool before you undo.
 8. File > Save project (Ctrl+S) writes one .sbox file. Open it again: the results are back without a new run.

Ported_Box
----------
 1. The driver on the 250 mm cut-out, as in the quick test.
 2. Elements > Port (P). End A: click Detected, then the 232 x 50 mm slot.
 3. End B: the slot's inner end has no closed rim. Click Geometry and turn off the Edges filter. Press S for a
    section and click the end face of the port's inner panel at the back of the box. The plane through it cuts two
    pieces of air. Click the 74.2 cm² piece.
 4. The tool shows the port air, 4.01 L, and the ends 294 mm apart. Click Create. Press S to remove the section.
 5. Elements > Environment. Click the box's bottom face in the view. The Bottom row shows -Z face, and Z is the
    up axis. Click OK.
 6. Elements > Ear. The tool places Ear 1 at 1 m on the driver axis, X 1300 mm. Click OK.
 7. Tier 1: the port is a 380 mm line. Tier 0 gives the Helmholtz tuning at 36.0 Hz. The impedance peaks are at
    23 and 60 Hz.
 8. The Air velocity tab shows the port's peak velocity against the 17 m/s limit.

Bandpass_Box
------------
 1. Elements > Driver, the library entry. Click Geometry, then Axis plane: Y, 300 mm. The plane cuts two pieces of
    air. Click Piece 1, 490.9 cm². The front faces the upper chamber. Click Create.
 2. Elements > Port (P), for the port to the outside. Make it first. Until it exists, the upper chamber counts as
    outside. Shaded view (2). Click the 80 mm bore's wall through the opening in the +Z face. One click takes both
    end loops, 150 mm apart. Click Create.
 3. Elements > Port, for the port between the chambers. Switch the view to wireframe (3). Click the 70 mm bore's
    top rim, then its bottom rim. At each rim the status bar names the Ø70.0 mm loop. The port joins Air 1 and
    Air 2. Click Create.
 4. Elements > Environment. Click the box's bottom face in the view. The Bottom row shows -Y face. Click OK.
 5. Tier 1: impedance peaks at 21, 32 and 90 Hz. Tier 0 gives the outer port's tuning, 42.3 Hz, and the coupled
    tuning of the chambers, 53.3 Hz.

Transmission_Line
-----------------
 1. The driver on the 250 mm cut-out, as in the quick test.
 2. Elements > Boundary (B). Role: mouth. Click Detected, then the 260 x 260 mm opening at the top. Click Create.
 3. Elements > Environment. Click the line's bottom face in the view. The Bottom row shows -Y face. Click OK.
 4. Air 1, 75.62 L, is a 1D line. Tier 1 finds the closed end. No termination is needed. Tier 1 now gives
    impedance peaks at 32, 83 and 215 Hz.
 5. The stuffing zone: Elements > Boundary, role interface. Click Geometry, then Axis plane: Y, 570 mm. Click the
    676.0 cm² piece. Click Create. Air 2, 37.08 L, runs from the closed end to the interface. Air 1, 38.53 L, runs
    from the interface to the mouth.
 6. Right-click Air 2 in the tree > Edit stuffing... Polyester fibre, 8.0 g/L, 20 µm, Stuffed stretch 0 to 100 %.
    Click OK.
 7. Tier 1: the impedance peaks are at 32 and 76 Hz. The stuffing damps the peak at 215 Hz.

Front_Loaded_Horn
-----------------
 1. Elements > Driver, the library entry. Wireframe view (3). Click the rim of the cut-out in the slanted baffle.
    The status bar names it: closed loop, Ø249.9 mm. Click Create. The front drives the horn, the rear the
    14.71 L chamber.
 2. Elements > Boundary, role mouth, Detected: the 300 x 482.7 mm opening. Click Create.
 3. Elements > Environment. Click the horn's bottom face in the view. The Bottom row shows -Z face, and Z is
    the up axis. Click OK.
 4. Tier 1: the horn is a 1616 mm line. The impedance peaks are at 54, 91 and 177 Hz. Tier 1 is valid below 164 Hz.

Back_Loaded_Horn
----------------
 1. Elements > Driver, Driver Library..., Dayton Audio DCS165-4. Click Detected, then the 144 mm cut-out. Sd is
    125 cm², 77 % of the surface. Click Create.
 2. Elements > Boundary, role mouth, Detected: the 264 x 180 mm opening. Click Create.
 3. Elements > Environment. Click the cabinet's bottom face. The Bottom row shows -Z face.
 4. Elements > Boundary, role throat. Click Geometry, then Axis plane: Y, 127 mm. The plane cuts two pieces of air.
    Click the 92.4 cm² piece, the gap over the rear chamber's back panel. Click Create.
 5. Air 1, 71.63 L, is the horn, a 1D line. Air 2, 4.32 L, is the rear chamber.
 6. Tier 1: the horn is a 2300 mm line. The impedance peaks are at 27, 50, 99 and 161 Hz. Tier 0 gives the horn's
    quarter-wave at 37.3 Hz. Tier 1 is valid below 185 Hz.

Compound_Horn
-------------
Follow the user guide, section 4.4: the driver, the mouth, the environment, then Check paths with its proposed
interface.

Results
-------
 - The Results pane has the tabs SPL, Impedance, Excursion, Air velocity, Phase / GD, Time, Line, Crossover,
   Probe, Tier 0 and Polar.
 - Drive sets the voltage for every plot. Ear chooses the listening point. Without an Ear, the listening point
   is 1 m in front of what radiates: a driver, a port or the mouth. Elements > Ear adds another.
 - After a run, edits to drivers, drive, ears and environment re-solve at once.
 - Max SPL on the SPL tab draws the level that Xmax and the port velocity limit allow.
 - Polar: polar plot, sonogram and off-axis curves. Above the accuracy limit the cabinet's diffraction is missing.
 - Results > Export writes FRD, ZMA, CSV tables and plot images.

Stuffing, losses and the model of a space
-----------------------------------------
 - Right-click an air space > Edit stuffing...: box loss QB, the material, its packed density and fibre diameter.
   A chamber takes a filled fraction, a line a stuffed stretch measured from one end.
 - The Port tool has Port loss Q (QP).
 - Right-click an air space > Model: Automatic, Chamber, 1D line or Tier 2 (FEM).
 - Motor proxy and cone volume belong to the driver library entry, under Mounting.

Large and multi-path models
---------------------------
 - Analysis > Check paths (Ctrl+P) shows each air space as Tier 1 models it, as a line or a chamber, and why. It
   draws each path's centreline in the space's colour, with the driver taps, closed ends and openings.
 - Where a line's flow splits into parallel paths it marks the fork in red and proposes interfaces. Tick them and
   click the Add button below them. This is one undo step, and Check paths runs again.
 - Tier 1 does not run while a setup error such as a fork is open.
 - Elements > Brace: a plate of panel material in the air. Keep it, ignore it, or ignore it and count it as a
   loss. Detected plates are listed in the tree. Right-click to define them.
 - Analysis > Simulation settings: the frequency range, the braces, the air, and the Tier 2 mesh and solver. A
   Tier 1 run estimated above 5 min opens a dialog with the estimate and options for that run.
 - File > Replace geometry... (Ctrl+R) loads a new export of the cabinet and keeps the elements. User guide,
   section 8.3.

Tier 2
------
 - Analysis > Tier 2 solves all air spaces in 3D with FEM. To solve one space as FEM, set it to Tier 2 in its
   Model menu and run Tier 1.
 - The Tier 2 window measures each FEM group first: mesh points, memory and time. Rows appear as groups finish.
 - The auto mesh size stays under 150,000 mesh points per group. Run is disabled when the memory needed is above
   75 % of the free memory. A larger mesh size then lowers it.
 - Projects saved by an earlier version open in this one. The Log names each setting that changed.

Intel MKL for the fast Tier 2 solver
------------------------------------
With Intel oneMKL 2026 installed, Tier 2 uses the PARDISO solver and runs several times faster. Without it, Tier 2
uses SuperLU, with the same results. Intel's licence does not let SolidWaves ship MKL. SolidWaves downloads nothing.
 1. Analysis > Simulation settings > Tier 2. Click Get Intel MKL... to open Intel's download page.
 2. Install oneMKL 2026 for Windows with its default settings.
 3. Restart SolidWaves. The Fast solver row reads "PARDISO, with Intel MKL."
 4. MKL in another folder: click Locate MKL... and choose the folder with mkl_rt.3.dll.
The user guide, section 1.5, "Install Intel MKL for PARDISO", has the details.

Driver library
--------------
Tools > Driver library. It holds FaitalPRO 10RS350-8 and 10RS350-4, Lavoce SAF184.03 and five Dayton Audio drivers:
DCS165-4, SS8-22, SS10-22, ODEUM Apollo 12LF and Apollo 18N. The generic 15" and 18" examples are not real drivers.
Import... reads WinISD .wdr, DATS and CLIO .txt exports, Hornresp records and Dayton Audio packages.

View, mouse and keys
--------------------
 - Double-click a pane's title bar to fill the window with it. Double-click again to go back. Drag the dividers to
   resize the panes.
 - Mouse: middle-drag turns the view. Shift+left-drag or Ctrl+middle-drag pans. The wheel zooms about the cursor. A
   left click picks. File > Settings > Controls sets the buttons, the zoom direction and the zoom step.
 - Keys: 1, 2 and 3 for the display modes. S for the section, F to fit, Esc to clear the selection. Ctrl+1 to
   Ctrl+7 for the standard views, Ctrl+8 for normal to. D, B and P open Driver, Boundary and Port. F5 runs Tier 1.
 - Tab steps to the next edge under the cursor while picking. File > Settings sets the edge pick sensitivity.
 - The status bar shows the model coordinates under the mouse.
