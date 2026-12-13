# SolidWaves User Guide
<!-- subtitle: Version 0.1 beta, December 2026 -->

<!-- part: Part 1. A first design -->

## 1. Welcome

SolidWaves simulates a loudspeaker enclosure from its CAD model. You import a STEP file of the cabinet. You click the
driver, the port and the openings on the real geometry. SolidWaves measures the air inside and computes the response.

### 1.1 About this guide

This guide is for loudspeaker designers who know a CAD program such as SolidWorks and the basics of enclosure design:
Thiele/Small values, ports, horns and stuffing. It needs no knowledge of numerical methods.

| Part | Chapters | Content |
|---|---|---|
| Part 1. A first design | 1 to 6 | Install SolidWaves, build a ported box step by step, then lines and horns. Prepare your own STEP file. Troubleshooting. |
| Part 2. Reference | 7 to 14 | Each function in detail: picking surfaces, files, tools, runs, results, crossover, measurements and settings. |
| Quick reference | 15 | Each task with its command and the section that describes it. |
| Change log | 16 | The public versions. |

Two more documents are in the folder `guides`. About SolidWaves explains how the engine works and states its accuracy
and its limits. The SolidWaves Reference Suite compares SolidWaves with measured designs.

Conventions:
- **Bold** names a button, a field or a tab as the app shows it.
- A path such as Analysis > Tier 2 means the ribbon tab Analysis, then the command Tier 2.
- Shortcuts are in brackets: Check paths (Ctrl+P).
- Steps are numbered. The text after a step says what you see.
- A note box marks a limit or a point that needs care.

### 1.2 The three tiers

SolidWaves computes in three tiers. **Tier 0** gives textbook values, such as the box tuning. **Tier 1** models each
air space as a chamber or a 1D line and runs in seconds. It is valid up to a limit set by the size of the cabinet.
The plots mark that limit with a red band. **Tier 2** solves the air inside in 3D with FEM, so it also holds above that
limit. Chapter 10 describes the runs.

> **Limits of version 0.1 beta.** The outside is modelled as pistons in both tiers. The cabinet's diffraction and the
> baffle step are not modelled. Panel flex and leaks are not modelled. About SolidWaves gives the accuracy limits in
> chapter 6 and the known limitations in chapter 8. Results can be wrong for designs unlike those tested. Check them against a measurement before you build.

### 1.3 System needs

- Windows, 64-bit.
- The 3D view needs OpenGL 3.2 or later. On computers without OpenGL 3.2, SolidWaves uses software rendering. The view
  then turns more slowly.
- Memory: Tier 1 needs little. The Tier 2 window shows the memory each run needs before it starts. A Tier 2 run of a
  large design can need several GB.
- Optional: Intel oneMKL 2026 for the fast Tier 2 solver, as described in section 1.5.

### 1.4 Unzip and start

1. Unzip `SolidWaves-portable-windows.zip` anywhere. It needs no installer and no admin rights.
2. Run `SolidWaves.exe`. On the first start, Windows SmartScreen may warn about an unknown app, as the build is not
   code-signed. Click More info, then Run anyway.
3. The window opens maximised. The folder `examples` holds the example designs. This guide uses them.

| File | Design |
|---|---|
| `Sealed_Box.step` | Closed box, 250 mm driver. |
| `Ported_Box.step` | Box with a folded slot port. Used in chapter 3. |
| `Bandpass_Box.step` | 6th-order bandpass. |
| `Transmission_Line.step` | Straight transmission line, open at the top. Section 4.1. |
| `Front_Loaded_Horn.step` | Front-loaded horn, 250 mm driver. Section 4.2. |
| `Back_Loaded_Horn.step` | Back-loaded horn, 6.5 in driver. Section 4.3. |
| `Compound_Horn.step` | Compound horn, 250 mm driver. Section 4.4. |

Each design has a starter project of the same name, such as `Ported_Box.sbox`. It holds the finished definition and
a Tier 1 result. Open one with File > Open project... (Ctrl+O) to see the results without a run.

? > About SolidWaves names the version, the build and the renderer of the 3D view. The window title names the build
too, such as build-a1b2c3d. Give the build when you report a problem.

### 1.5 Install Intel MKL for PARDISO, the fast Tier 2 solver

Tier 2 solves faster with PARDISO, a solver in Intel's oneMKL library. MKL is free, but Intel's licence does not let
SolidWaves ship it. You install it yourself, once. Without it, Tier 2 uses SuperLU. SuperLU gives the same results
and takes longer. SolidWaves never connects to the internet. It downloads nothing itself.

1. In SolidWaves, open Analysis > Simulation settings and the Tier 2 tab. The **Fast solver** row reads "SuperLU.
   Intel MKL not found. With it, PARDISO solves Tier 2 several times faster."
2. Click **Get Intel MKL...**. Your browser opens Intel's oneMKL download page.
3. Choose oneMKL 2026 for Windows, the stand-alone installer. SolidWaves needs its runtime file `mkl_rt.3.dll`.
   Intel may ask you to sign in, and may offer an online and an offline installer.
4. Run the installer with its default settings. It installs to `C:\Program Files (x86)\Intel\oneAPI`. The files
   SolidWaves needs are in `oneAPI\mkl\<version>\bin`.
5. Restart SolidWaves.
6. Open Simulation settings > Tier 2 again. The Fast solver row now reads "PARDISO, with Intel MKL." Hover over it to
   see the folder found. The Get Intel MKL... button is gone.

If you installed MKL in another folder, click **Locate MKL...** and choose the folder that holds `mkl_rt.3.dll`, or
any folder above it. SolidWaves searches below it and keeps the folder for later sessions. If none is found, a
message says "No complete Intel MKL found in" the folder.

The Fast solver row names other problems:

| Fast solver row | What to do |
|---|---|
| The Intel MKL found is not oneMKL 2026. | An older MKL is installed. Install oneMKL 2026 beside it. |
| Intel MKL found, but files are missing: ... | The folder lacks the files named. Install oneMKL 2026 again, or locate a complete one. |

To see which solver a run uses, look at the Tier 2 window's **Solver** row. It reads "PARDISO." or "SuperLU. Faster
with Intel MKL: Settings > Tier 2." Each Tier 2 run starts with a Log line such as "Tier 2 solver: PARDISO." With
SuperLU the line adds why PARDISO was not used. Simulation settings > Tier 2 > **Self-check** also names the solver.

## 2. The window

![The window after File > New project from STEP on Ported_Box.step](images/window.png)

The window has a ribbon at the top and four panes.

- **Ribbon.** File sits at the left end of the tab row, ? at the right end. The tabs hold the commands: Elements,
  Analysis, Results, Crossover and Tools.
- **3D Model.** The cabinet. The bar at the top of the view sets the display mode, the section and the paths. The
  label at the bottom left names the display mode and any section.
- **Acoustic Elements.** The project tree. It lists the geometry with its Model quality, the air spaces and the
  elements you define. A tool opens in this pane when you click a ribbon command. It has Create or OK, and Cancel.
- **Analysis.** Five tabs. Workflow lists the stages and their state. Selection shows what you clicked. Log is the
  summary of each run and each warning. Paths shows the result of Check paths. Analysis lists the runs, numbered.
- **Results.** The plots of the last run, one tab each.

The status bar at the bottom names the edge or face under the mouse, the selection and the model's size. While a run
is going it shows one progress bar and a Stop button.

Drag the dividers to resize the panes. Double-click a pane's title bar to fill the window with it. Double-click again
to go back. The window opens maximised. Restored to a smaller size, it opens at that size and place next time.

### 2.1 The ribbon

| Tab | Commands |
|---|---|
| File | New project from STEP..., Open project..., Open recent, Save project, Save project as..., Replace geometry..., Settings..., Exit. |
| Elements | Undo, Redo, Boundary, Driver, Passive radiator, Port, Brace, Environment, Ear. |
| Analysis | Check, Check paths, Tier 0, Tier 1, Tier 2, Simulation settings, Stop. |
| Results | Export, Image, Section plot. |
| Crossover | Signal chain, 2-way, 3-way, DSP settings, Bypass DSP, Export DSP. |
| Tools | Driver library. |
| ? | About SolidWaves. It names the version, the build and the renderer of the 3D view. |

Each button's tooltip gives its shortcut and what it does. Right-click the Driver button to open the driver library
directly.

### 2.2 The tree and the Analysis tabs

**The Acoustic Elements tree** lists the project in folders. Geometry holds the STEP file, its bodies, faces and
panels, the 2.5D check and Model quality. Air domains holds every air space with its volume, its surfaces and its
model. Further folders hold the Boundaries, the Drivers, the Enclosure with ports and braces, the Environment and the
Observers with the ears. A green tick, a blue note, an orange warning or a red error sits at the end of a row. Hover
over it to read the reason. Section 9.12 lists the right-click menus.

| Tab | Content |
|---|---|
| Workflow | The stages of the project: import, model check, elements, Tier 0, Tier 1 and the Tier 2 rows. Each shows its result. |
| Selection | The face clicked last: type, area, centre, normal and extent. |
| Log | One line per run, result, reuse, failure or check that needs your action. |
| Paths | The Check paths panel. See section 9.11. |
| Analysis | The runs, side by side. See section 11.4. |

![The Workflow tab after a Tier 2 run: one row per stage](images/ref_workflow_tab.png)

### 2.3 The 3D view

The bar at the top of the 3D view, from left to right:

| Button | What it does |
|---|---|
| Fit all (F) | Fits the model into the view. |
| Isometric (Ctrl+7) | The isometric view. The arrow beside it offers Front, Back, Left, Right, Top and Bottom: Ctrl+1 to Ctrl+6. |
| Normal to (Ctrl+8) | Looks straight at the selected face. Again: from the other side. No face: Top. |
| Perspective | Perspective on or off. Off is a parallel projection. |
| Shaded with edges, Shaded, Wireframe | The display mode: keys 1, 2 and 3. |
| Section (S) | Opens the section tool. Again: removes the section. |
| Origin and axes | The X, Y and Z triad at the model's origin. |
| Paths | The centrelines of the air spaces. The arrow adds Pressure or Velocity along them. |
| Hidden faces | Shown when faces are hidden. A click shows them all again. |

The standard views follow the model's up direction, which the floor sets, section 9.8. Isometric puts a defined mouth,
else a driver facing out, on the left-hand face.

The section tool opens as a second bar. Choose Face and click a flat face, or choose the Front, Top or Right plane.
Move the plane with the slider, the value in mm or the drag arrow in the view. Flip shows the other side. The tick or
Enter keeps the section. The cross or Esc goes back to the section as it was.

![The section tool on the Right plane. The arrow in the view drags the plane](images/ref_section_tool.png)

A right-click in the view without dragging offers Fit all, Normal to this face, Hide face and Show hidden faces.
Results > Image saves the 3D view as a PNG. Plot underneath adds one result plot below the view at the same width, as
it shows in the Results pane. Only plots with data are offered. The choice is kept for the session.

### 2.4 Mouse and keys

| Action | How |
|---|---|
| Turn the view | Middle-drag |
| Pan | Shift + left-drag, or Ctrl + middle-drag |
| Zoom | Wheel, toward the cursor |
| Pick a face, an edge or an opening | Left click |
| Add to the selection, or remove an item | Ctrl+click |
| Hide the face in front | Alt+click |
| Next item under the cursor while picking | Tab |
| Clear the selection | Esc. Again: close the section tool, then end Isolate. |
| Confirm the open tool or the section | Enter |
| Detected or Geometry, with a tool open | 1, 2 |
| Display modes | 1, 2 and 3: shaded with edges, shaded, wireframe |
| Section, fit | S, F |
| Standard views | Ctrl+1 to Ctrl+7: Front, Back, Left, Right, Top, Bottom, Isometric. Ctrl+8: normal to the selected face. |
| Driver, Boundary, Port tools | D, B, P |
| Tier 1, Check paths | F5, Ctrl+P |
| New project from STEP, open, save, save as | Ctrl+N, Ctrl+O, Ctrl+S, Ctrl+Shift+S |
| Replace geometry, exit | Ctrl+R, Ctrl+Q |
| Undo, redo | Ctrl+Z, Ctrl+Y. Close a tool before you undo. |
| Delete the selected elements in the tree | Del |
| Rename the selected analysis | F2 |

The mouse follows SolidWorks. A left-drag without Shift does not move the view. File > Settings > Controls changes the
buttons and the zoom, section 14.1.

## 3. Your first design: a ported box

This chapter builds a complete project on `examples\Ported_Box.step`. The box is 300 × 400 × 600 mm. It has a 250 mm
driver cut-out and a folded slot port of 232 × 50 mm. The numbers below come from a run of these steps in the app.
Run times differ from computer to computer.

You define four things:

| Element | What it tells SolidWaves |
|---|---|
| Driver | Which driver sits on which cut-out, and which way it faces. |
| Port | The duct between the box and the outside, by its two ends. |
| Environment | The floor under the box. It sets the up direction too. |
| Ear | Where you listen. |

SolidWaves finds the air spaces by itself. Each space is closed by the cabinet walls and the elements you define.

### 3.1 Import

1. Click File > New project from STEP... (Ctrl+N). The file dialog opens on the `examples` folder.
2. Choose `Ported_Box.step` and click Open.

SolidWaves loads the model and runs the model check, chapter 5. You see:
- The box in the 3D view. The Log reports the import: 1 solid, 21 faces.
- The tree lists the geometry. **Model quality** reads Good.
- The Workflow tab finds 2 openings: the driver cut-out and the port slot.

![The tree after import. Model quality is Good](images/pb01_import.png){small}

If Model quality is not Good, see chapter 5 before you go on. For your own design, prepare the STEP file as chapter 5
describes.

### 3.2 The driver

1. Click Elements > Driver (D). The Driver tool opens in the right pane.
2. Click **Driver Library...**. The library window lists the drivers. Click FaitalPRO 10RS350-8, then **Use**.

   ![The driver library with FaitalPRO 10RS350-8 selected](images/pb02_library.png){small}

   The tool's card shows the key values: Fs 40.0 Hz, Qts 0.37, Vas 44.8 L, Sd 344 cm² and Xmax 7.4 mm.
3. Under Surface selection, click **Detected**. The list holds the openings the model check found.
4. Click "circular Ø250.0 mm 490.9 cm², facing +X" in the list. You can also click the cut-out in the view.

   The view shows the driver on the cut-out, with its motor and an arrow for its front. The line under the list
   reads "Front +X · Rear -X". Its tooltip says what lies in front of each side. **Flip driver** swaps the sides.
5. Check Sd against the cut-out: 344 cm² covers 70 % of the surface.
6. Click **Create**.

![The Driver tool with the cut-out from the Detected list. The arrow shows the front](images/pb03_driver.png)

The tree now lists Driver 1. Until the port exists, the open slot joins the box to the outside. Front and rear are one
air space, and the Log warns that the driver is in free air. The port in the next step separates them.

### 3.3 The port

A port has two ends. End A opens to the outside. End B opens into the box. SolidWaves takes the air between them as
the port.

1. Click Elements > Port (P). The Port tool opens on End A.
2. **End A.** Click **Detected**, then "rectangular 232.0 x 50.0 mm" in the list. The view labels the slot A, and the
   tool moves on to End B.

   ![End A taken from the Detected list. The tool has moved on to End B](images/pb05_port_end_a.png)

3. **End B.** The slot ends inside the box at the end of an inner panel. That end has no closed rim to click. Click
   **Geometry**. Turn off the **Edges** filter, so a click takes a face.
4. Press S for a section and turn the view until you see the end of the inner panel. Click its narrow end face.

   The plane through that face cuts two pieces of air. The tool lists them: Piece 1, 836.0 cm², is the box. Piece 2,
   74.2 cm², is the port.

   ![End B: the face plane through the end of the inner panel and its two pieces of air](images/pb06_port_end_b.png)

5. Click Piece 2 in the list or in the view.

   The tool shows End A 116.0 cm² to the Exterior and End B 74.2 cm² into Air 1. The port air is Air 2, 4.01 L. The
   ends are 294 mm apart.
6. Click **Create**. Press S again to remove the section.

![The port, ready to create. End A and End B are labelled in the view](images/pb07_port.png)

### 3.4 Environment: the floor

The environment is the space the box radiates into. A box on the floor radiates into half space.

1. Click Elements > Environment. The tool opens on **Half space**. Its Bottom row waits for a click.
2. Turn the view so you see the box's bottom face. Click it.

   The Bottom row shows "−Z face" and 0 mm gap. The floor appears as a grid under the box.
3. Click **OK**.

![The Environment tool with the floor under the box](images/pb08_environment.png)

The floor also sets the model's up direction, here +Z. Section 9.8 explains it.

### 3.5 The ear

The ear is the listening point for the SPL, phase and time plots.

1. Click Elements > Ear. The tool places Ear 1 at 1 m on the driver axis: X 1300 mm.
2. To move it, type X, Y and Z, or change the distance and click **In front of the source**.
3. Click **OK**.

![The Ear tool. The dot at the left of the view is the ear](images/pb09_ear.png)

### 3.6 Check paths

Check paths solves the air flow on a coarse mesh and shows how Tier 1 will model each space.

1. Click Analysis > Check paths (Ctrl+P).

The Paths tab opens and lists:
- **Air 1**, 48.5 L, a chamber: one opening, a lumped volume.
- **Air 2**, 4.0 L, the port: a bent duct of 0.38 m.

The view draws the port's centreline in the space's colour. Each row has a coloured square. The same colour marks the
space in the tree and in the view. The Log gives the time the check took.

![Check paths: the chamber and the port's centreline](images/pb10_check_paths.png)

Where a line branches or forks, Check paths proposes interfaces. Section 4.4 shows one.

### 3.7 Tier 1

1. Click Analysis > Tier 1 (F5).

The status bar shows one progress bar. The Log gives the estimate first and the time at the end. Here the run took
11 s. The plots fill in the Results pane.

![After Tier 1: the SPL at Ear 1. The port's line shows through its see-through ends](images/pb11_tier1.png)

The title row of the Results pane names the run: "Tier 1 · half space · 10-500 Hz". **Drive** sets the voltage,
2.83 V by default. **Ear** chooses the listening point. **Up to date** says the plots match the model.

### 3.8 Reading the results

Double-click the Results title bar to fill the window with the plots. Double-click again to go back. Section 11.3
describes every tab.

**SPL.** The white curve is the total at the ear. The dashed curves are the driver and the port on their own. The
marks along the bottom name the features: the port tuning, the baffle step and the first mode of the box. The port's
pipe resonance and the floor notch at Ear 1 lie near 500 Hz.

The red band, "Accuracy limit 212 Hz", starts where Tier 1 loses accuracy. Here the box's size sets it. The Log says
"Tier 1 is valid below 212 Hz." Section 11.2 lists the bands.

![SPL: the total, the driver and the port](images/pb12_spl.png)

**Impedance.** Two peaks mark a ported box. Here they are at 23 Hz and 60 Hz. The dip between them is near the port
tuning. The note at the bottom gives the minimum: 5.36 Ω at 302 Hz.

![Impedance and phase of Driver 1](images/pb13_impedance.png)

**Excursion.** The cone's peak excursion at the drive voltage, with Xmax as a dotted line. At 2.83 V the excursion is
2.6 mm at 10 Hz. The note says Xmax is reached at 8.0 V.

![Excursion against Xmax](images/pb14_excursion.png)

**Air velocity.** The peak air velocity in the port at the drive voltage. Here it peaks at 3.2 m/s near 33 Hz. The
limit, 17 m/s, is off the scale. The note at the bottom says the port first reaches it at 15.0 V. A port above the
limit makes noise.

![Air velocity in the port at 2.83 V](images/pb21_air_velocity.png)

**Line.** The area of each line along its length. For this box it is the port, from End B to End A. Its area runs from
74 cm² at the inner end to 184 cm² where the slot turns. **Show in 3D view** draws the same along the path.

![The Line tab: the port's area along its length](images/pb15_line.png)

**Tier 0.** The textbook values with their formulas. This box is a vented box of 48.5 L tuned to 36.0 Hz. The
port's pipe resonance is at 452 Hz.

![Tier 0: the box alignment and the indicators](images/pb16_tier0.png)

**Phase / GD** shows the phase or the group delay at the ear, for the total and each source. **Time** shows the
impulse, the step or the spectral decay at the ear. Both take out the time of flight to the nearest source. The note
at the bottom gives it.

![Phase / GD: the phase at Ear 1](images/pb22_phase.png)

![Time: the impulse response at Ear 1](images/pb23_time.png)

### 3.9 Tier 2: when and how

Use Tier 2 when the frequencies you care about lie above the Tier 1 accuracy limit. Use it too when the air spaces
have shapes a line or a chamber does not describe well.

1. Click Analysis > Tier 2. A window meshes the air and times one solve before the run. It shows the mesh points, the
   memory and the estimated time.

   ![The Tier 2 window before the run: one FEM group, its mesh, memory and time](images/pb17_tier2_popup.png)

2. Check the Peak memory line against the free memory it names.
3. Click **Run**.

On Ported_Box the box and the port are one FEM group of 33,761 mesh points and 1.0 GB. The window estimated 9 s. The
run took 12 s with PARDISO. The Results title then reads "Tier 2: all air spaces 10-500 Hz · half space".

> **Memory.** A run that needs more than the memory cap, 75 % of the free memory by default, is refused. The window
> then says so in red and Run is greyed. Section 10.3 gives the ways out.

Tier 2 solves the air inside the box. The radiation outside is still Tier 1, so its limit stays: "Radiation is valid
below 212 Hz." The two impedance peaks stay at 23 and 61 Hz. Tier 2 adds a peak at 320 Hz from the box's first
standing wave. Tier 1 models the box as a chamber and does not have it.

The Analysis tab lists the runs. Every run adds a numbered row, saved with the project. A green tick marks the row
that matches the model as it is now: one for Tier 1 and one for Tier 2. Click a row to show its results.

![Tier 2: the box's standing wave appears near 320 Hz. The Analysis tab lists both runs](images/pb18_tier2.png)

### 3.10 Saving

1. Click File > Save project (Ctrl+S).
2. Choose a folder and a name, and click Save.

SolidWaves writes one `.sbox` file. It holds the STEP model, the definition, the settings and the results. Open it
with File > Open project... (Ctrl+O). The curves are back without a new run. `examples\Ported_Box.sbox` is this
project, ready made, with its Tier 1 result.

![The File menu](images/pb20_file_menu.png)

## 4. Defining other designs

A line or a horn needs more than a box. Tier 1 must know where each line starts and ends. You tell it with boundaries.
Click Elements > Boundary (B) and choose a **Role**:

| Role | What it means for the model |
|---|---|
| mouth | The open end of a horn or line. It radiates to the outside. |
| throat | Where a chamber meets a horn or line. The line starts here. |
| interface | A cut between two air spaces. Each part keeps its own model. |
| cap | Closes an opening like a cabinet wall. |

You do not define closed ends. Tier 1 finds each closed end from the air flow. You do not choose lines and chambers
either. Tier 1 decides from the openings and boundaries of each space. To force another model, right-click the air
space in the tree > Model.

The steps below use the same driver tool and environment as section 3. Only what is new is shown.

### 4.1 Transmission line

`Transmission_Line.step` is a straight line 300 × 1140 × 300 mm, open at the top. The 250 mm driver sits 150 mm above
the closed end.

1. **Driver.** As in section 3.2, on the Ø250 mm cut-out from the Detected list.
2. **Mouth.** Click Elements > Boundary (B). Set **Role** to mouth.
3. Click **Detected**, then the 260 × 260 mm opening at the top. The tool shows it lies between Exterior and Air 1.
4. Click **Create**.

   ![The Boundary tool with role mouth on the opening at the top](images/tl01_mouth.png)

5. **Environment.** Click the bottom face, as in section 3.4.
6. Click Analysis > Check paths (Ctrl+P).

Check paths shows Air 1, 75.6 L, as one closed line of 1.13 m. The view draws the route of the air from the driver's
rear, the red dot, to the mouth at the top. The driver sits 0.15 m above the closed end. Tier 1 counts that stretch
too. The legend in the Paths tab names each mark.

![Check paths on the line: the route from the driver's rear to the mouth](images/tl02_check_paths.png)

Tier 1 gives impedance peaks at 32, 83 and 215 Hz. Tier 1 is valid below 188 Hz.

#### A stuffing zone

Stuffing in a TL often fills only part of the line. To stuff a part, split the air with an interface. Each part is
then its own air space with its own stuffing.

1. Click Elements > Boundary (B). Set **Role** to interface.
2. Click **Geometry**, then **Axis plane**. Choose Y and type 570 mm, half way up the line.

   The plane cuts one piece of air, 676.0 cm².
3. Click the piece. The tool shows it lies between Air 1 and Air 2.

   ![An interface across the line at y = 570 mm](images/tl03_interface.png)

4. Click **Create**.

   Until Check paths runs again, the view draws the old lines faded. The Paths tab says "Out of date. The
   definition changed since this check. Check again."

   ![After Create: the lines of the old definition drawn faded. The Paths tab says they are out of date](images/tl08_paths_stale.png)

5. Click Analysis > Check paths (Ctrl+P).

Check paths now shows two spaces on one line. Air 2, 37.1 L, runs from the closed end to the interface and holds the
driver tap. Air 1, 38.5 L, runs from the interface to the mouth. Both lie on one acoustic line, so they share its
colour.

![Check paths after the interface: Air 2 at the closed end, Air 1 up to the mouth](images/tl04_after_interface.png)

6. Right-click **Air 2** in the tree and click **Edit stuffing...**.

   ![Right-click an air space > Edit stuffing...](images/tl05_menu.png)

   The window shows the material, its packed density and the fibre diameter. The default is polyester fibre at
   8.0 g/L with 20 µm fibres. For a line, **Stuffed stretch** sets the part of the space that is filled. It is
   measured from the element in **Measured from**. The default, 0 to 100 %, fills all of Air 2.

   ![Edit stuffing for Air 2, a line](images/tl06_stuffing.png){small}

7. Click **OK**.
8. Click Analysis > Tier 1 (F5).

The closed half of the line is now stuffed. The peak at 32 Hz drops from 74 Ω to 43 Ω. The second peak moves from
83 Hz to 76 Hz and drops from 46 Ω to 22 Ω. The peak at 215 Hz is gone.

![Impedance with Air 2 stuffed](images/tl07_impedance.png)

`examples\Transmission_Line.sbox` is this project, the interface and the stuffing included, with its Tier 1
result.

> **A stuffing tool is in development.** Until it arrives, a stuffing zone is an interface and Edit stuffing... on the
> space it creates.

### 4.2 Front-loaded horn

`Front_Loaded_Horn.step` is 324 × 600 × 800 mm, exported Z-up. The 250 mm driver sits in a slanted baffle. Its front
drives the horn. Its rear closes a 14.7 L chamber.

**The throat.** The throat is where the horn begins. In this design the driver's front opens straight into the horn,
so the driver is the throat. You need no Throat boundary. Where a design has a chamber in front of the driver, place a
**throat** where that chamber meets the horn. The chamber then becomes a lumped volume, and the horn line starts at
the throat.

1. **Driver.** The cut-out is inside the cabinet, so it is not in the Detected list. Click Elements > Driver (D),
   choose FaitalPRO 10RS350-8 from the library and click **Geometry**.
2. Switch to wireframe (3). Move the mouse over the cut-out's rim until it lights. The status bar names it: "closed
   loop, Ø249.9 mm". If another edge lies under the cursor, press Tab.
3. Click the rim.

   The side line reads "Front: Exterior +Z · Rear: Air 1". The horn joins the outside through the mouth. Until the
   mouth exists, the horn counts as Exterior. The rear faces the closed chamber.

   ![The driver on the rim of the cut-out in the slanted baffle. The status bar names the rim](images/flh01_driver.png)

4. Click **Create**.
5. **Mouth.** Boundary, role mouth, Detected: the 300 × 482.7 mm opening. Click **Create**.
6. **Environment.** Click the horn's bottom face. The Bottom row shows −Z face, and Z becomes the up axis.
7. Click Analysis > Check paths (Ctrl+P).

Check paths finds two spaces. Air 1, 116.0 L, is the horn: a closed line of 1.54 m to the mouth. The driver's front is
tapped 0.15 m from its closed end, a short dead end behind the throat. Air 2, 14.7 L, is the rear chamber.

![Check paths on the front-loaded horn](images/flh03_check_paths.png)

Tier 1 measures the horn as a line of 1616 mm. It gives impedance peaks at 54, 91 and 177 Hz. Tier 1 is valid
below 164 Hz. The Line tab shows the horn's area along its length, from the closed end past the driver to the mouth.
`examples\Front_Loaded_Horn.sbox` is this project with its Tier 1 result.

![The Line tab: the area of the front-loaded horn](images/flh05_line.png)

### 4.3 Back-loaded horn

`Back_Loaded_Horn.step` is 300 × 400 × 900 mm, exported Z-up. A 6.5 in driver sits at the top of the front baffle.
Its front radiates straight out. Its rear fills a small chamber behind it. The chamber opens over its back panel into
a folded horn of about 2.3 m. The mouth is 264 × 180 mm, at the bottom of the front baffle. The horn widens at every
stage, from 35 mm at the throat to 180 mm at the mouth. Its two dividers lean, so each leg widens along its length.

**The throat.** Here the throat matters. Without it, the chamber and the horn are one air space. Tier 1 would model
them as one line and miss the chamber's role as a low-pass filter. The throat cuts the air where the chamber meets the
horn. The chamber becomes a lumped volume, and the horn line starts at the throat.

1. **Driver.** Click Elements > Driver (D). Choose Dayton Audio DCS165-4 in the library: Fs 35.7 Hz, Qts 0.34, Vas
   11.0 L, Sd 125 cm². Click **Detected**, then the Ø144 mm cut-out. The front faces the Exterior. Click **Create**.
2. **Mouth.** Boundary, role mouth, Detected: the 264 × 180 mm opening. Click **Create**.
3. **Environment.** Click the bottom face. Z becomes the up axis.
4. Click Analysis > Check paths (Ctrl+P).

   Check paths shows one air space, Air 1, 70.7 L. It is one driver-fed line of 2.35 m from the driver to the mouth.
   The chamber is just the start of that line.

   ![Before the throat: the chamber and the horn are one space, seen from the side](images/blh01_before_throat.png)

5. **Throat.** Click Elements > Boundary (B). Set **Role** to throat.
6. Click **Geometry**, then **Axis plane**. Choose Y and type 127 mm. This plane runs through the chamber's back
   panel. It cuts two pieces of air: 1811.0 cm² below the chamber and 92.4 cm² above the panel.
7. Click the 92.4 cm² piece, the 35 mm gap over the panel. The tool shows it lies between Air 1 and Air 2.

   ![The throat: the 92.4 cm² piece over the chamber's back panel](images/blh02_throat.png)

8. Click **Create**, then run Check paths again.

Check paths now shows two spaces. Air 2, 4.3 L, is the rear chamber, a lumped volume. Air 1, 66.4 L, is the horn:
a line of 2.21 m between the throat and the mouth.

![Check paths with the throat: the chamber and the horn line](images/blh03_check_paths.png)

![The Line tab: the horn's area from the throat to the mouth](images/blh07_line.png)

Tier 1 measures the horn as a line of 2295 mm, with a quarter-wave of 37 Hz. Its area rises from 92 cm² at the
throat to 536 cm² at the mouth. The spikes in the Line tab are the turns of the fold. It gives impedance peaks at 27, 52,
102 and 160 Hz. Tier 1 is valid below 185 Hz. The SPL plot shows the driver and the mouth on their own, and their total.
`examples\Back_Loaded_Horn.sbox` is this project, throat included, with its Tier 1 result.

![SPL of the back-loaded horn](images/blh05_spl.png)

### 4.4 Compound horn

`Compound_Horn.step` is 324 × 588 × 800 mm, exported Z-up. The 250 mm driver sits in an inner divider. Its rear feeds
a long folded path to the mouth. Its front feeds a short closed branch that joins the long path just before the mouth.

After import the tree lists the divider as Detected plate 1. It is no brace. The entry goes once the driver and the
mouth are defined.

1. **Driver.** The cut-out is in the divider, inside the cabinet. Click Geometry and click its rim in wireframe, as in
   section 4.2. The status bar names it: "closed loop, Ø249.9 mm". The front faces −Y. Click **Create**.
2. **Mouth.** Boundary, role mouth, Detected: the 300 × 170 mm opening. Click **Create**.
3. **Environment.** Click the bottom face. Z becomes the up axis.
4. Click Analysis > Check paths (Ctrl+P). It finds one air space, Air 1, 127.1 L. It is a closed line of 1.61 m to
   the mouth, with both driver sides tapped on it.

> The motor proxy sits in the long path, so its size counts. Enter the datasheet's magnet size in the library entry
> when you have it.

**The interface Check paths proposes.** Where the flow splits into two paths, Tier 1 needs an interface to tell the
paths apart. Check paths finds the branch and proposes one, ticked: "branch as a path". The branch is 27.4 L and
495 mm long and holds the driver's front.

5. In the Paths tab, click the row "branch as a path". The view shows the cut in yellow, on the plane z = 192 mm.

   ![Check paths proposes an interface for the front branch. The cut shows in yellow](images/ch01_proposal.png)

6. Click **Add 1 ticked interface**.

The interface, Cut, is added in one undo step, and Check paths runs again. Now there are two lines. Air 1, 91.3 L, is the long path of 1.59 m to the mouth. Air 2, 35.8 L, is the front branch of 0.60 m
from its closed end to the Cut.

![The two air spaces after the interface](images/ch02_after_add.png)

Tier 1 also runs without the cut, with the branch as part of one closed line. The cut models the branch as a line of
its own and follows the air more closely. Tier 1 gives impedance peaks at 30, 54 and 119 Hz. Tier 1 is valid below
165 Hz. `examples\Compound_Horn.sbox` is this project, Cut included, with its Tier 1 result.

A fork, where a line splits into parallel paths, gets proposed interfaces the same way. Section 9.11 describes it.

## 5. Preparing a STEP in CAD and the model check

SolidWaves reads the air from the cabinet's solid. A clean model gives clean air spaces.

### 5.1 In your CAD program

- **One solid.** Export the cabinet as one solid. Panels as separate bodies are joined on import where they touch.
  In Ported_Box the port panels are separate bodies. The Log reports "Assembly check: 5 bodies, no open joints."
  Panels that leave gaps give wrong air. Section 8.2 describes the healing of an assembly.
- **The inside as built.** Model the panels, braces, port tubes and driver cut-outs. A driver can be a cut-out, or a
  cone modelled as a thin solid.
- **Flat panels.** Model each panel as a flat face. A panel made of many small facets, as from a mesh export, makes
  the openings hard to find.
- **Cut-outs through.** A driver or port cut-out must go through the panel. A blind hole or a recess is not an opening.
- **Openings as holes.** The mouth and the port must be real holes in the cabinet.
- **Units and axes.** Export in mm. Any up axis works. The Environment's bottom face sets it.
- **No driver or port parts.** Leave out the driver's basket and magnet. The library entry has the motor volume. Model
  the port as the hole and the panels around it, not as a separate tube part.

### 5.2 The model check

File > New project from STEP... reads a STEP file (`*.step *.stp`). SolidWaves then runs the model check:

- It finds the enclosed air spaces and names them Air 1, Air 2 and so on. About SolidWaves, section 2.1, explains how.
- It lists the openings to the outside with shape and area: the holes in flat outer faces.
- It senses plates inside the air that look like braces, section 9.6.
- It checks whether the model is a 2.5D extrusion. The lines of such a model are measured faster.
- It grades the Model quality.

The Workflow tab and the Log show the result. Analysis > Check runs the model check again. Units come from the STEP
file. The app shows lengths in mm.

### 5.3 The Model quality row

After import the tree shows **Model quality** under the geometry. It reads Good, Fair or Poor, with one sentence of
advice. Hover over the row for the counts. The Log names the main finding.

| Finding | Grade | What to do |
|---|---|---|
| Many faces are thin strips, as from a mesh export. | Poor | Right-click Model quality > Simplify faceted surfaces... |
| Faces under 1 cm² or under 2 mm wide. | Fair or Poor | Rebuild each panel as one face in the CAD model. |
| The model has separate solids. | Fair | Join them into one solid. |
| Bodies under 2 mm thick. | Fair | Remove thin bodies in the CAD model. |
| Small openings under 3 cm² join the inside to the outside, such as screw holes. | Log only | Close them in the CAD model, with healing or with a cap. |
| Nearly flush joints leave gaps the air can pass. | Fair | Close them in the CAD model. |
| Sliver air spaces where faces nearly touch. | Good | Nothing. Tier 1 and Tier 2 ignore them. |

The tooltip of the Workflow tab's Model check row names each finding and its places.

## 6. Troubleshooting

| What you see | What to do |
|---|---|
| Log: "both sides face the Exterior, the driver is in free air." | An opening still joins the box to the outside. Define the port or the mouth. Close holes for handles or connectors with a cap. |
| An opening is not in the Detected list. | It is not a hole in a flat outer face, such as a cut-out in an inner baffle. Click Geometry and click its rim, or a face plane across it. |
| A click takes the wrong edge. | Press Tab to step to the next edge under the cursor. The status bar names each one. |
| A face inside the cabinet cannot be clicked. | Press S for a section, or switch to wireframe (3). |
| Check paths marks a fork in red. Tier 1 does not run. | Tick the proposed interfaces and click the Add button below them. |
| The red band starts low on the plots. | Above the Tier 1 accuracy limit, run Tier 2. |
| Results title: "Out of date: Run to update". | The geometry or a boundary changed. Click Run in the title row, or run Tier 1 again. |
| Paths tab: "Out of date. The definition changed since this check." The path lines are faded. | The definition changed after Check paths. Run Check paths again. |
| A window opens before Tier 1 runs. | The run is estimated above 5 min. The window gives the estimate and options for that run. |
| Tier 2 window, in red: "Air 1 needs 19.4 GB, above the cap of 18.8 GB. Increase the memory cap in Settings > Tier 2 or use a larger mesh size." Run is greyed. | Close other programs, raise File > Settings > Tier 2 > Memory cap, or set a larger Mesh size in Simulation settings > Tier 2. |
| Log: "Tier 2 solver: SuperLU." | Intel MKL is not installed or not found. See section 1.5. |
| The view turns slowly. | The computer has no OpenGL 3.2 and uses software rendering. ? > About SolidWaves names the renderer. |
| A left-drag does not turn the view. | Middle-drag turns it, Shift + left-drag pans. File > Settings > Controls sets the buttons, section 14.1. |
| Note: "coil as Le only. Impedance minima can read high." | The library entry has no fitted coil. In the entry, click Fit Le, L2, R2 only… with a measured impedance. |
| Log: "Tier 1 failed." or "Export failed." with a reason after it. | The reason names the cause, as in "Permission denied: C:/x.csv". Correct it and try again. |
| Log: "Error in" a function, a file and a line, then the error. | An error inside the program. A popup gives it too. The Log holds the full report once and counts repeats. |

![The Log after the driver of section 3.2: the free-air warning before the port exists](images/ts01_log_free_air.png)

The Log is the first place to look. It gives one line per run, result or warning. Start-up notes go to
`%LOCALAPPDATA%\SolidWaves\solidwaves.log`.

<!-- part: Part 2. Reference -->

## 7. Selecting surfaces

Every element sits on a surface in the air. A driver sits on its cut-out and a port on its two ends. A mouth spans
an opening, an interface lies between two spaces. This chapter explains how you pick those surfaces. It applies to
every tool.

### 7.1 Picking in the 3D view

Picking works as in SolidWorks.

- **Hover.** The item under the mouse lights up. The status bar names it with its size. It also says how many more
  items lie under the cursor.
- **Click** takes the lit item. A plain click replaces the selection.
- **Tab** steps to the next item under the cursor, front to back. Use it when a face hides the edge you want.
- **Ctrl+click** adds an item to the selection, or removes a selected one.
- **Alt+click** hides the face in front. The Hidden faces button on the view bar shows them all again.
- **Esc** or a click on empty space clears the selection.

Faces inside the cabinet are easier to reach with a section, in Wireframe or after Alt+click on the outer faces.
Seam lines of curved faces, such as the seam along a round tube, are not drawn and cannot be picked.

A click on an element in the tree lights its surface in the view. A click on an air space shows that space. With no
tool open, a click on a face in the view selects it in the tree. The Selection tab shows the face clicked last: its
number, surface type, area, centre, normal and extent. Use it to read the size of a cut-out or the position of a
panel.

![The Selection tab after a click on the front baffle. The face is lit in the view](images/ref_selection_tab.png)

A face selected before a tool opens fills its first surface, as in SolidWorks. A flat face gives a plane through it.

### 7.2 The surface picker

The tools that place a surface share one panel, **Surface selection**. Boundary, Driver, Passive radiator and each
end of a Port have it. It offers up to three methods:

| Method | What you click | Use it for |
|---|---|---|
| Detected (1) | An opening the model check found, in the view or in the list. | A driver cut-out, a port's outer end, a mouth that is a hole in a flat outer face. |
| Geometry (2) | An edge for its closed loop, or a flat face for a plane through it. | A rim that is not a detected opening, a port's inner end, a throat, an interface. |
| Driver surfaces | The front and rear faces of a cone or dome modelled as a solid. | A driver whose diaphragm is in the CAD model. Driver and Passive radiator only. |

Each tool remembers its last method and filters while the program runs. Boundary starts on Detected, the others on
Geometry. Each pick runs a quick trial build. The tool then shows the area, the facing direction and the two spaces
the surface lies between.

### 7.3 Detected openings

The model check lists every opening of the inside air to the outside: its shape, size, area and facing direction.
Click Detected, then click an opening in the list or in the view. Tab moves to the next free opening. An opening
another element uses is greyed in the list, with its owner: "used by Driver 1". Section 3.3 shows the list.

Only holes in flat outer faces are listed. An opening at the back of a recess is not. Close it with an edge loop on its
rim or a plane across it.

### 7.4 Geometry: an edge loop

In Geometry, move the mouse over an edge. The status bar names it, for example "closed loop, Ø249.9 mm". Click it.
Its closed loop is the surface. This is the quickest way to put a driver on a cut-out that is not in the Detected
list. For a round port, a click on the tube wall takes both end loops at once.

### 7.5 Geometry: a face plane and its pieces of air

Click a flat face. A plane goes through it, shown in the view with an arrow. **Face plane** shows where it passes.
Move it along its normal with **offset**, typed in mm, or drag the arrow in the view. **Flip plane** reverses it.

The plane cuts the air into pieces. **Pieces of air on the plane** lists each with its area and centre. Click one in
the view or in the list. That piece is the surface. A face on the outside gets a plane just inside the cabinet.
Section 3.3 shows End B of the port picked this way.

**Axis plane** puts the plane at right angles to X, Y or Z at a typed position. Use it when no face lies where the
surface goes, such as a cut through the middle of a line. Section 4.1 shows one.

The **Edges** and **Faces** filters set what a click in Geometry can take. Switch one off when the other is in the
way. One of them always stays on.

### 7.6 Several pieces: braces and Ctrl+click

A brace plate across a passage splits the plane into pieces that belong to one passage. Ctrl+click every piece in the
view or the list. They make one surface.

The chosen piece may have neighbours across a brace plate. The tool then offers them in a button: "+1 piece split
from it by braces: add them". A click adds them all. A plate that is not a brace, such as a divider between two
paths, is not counted.

![An interface across a passage that a brace plate splits. The button under the list adds the other piece](images/ref_brace_split.png)

In the Driver and Passive radiator tools, Ctrl+click makes one driver per piece or cut-out instead. They are listed
under Drivers to create, one per surface.

### 7.7 Driver surfaces: a modelled cone

When the cone or dome is a solid in the CAD model, choose Driver surfaces. Click the Front faces box, then click the
diaphragm's front faces in the view. Click the Rear faces box, then its rear faces. A click on a chosen face removes
it. Delete or a double-click removes a row. The tool gives the area of each side and the distance between them.

![Driver surfaces on a box with a modelled cone, seen in a section: two front faces and two rear faces](images/ref_driver_surfaces.png)

### 7.8 A surface between several spaces

A boundary may cross more than one pair of air spaces. Two interfaces that cross each other are the common case.
SolidWaves then cuts the boundary into one sub-surface per pair of spaces. Each sub-surface is a row under its
boundary in the tree, named with a letter: Interface 2b. The row gives its area and its two spaces. A click on it
lights its own pieces. Delete on the boundary removes it with its sub-surfaces.

![Sealed_Box with two crossing interfaces. Interface 2b is the part of Interface 2 between Air 2 and Air 1](images/ref_subsurface.png)

### 7.9 Which method for which surface

| Surface | Method |
|---|---|
| Driver on a cut-out | Detected: the cut-out in the list. Or Geometry: click the cut-out's rim. |
| Driver with a modelled cone | Driver surfaces. |
| Port, outer end | Detected: the port's opening. |
| Port, inner end | Geometry: the face at the inner end, then its piece of air. Or the rim of a tube's end. |
| Round port | Geometry: a click on the tube wall takes both ends. |
| Mouth of a horn or line | Detected when it is a hole in a flat face. Otherwise an edge loop on its rim. |
| Throat | Geometry: a face plane or an axis plane where the chamber meets the line, then its piece. |
| Interface between two spaces | Geometry: an axis or face plane across the passage, then its pieces. |
| Cap over a handle or connector hole | Detected, or an edge loop on its rim. |

## 8. Projects and files

### 8.1 Project files

A project is one file with the extension `.sbox`. It holds:

- The imported STEP file, copied and never changed.
- The definition: every element, the air space names and models, the stuffing, the signal chain.
- The view, the Simulation settings and the project's own air when set.
- The path measurements of Tier 1. A project opened again runs without measuring the lines again.
- The stored Tier 2 results. A run with the same geometry and settings is not solved again.
- The saved analyses with their curves and their 3D fields.

A project saved by an earlier version opens in this one. Where the new version runs it differently, the Log says so
once. An example is "Tier 2 auto mesh size is now a third of before." Its Tier 1 lines or FEM groups are then solved
again on the next run.

File > Save project writes the file. Saving goes to a temporary file first, so a crash never leaves a broken project.
A large project is saved in the background. Open, Save as and Run wait until it is written.

File > Open project... opens an `.sbox` file. Open recent lists the last projects. After Open, the shown analysis gets
its curves back without a new run. A Tier 2 analysis gets its 3D field back too, loaded in the background with a bar.
For the Line tab and the field along the paths of a Tier 1 analysis, run Tier 1 once. It reuses the stored path
measurements and takes seconds.

Each file dialog opens in its own last folder. The folders are kept between sessions. The first New project from STEP
opens the `examples` folder.

### 8.2 Assemblies and healing

A STEP file with several bodies is an assembly. SolidWaves checks its joints in the background. Open joints between
panels let the air through. When it finds some, the Healing panel opens in place of the tree.

![The Healing panel on an assembly of loose panels: joints to glue in green, holes in blue](images/ref_healing.png)

| Setting | Meaning |
|---|---|
| Glue joints, Up to (mm) | Gaps up to this width are closed. Found: the gaps and how many. |
| Fill screw holes, Up to Ø (mm) | Holes up to this diameter are filled. |
| Fill through-holes too | Also fills holes that go right through a panel. |
| Leave out bodies | Tick a body to leave it out, such as a grille or a foot. |

The view shows the joints to glue in green, the holes to fill in blue and anything left open in red. OK makes one
closed solid. The STEP file itself is not changed. The tree then has a Healing node. Its right-click menu has
Healing settings... to change them. If you cancelled the panel, right-click the STEP file's row > Heal assembly...

### 8.3 Replace geometry

A cabinet often changes in CAD after the definition is made. File > Replace geometry... (Ctrl+R) loads a new export
of the same cabinet and keeps the definition. A review box lists each surface and brace: found where it was, moved,
resized, or two places to choose from. Selecting a row shows the old place in red and the new one in the accent
colour. Replace applies it as one undo step.

The settings are in File > Settings > Geometry. Replace geometry is on by default. Watch the STEP file, off by
default, loads a new export to the same file by itself. Distance, Area change and Angle set how far a surface may move
and still be found.

### 8.4 Export

Results > Export writes the shown result into a folder. Tick what to write:

| Export | Format |
|---|---|
| SPL at each ear | FRD |
| Impedance of each driver | ZMA |
| SPL of each driver through its DSP chain | FRD |
| Excursion of each driver and radiator | CSV |
| Air velocity in each port and line | CSV |
| All curves in one table | CSV |
| Plot images of every tab | PNG |

The files use the drive level shown. Crossover > Export DSP writes the filters, as section 12.4 describes.

## 9. Tools

### 9.1 How the tools work

A tool opens in the Acoustic Elements pane in place of the tree, as in SolidWorks. Its name is at the top with Create
or Save, and Cancel. Enter confirms. Esc clears the selection, a second Esc closes the tool. The tree comes back when
the tool closes. Every Create is one undo step. Double-click an element in the tree, or right-click > Edit..., to open
its tool again.

A busy bar under the tool's text shows while it builds the surface: "Building the port...". The tool reads the result
when the build is done. Warnings appear under the result, one sentence per line.

### 9.2 Boundary

Elements > Boundary (B) places a surface in the air and gives it a role. Chapter 4 explains the roles mouth, throat,
interface and cap with examples. The note under Role repeats what the chosen role means.

Pick the surface, check the role and click Create. A new boundary starts with the role used last. The name follows the
role until you type one.

An interface has the option **Joins as a branch**. Tick it when the closed side is a side branch of a line, joined as
a T. When both sides are closed, choose which side joins. The two spaces are tinted in the view.

Use a cap for handles, connector holes and other openings that must not join the box to the outside.

### 9.3 Driver

Elements > Driver (D) places a driver on its cut-out. Section 3.2 shows the steps.

1. Click Driver Library... and choose the driver. Every parameter is set in the library. The tool shows a card with
   the key values, the motor proxy and the cone volume.
2. Pick the radiating surface, chapter 7.
3. Check the side line under the list. It names each side's direction and, once they differ, the space it faces.
   Flip driver swaps them.
4. Check Sd against the surface. The tool says what share of the surface the cone covers.
5. Click Create.

Ctrl+click more surfaces to create several identical drivers at once, section 7.6. Remove takes a row off the list
under Drivers to create. Flip selected turns the selected rows round.

**The default front.** A side that faces the outside is the front. For a driver with inside air on both sides, the
tool chooses the front by two rules. First, the motor proxy must fit behind the rear: a side where it would meet a wall
is the front. Second, the side with the nearer wall in front of the cone's centre is the front. A mirror plane of a
symmetric design counts as a wall. The side line's tooltip names the rule that decided. Flip driver overrides it. A
saved driver keeps its front.

The motor proxy is a solid cylinder behind the diaphragm for the magnet and basket. It takes air out of the space
behind the driver. Its size comes from the library entry, or is estimated from Sd. A modelled cone with its own
magnet needs none. A driver with a sealed back has no rear in the model. Dome tweeters and compression drivers are such
drivers.

The card says where the cone volume goes. A front that faces out takes it from the space behind. A front that faces
in adds it to the space in front. With inside air on both sides, it is added in front and taken behind.

**Use FRD & ZMA data** appears when the library entry has measurements. See chapter 13. **Coil wiring** appears for a
dual voice coil driver: series or parallel.

### 9.4 Passive radiator

Elements > Passive radiator works like the Driver tool. Choose the radiator in PR Library... and pick its surface.
**Tuning mass** sets the added mass by Disks or in grams. **Target fb** and **Set mass** find the added mass for a
tuning, from the box volume and the number of radiators. Flip radiator swaps its sides.

![The Passive radiator tool on a cut-out of a two-way box](images/ref_pr_tool.png)

### 9.5 Port

Elements > Port (P) defines a port by its two ends, End A and End B. Each end opens to the outside or into a chamber.
A port can vent a box or join two chambers, as in a bandpass. Section 3.3 shows the steps.

- Pick End A, then End B. Each end has its own surface picker. The view labels the ends A and B. Section 7.9 gives
  the method for each kind of end.
- Ctrl+click more tube walls to create more ports in one step.
- **Port loss Q** sets QP for flow, flare and edge losses. Wall losses are always included.

The tool shows each end's area and the space it opens into. It also gives the port's own air space and the straight
distance between the ends. The port's air is a space of its own in the tree, modelled as a 1D line.

### 9.6 Brace

Elements > Brace defines a plate of panel material inside the air.

![The Brace tool: a plate the model check sensed, chosen in the Detected list](images/ref_brace_tool.png)

Pick the plate by Detected, the plates the model check sensed, or by Geometry, any face of the plate. Then choose the
Mode:

| Mode | Effect |
|---|---|
| Keep | Solid plate. Most accurate. A line with plates inside is measured in 3D, which is slower. |
| Ignore | Filled with air before meshing. Quicker. The plate adds no mass or volume. |
| Ignore, counted as a loss | Filled with air. Across the flow Tier 1 adds the plate's mass. Along it, less line volume. |

Sensed plates that are not braces yet are listed in the Enclosure folder as Detected plate 1, 2 and so on.
Right-click one, or several, to define them as braces in one step. A divider between two paths is sensed too. It is no
brace and needs no action.

![The Enclosure folder: two plates sensed, not defined yet](images/ref_brace_plates.png){small}

### 9.7 Stuffing and box loss

Right-click an air space in the tree > Edit stuffing... opens the stuffing and losses of that space. Section 4.1 shows
the window for a line. About SolidWaves, chapter 4, describes the stuffing model and its sources.

| Field | Meaning |
|---|---|
| Enable box loss Q, QB | Leakage and absorption of a chamber as one Thiele/Small loss Q. 5-7: leaky or heavily damped. 10-20: well built. Chambers only. |
| Enable stuffing | Fills the space with fibre. |
| Material, Library... | Polyester fibre, Wool or Glass / mineral wool. Library... adds your own material with its fibre density, diameter and flow resistivity law. |
| Packed density (g/L) | How tightly it is packed. 1 g/L = 1 kg/m³. The default is 8.0 g/L. |
| Fibre diameter (µm) | From the material. It can be changed. Polyester: 20 µm. |
| Fibre frame | Fixed: fibres held by the walls, the default. Moving: loose fill that follows the air at low frequency. |
| Flow resistivity given | Overrides the value worked out from density and diameter. |
| Filled | A chamber: the share of its volume that is stuffed. The default is 50 %. |
| Measured from, Stuffed stretch | A line: the stuffed part, in % of its length from one end. |

The line under the fields shows the flow resistivity and the porosity. The tree row shows the stuffing.

**When the air spaces change.** A space's name, model and stuffing follow its air when boundaries or ports change.
The Log says where a setting went. Stuffing whose space has no clear successor asks: Move to one of the spaces, or Drop it.
Cancel keeps it as an unused setting. Air domains > Place unused stuffing... asks again.

### 9.8 Environment

Elements > Environment sets the space round the cabinet. Section 3.4 shows the tool.

| Space | Planes |
|---|---|
| Full space | None. The cabinet in free air. |
| Half space | A floor. |
| Quarter space | A floor and a wall. |
| Eighth space | A floor and two walls: a corner. |

Choose the space with its button. For each plane, Bottom, Back and Side, choose the cabinet side it is on, or click
Pick and click the face. Gap sets the distance from the cabinet to the plane. 0 mm is on the floor or against the
wall. The planes are rigid and act as mirror images of the sources.

The bottom sets the model's up direction. Up points from the floor into the cabinet, so the cabinet always stands on
its floor. A floor on the cabinet's + side is Above in the Bottom row. Up axis at the top of the tool is then locked
and reads −Z, for example. The standard views and the polar planes use this direction. Setting the floor does not
turn the view. Without a floor, Up axis sets the up direction.

### 9.9 Ear

Elements > Ear places a listening point. Type X, Y and Z in mm, or click In front of the source with a distance. For a
horn-loaded driver the ear goes in front of the mouth or port. Without an ear, SolidWaves listens 1 m in front of what
radiates. With several radiators it is 1 m in front of their centre. SPL, Phase / GD and Time use the ear chosen in
the Results title row. Section 3.5 shows the tool.

### 9.10 Driver library

Tools > Driver library opens the library of drivers and passive radiators. The Driver and Passive radiator tools open
it with their library button. Section 3.2 shows it.

The top row filters by type, by size in inch or cm, and by a text search. Columns chooses the columns. A click on a
column head sorts. The buttons:

| Button | Action |
|---|---|
| New | A new entry. |
| Edit, or a double-click | Opens the entry page. |
| Delete | Deletes your own entry. Bundled entries cannot be deleted. |
| Import... | Reads WinISD `.wdr`, DATS or CLIO `.txt` exports, Hornresp records and Dayton Audio packages, one file or several. |
| Use | Fills the tool that opened the library. |
| Close | Closes the library. |

An entry with missing or inconsistent values is marked with a warning sign. A run refuses it until it is corrected.

![The entry page of FaitalPRO 10RS350-8. The two partial fits sit on one row under Import ZMA...](images/ref_library_entry.png){small}

The entry page has three sections.

- **Thiele/Small parameters**: Re, Le, L2, R2, Bl, Mms, Sd, Fs, Qms, Qes, Vas, Xmax, power and impedance. Bl and
  Mms can come from Qes and Vas. A derived value is grey and italic. Its tooltip says what it comes from. Voice
  coils: single or dual.
- **Measurements**: the impedance as ZMA with its fits, and the response as FRD with the measuring conditions. See
  chapter 13.
- **Mounting**: motor diameter, length and offset from the cut-out, the cone air volume and its side, and Sealed
  back. Estimate cone volume works it out from Sd.

Import... on the entry page fills the form from one file. Save to my library stores the entry. A bundled entry is
saved as your own copy, which then takes its place. Saving updates every element of the open project that uses the
entry, in one undo step.

### 9.11 Check paths

Analysis > Check paths (Ctrl+P) shows every air space as Tier 1 will model it. Run it before Tier 1 on any design with
lines, horns or several paths. Sections 3.6 and 4.1 to 4.4 show it on each example.

The 3D view draws each space's centreline in the space's colour from the tree. Spaces on one acoustic line share its
colour. Squares mark closed ends, white dots joins, red dots the driver taps and the gold dot a mouth. The legend in
the Paths tab names the marks.

The line follows the flow centre, the middle of the moving air. It is drawn from the cabinet's air alone, so it runs
through the place of the motor. The motor proxies and the driver chosen do not move it. The motor still takes its
volume in Tier 1 and Tier 2. Each red dot sits where the driver's side meets the line in Tier 1's measure. A port's
outer end counts as a mouth, so the air behind a port is drawn through the port. In the shaded views the port's ends
are drawn see-through, so its line shows inside.

After an edit, the view draws the lines of the old definition faded, and the Paths tab says "Out of date". Section 4.1
shows it. Undo back to the old definition and the lines are normal again.

The Paths tab lists:

- Each space with its model and the reason: chamber, line or port.
- The length, area range and volume of each line. The column head reads Est. Tier 1 path until Tier 1 has run. After
  it, it reads Tier 1 path and gives Tier 1's own lengths.
- Driver taps, closed ends and joins.
- The routes from each driver side to the openings, with their lengths.
- Forks, where the flow of a line splits into parallel paths.

Check paths proposes interfaces as tick items. Each names its kind, such as fork cut, branch as a path or pocket as a
path. Click a row to show the cut in yellow in the view. The button below counts the ticked ones: Add 2 ticked
interfaces. A click makes them interfaces in one undo step, and Check paths runs again.

A proposed branch cut must close its branch off as the model builds it. Where it does not, Check paths moves it to the
nearest plane that does. Where no plane does, the cut is left out, and the Log gives the reason. The Log line of
Check paths also names the axis of a 2.5D model: "2.5D extrusion along Z". The lines of such a model are measured on
its section.

A fork is a setup error. Tier 1 does not run until it is cut. Check again runs the check after other changes. Advanced
shows the Tier 1 lines and the mirror halves. A space that mirrors another is measured once. The row Mirror image
under it in the tree names its partner.

### 9.12 The tree's right-click menus

| Row | Menu |
|---|---|
| An element | Edit..., Flip front for a driver, Delete. With several selected: Flip front of 2 drivers, Delete 3 elements. |
| A sub-surface | Edit and Delete of its boundary. |
| An air space | Isolate, Rename..., Model, Edit stuffing..., Check paths..., and its colour. |
| Air domains | Model > All inside spaces: Tier 2 (FEM) or Automatic. Place unused stuffing... and Remove 2 unused settings, when there are some. |
| A detected plate | Define as brace: ignore, keep or loss. |
| Environment | Edit environment... |
| The STEP file or Model quality | Heal assembly... when the assembly is not healed. Simplify faceted surfaces... when faceted panels were found. |
| Healing | Healing settings... |

Model sets how an air space is modelled: Automatic, Chamber, 1D line or Tier 2 (FEM). Automatic uses the rules in
About SolidWaves, section 2.2. The row says what was used in the last run. Tier 2 is greyed where the FEM cannot take
the space. Its tooltip gives the reason.

Isolate shows one space alone. A right-click on any row offers Exit Isolate. Double-click an air space to rename it.
Right-click a colour swatch to change the space's colour.

A setting stored for a space that no longer exists gives a warning on Air domains. Remove 2 unused settings clears
them. The menu item gives their count.

## 10. Running a simulation

SolidWaves has three tiers. Each one models more of the physics and takes longer. About SolidWaves, chapters 3 and 5,
explains how each works.

| Tier | What it is | Time |
|---|---|---|
| Tier 0 | Closed-form textbook values: tunings, alignments, limits. | Instant |
| Tier 1 | A 1D network of chambers, lines, ports and drivers, from the measured shapes of the air. | Seconds to minutes |
| Tier 2 | A 3D FEM of every air space inside the network. | Seconds to tens of minutes |

### 10.1 Tier 0

Analysis > Tier 0 fills the Tier 0 tab. It lists indicators in groups: the driver, the box alignment, the air spaces,
the ports and lines, and the radiation. Each row has a value and a note with its formula. A plot beside it shows the
ideal closed or vented box. Tier 0 marks also appear on the SPL plot. Section 3.8 shows the tab.

### 10.2 Tier 1

Analysis > Tier 1 (F5) builds the network and solves it. The path measurements run in background processes. The
status bar shows one progress bar and a Stop button. Analysis > Stop stops it too. Beside the bar, the status bar
names the step: "Area profile of Air 2. 3D mesh 20 mm, 15 mm at narrow ends".

Tier 1 has one mesh quality. It uses a coarser mesh only for a line whose measurement would take very long. The Log
names the mesh only when it is not the standard one.

A run estimated above 5 min opens a dialog first. So does a run above 70 % of the installed memory, or a setup error.
The dialog shows the estimate: lines meshed in 3D, cells, Est. time, processes and memory. Ignore braces fills every
brace with air for that run only. Estimates come from runs measured on your computer.

After the first run, driver, drive, ear, environment and signal chain edits re-solve at once. The geometry is not
measured again. Results that no longer match the model show Run in the title row. Up to date shows they match.

> **Long runs.** A large design can take many minutes in Tier 1 and longer in Tier 2. Save the project before a long
> run. Stop in the status bar or Analysis > Stop ends a run, and the Log says so.

### 10.3 Tier 2

Analysis > Tier 2 solves all air spaces with FEM. It does not run Tier 1's path measurements first. The drivers and
the outside radiation stay as in Tier 1. Air spaces that touch form one FEM group. A window comes first. Section 3.9
shows it.

| Part | Meaning |
|---|---|
| Range | The FEM frequencies, the mesh quality and the solver. |
| Air spaces | How many spaces in how many FEM groups. |
| Solver | PARDISO, or SuperLU without Intel MKL. With several groups, how many run in parallel. |
| FEM group rows | Volume, split drivers, ports, the mesh, mesh points, memory, time per frequency and Est. time. |
| Total, Peak memory, Field in memory | The totals for the run. |
| Losses | The losses applied. Its tooltip names what the run does not model. |

The window opens with a formula estimate. It then meshes each FEM group, each in its own process, and times one solve
of each on your computer. A row's values are replaced when its group is done, so the rows fill in the order the groups
finish. A bar beside the buttons shows the progress. Run starts the run. Settings... opens Simulation settings. Cancel
runs nothing.

**Mesh points.** The Mesh cell gives the element size. The automatic size is capped at 150,000 mesh points per FEM
group. A group over the cap is meshed coarser, and the cell's tooltip says so. So does the Log: "Air 3 meshed at
49 mm to stay under 150,000 mesh points."

**Memory.** The Memory column is each group's whole memory: the mesh, the matrices, the solver and the reduced model.
Peak memory counts the groups that run at once. The memory cap is 75 % of the free memory. File > Settings > Tier 2 >
Memory cap sets it from 25 to 95 %. The groups run in parallel only as far as they fit under the cap. The others wait.
A run whose peak is above the cap is refused. The window then says so in red, and Run is greyed. Close other programs,
raise the memory cap or set a larger Mesh size. About SolidWaves, section 5.2, gives the rule.

The result covers the Tier 2 range in Simulation settings. With Auto f max, it ends at the Tier 1 f max, at most
500 Hz. To go higher, set Tier 2's f max. Above the Tier 2 range the result moves over to Tier 1 without a step.

A group with the same geometry, range and settings as a stored result is reused. The window names it, such as
"Stored result reused: Air 1." That group takes no time. A drive or driver change re-solves only the network. The Workflow tab's rows
Tier 2 mesh and Tier 2 solve show the run's steps.

A single air space can be set to Tier 2 alone: right-click it > Model > Tier 2 (FEM). Tier 1 then runs it as FEM and
the rest as Tier 1. Air domains > Model > All inside spaces sets every space at once.

A small chamber with a high band is a case for this, such as the midrange chamber of a multi-way design. Set that
chamber alone to Tier 2 and raise Tier 2's f max. Only that chamber is meshed finer. Tier 1 covers the rest.

### 10.4 Simulation settings

Analysis > Simulation settings has three tabs: Tier 1, Tier 2 and Air.

#### Tier 1 tab

![Simulation settings, Tier 1 tab](images/ref_settings_tier1.png){small}

| Setting | Meaning |
|---|---|
| f min, f max, Frequencies | The range and the number of frequencies. Default 10-500 Hz, 700 frequencies. |
| Braces | As defined, or All ignored for a quick preview. |

#### Tier 2 tab

![Simulation settings, Tier 2 tab](images/ref_settings_tier2.png){small}

| Setting | Meaning |
|---|---|
| f min, f max | Auto: the Tier 1 range, f max at most 500 Hz. |
| Frequencies | Auto: 36 per octave, at least 20. |
| Mesh size | Auto per space: 18 elements per wavelength at f max, at most 1/15 of the space's size. At most 150,000 mesh points per FEM group. |
| Mesh quality | High: accurate on a coarse mesh. Draft: faster per point, needs a finer mesh. |
| Solver | Reduced model, the default, solves a few frequencies fully and fits the rest. It checks every frequency. Direct solves every frequency fully. It gives the same result and is slower. |
| Fast solver | PARDISO or SuperLU, with Get Intel MKL... and Locate MKL... Section 1.5 describes the install. |
| Losses | Wall boundary layer, stuffing, QB and QP at the port's outer end. Off: lossless air. |
| Self-check | Runs a small test FEM to check the installation. |

Each Auto box shows the value in use, greyed. Untick it to type your own. The Tier 2 settings apply to Analysis >
Tier 2 and to spaces set to Tier 2.

**Air** chooses Program air, from File > Settings > Air, or This project. Section 14.2 describes it.

### 10.5 Run times

Times depend on the model and the computer. Chapter 3 gives the times on Ported_Box. Large folded designs with many
braces take longer. Check paths, the measurement of 3D lines and Tier 2 grow with the model's detail. To shorten a
run: fewer frequencies, braces ignored or a coarser Tier 2 mesh. Intel MKL makes Tier 2 several times faster,
section 1.5.

## 11. Results

### 11.1 The Results pane

The title row shows what the plots are from: tier, environment and range. Next to it:

| Control | Meaning |
|---|---|
| Drive | The voltage per amplifier channel for the plots. The definition stays unchanged. |
| Ear | The listening point for SPL, Phase / GD and Time. |
| Driver | The driver for Impedance and Excursion. |
| Up to date, Run | Up to date: the results match the model and settings. Run: they do not. Click it to run the shown analysis again. |

Right-click the tab bar to show or hide tabs. Drag a tab to move it. File > Settings > Results keeps the order.

Right-click a plot for Fit, Copy image and Save image.... The SPL plot adds Frequency range and Smoothing.
Double-click a plot to fit it. The value under the cursor shows at the top right. A click on the SPL or Impedance plot
picks a frequency for the 3D field and the section plot. It snaps to a peak or dip near the click. Right-click a
curve's key entry to change its colour.

### 11.2 The accuracy band

A red band covers the top of the range where Tier 1 loses accuracy. Its label names the limit. Its tooltip says what
it means.

| Label | Meaning |
|---|---|
| Accuracy limit 212 Hz | The lowest geometric limit of the model. About SolidWaves, section 6.1, lists the limits. |
| Folds 57 Hz | A folded line's limit. Tier 1 may be 3 % off above it. Run Tier 2 to check. |
| Tier 1 2.4 % off Tier 2 from 67 Hz | A Tier 2 result exists. Tier 1's first peak or dip more than 2 % off Tier 2. |
| Tier 2 checked to 160 Hz | Tier 1 agrees with Tier 2 up to the top of the Tier 2 range. |
| Radiation limit 212 Hz | The inside agrees with Tier 2, or is Tier 2. The limit left is the outside radiation, Tier 1 in both. |

When a Tier 2 result of all air spaces exists for the same model, the band comes from it. Tier 1's peaks and dips of
impedance and SPL are matched with Tier 2's. The inside limits are replaced by the first feature more than 2 % off.
The Tier 2 result can be from this session or a saved analysis.

![The Analysis tab: analysis 1 opened with the project, 2 a Tier 2 run, 3 the Tier 1 run after it. The band reads Radiation limit 212 Hz](images/ref_analysis_tab.png)

### 11.3 The tabs

| Tab | Content |
|---|---|
| SPL | The level at the ear and what radiates: drivers, ports, passive radiators and mouths. The Show menu holds the switches. |
| Impedance | \|Z\| and phase of the chosen driver. The lowest value is noted at the bottom. |
| Excursion | Peak cone excursion against Xmax. The drive level where Xmax is reached is noted. |
| Air velocity | Peak air velocity in each port and line, with a limit line. 17 m/s, 5 % of c, is a common port target. |
| Phase / GD | Phase or group delay at the ear. |
| Time | Impulse, step or spectral decay at the ear, from the run's band. |
| Line | A line's or port's area profile, or the pressure or velocity along it at one frequency. |
| Crossover | The signal chain's response per output. |
| Probe | The SPL at section plot probes. The Show menu adds the mean of each probe's space. |
| Tier 0 | The Tier 0 indicators and the ideal box. |
| Polar | Polar plot, sonogram or off-axis curves from the Tier 1 sources. |

**SPL > Show** holds the curves and marks of the SPL plot. It offers what the result has.

| Item | Shows |
|---|---|
| Max SPL | The SPL limit from Xmax and the port velocity limit. Thermal limits are not included. |
| Markers | Tier 0 frequencies on the axis: tunings, pipe resonances, baffle step, floor notch. |
| Drivers, Ports, PRs, Mouths | Each part that radiates out of the cabinet. A horn or line shows its mouth's total. Equal drivers on one output share one curve colour and one key entry, such as "Driver 1-9 · Out 1". |
| Outputs | Each output's drivers summed, one curve per output. With several drivers. |
| Summed | All drivers summed at the ear. |

![The Show menu of the SPL tab](images/ref_spl_show.png)

**Line** has Line, View, Frequency, Length, Volume and the line's own frequency: λ/4 for a line, fb for a port. View
shows the area, the pressure or the velocity. A click on that value sets the frequency. Show in 3D view draws the same
quantity along the paths in the 3D view. Sections 3.8, 4.2 and 4.3 show the tab.

A line space that the FEM covers over the whole range is listed too, as "Air 1 (line)". Its pressure and velocity
come from the FEM field along its path. It has no area profile, as Tier 1 does not measure it.

**Polar** has View, Plane, Distance, the frequencies in Hz and Sources. View is a polar plot, a sonogram or off-axis
curves. Plane is horizontal or vertical. Sources is a piston in full space, a piston in a baffle or a point source.
The tab warns above the accuracy limit. The cabinet's diffraction is not modelled.

![The Polar tab](images/ref_polar.png)

### 11.4 The Analysis tab: runs side by side

The Analysis tab of the Analysis pane keeps analyses side by side, as studies in SolidWorks Simulation.

- Every run that computes a new result adds a row, numbered on. No row is overwritten. Each row is saved with the
  project.
- A green tick in its own column marks the row solved with the model and the settings as they are now. There is one
  for Tier 1 and one for Tier 2. An edit takes it away and Ctrl+Z brings it back. Its tooltip says why a row is not up
  to date.
- A click on a row shows that analysis: its curves, its model in the 3D view and its settings.
- The box beside the number draws an analysis dashed in the plots. This is how results are compared.
- Double-click the name or press F2 to rename. Del deletes, Ctrl+Z brings it back.
- Right-click: Rename, Delete, Show in 3D, Keep curves only.

The columns are number, name, time, kind, range, mesh, losses and drive. The icon shows whether the 3D field is in
memory, on disk or not kept. The project keeps the 3D fields of the 4 newest rows with a field, the shown row and the
up-to-date rows. Older rows keep their curves, and the Log names them. Keep curves only drops a row's field from the
project at the next save. Large fields load
in the background when their row is shown. File > Settings > Tier 2 > Memory for 3D fields sets how much stays in
memory.

An edit leaves the shown results as they are, out of date, until Run. Run with nothing changed shows the matching
analysis and adds no row.

### 11.5 The field along the paths

Show in 3D view on the Line tab colours the centrelines by pressure or air velocity. So does the arrow beside Paths in
the view bar. Chambers show as spheres in their pressure's colour.

![Pressure along the front-loaded horn, Front_Loaded_Horn.sbox after a Tier 1 run](images/ref_field_paths.png)

The row at the bottom of the view has Pressure and Velocity, a frequency slider, the frequency, Play and the drive.
Play animates the instant value over one cycle. Right-click Play for the speed. The key shows the scale. Auto fits
each frequency, Fixed keeps the range. The slider's track is red above the Tier 1 accuracy limit. The frequency
follows the Line tab, and a click on the SPL or Impedance plot sets it.

A space set to Tier 2 is drawn from its FEM field inside the FEM range.

### 11.6 Section plot, probes and modes

Results > Section plot shows the Tier 2 field on the section plane. It opens the section tool when the section is off.
Moving the plane moves the plot. Grey is air without an FEM field. Motor proxies are dark. The plot needs a Tier 2
result. When a Tier 1 result is shown, click a Tier 2 row in the Analysis tab.

![Section plot of Ported_Box at 320 Hz, SPL, on the plane x = 150 mm. The box's first standing wave shows across it](images/ref_section_plot.png)

The row at the bottom has the quantity, the frequency slider, Play, the drive, Plane, Probe and Modes.

| Quantity | Shows |
|---|---|
| SPL | Sound pressure level at the drive. Inside a box 120-150 dB is normal. |
| Deviation | Level against the space's rms pressure. Within ±1 dB the space acts as one volume. |
| Phase | Phase of the pressure against the drive voltage. |
| Velocity | Peak air velocity. Port noise starts at about 17 m/s. |

![Deviation at 60 Hz: the box stays within ±1 dB and acts as one volume. The port does not, so the key reads not one volume](images/ref_section_deviation.png)

To judge a chamber, click each impedance or SPL peak in the FEM range and look at Deviation. A chamber within ±1 dB
needs no Tier 2. The status bar names a space that is not one volume. For lines, look across the passage at the top of
the band. For ports, look at the velocity at the tuning.

**Probe**: switch it on to place probes.

1. Click the plot where the probe goes. The point is placed and its label, for example "P1 0.11 m/s", follows the
   mouse with a leader to the point.
2. Click where the label goes. This can be anywhere in the view, also off the model, so a long leader keeps the plot
   clear.

Esc before the second click cancels the probe. The leader leaves the label at the middle of the edge nearest the
point. A placed label keeps its distance from its point on screen when you turn or zoom the view, and stays inside the
view. To move a label, click it, then click its new place. To delete a probe and its curve, click its label, then
press Delete. Results > Image saves the labels as shown.

Each probe's SPL against frequency goes to the Probe tab. Its Show menu switches each probe on or off and adds
**Air space means**, the mean of each probe's space, dashed. Where a probe and its mean part, the space is not
uniform. Right-click Probe to remove one probe or all.

![Two probes with their labels and leaders: P1 in the port, P2 in the box. The Probe tab shows their SPL](images/ref_section_probes.png)

**Modes** works out the cavity modes of the air with rigid walls. A list shows each mode's frequency, the spaces it
lives in and how strongly each driver and port drives it. A value near 0 means it hardly does. Click a row to see the
mode's shape on the plot. A frequency change shows the field again. Modes runs in the background with a bar and Stop.

![The first mode of the box at 330 Hz and the list of cavity modes](images/ref_section_mode.png)

## 12. Crossover and DSP

The Crossover tab holds the signal chain between the amplifier input and the drivers. The pictures in this chapter
show a box with two drivers.

### 12.1 The signal chain

**Signal chain** shows the editor in place of the 3D view. Elements, or Signal chain again, brings the view back.

![The signal chain after the 2-way preset](images/ref_xo_chain.png)

The palette on the left has the blocks in five groups:

| Group | Blocks |
|---|---|
| Filters | High-pass, Low-pass, Band-pass, All-pass |
| Crossovers | Crossover 2-way, Crossover 3-way |
| EQ | Parametric EQ, Notch, Shelf |
| Level and time | Gain, Delay, Polarity |
| Routing | Mixer, Input, Output |

- Drag a block onto a wire to insert it, or onto empty space to place it. Or click the block, then the canvas.
- Drag from a block's output on the right to another block's input on the left to wire them.
- Delete removes the selection. A removed block's wire closes.
- Double-click a block, or press Enter, to edit it in the docked tool.
- Middle-drag pans, the wheel zooms, F fits.
- Blocks stay where you put them. Arrange lays them all out again.

Each output drives one or more drivers. The chain starts with one output per driver and no blocks.

### 12.2 Blocks and outputs

A block's tool has its type, slope, frequencies, Q, gain or delay, and Bypass. Filter families are Linkwitz-Riley,
Butterworth, Bessel and Variable Q. A plot shows the block's response. OK keeps it as one undo step, Cancel goes back.

![The tool of the Crossover 2-way block, docked in place of the tree](images/ref_xo_block.png)

Every change to the chain redraws the curves at once, without a run. A new block, a changed value or a block's
preview keeps the plot's zoom, and the results stay up to date. No new row appears in the Analysis tab.

An output's tool lists the drivers on that output, Invert signal and the wiring. Several drivers on one output are
wired in series or in parallel, in an order you set. The amplifier then sees the combined load.

### 12.3 Presets

**2-way** and **3-way** build a linked crossover from the input to one output per band. Each driver gets a band. The
largest cone goes low. Set the crossover frequency, type and slope.

![Crossover > 2-way: the band of each driver, the frequency, the family and the slope](images/ref_xo_2way.png){small}

The SPL tab then shows each output and the sum. The Crossover tab shows each output's filter.

![The SPL tab with the 2-way crossover: each output and the sum](images/ref_xo_spl.png)

![The Crossover tab: the low and high outputs of the 2-way crossover](images/ref_xo_outputs.png)

### 12.4 DSP settings and export

**DSP settings** sets the filters as digital biquads at 44.1, 48 or 96 kHz, or as the analog prototype. **Bypass DSP**
plays all drivers at input level and keeps the chain. **Export DSP** writes the biquads per output at the sample rate,
for miniDSP or Equalizer APO.

## 13. Measurements

A library entry can carry measured data. Open the entry page in the driver library.

| Data | Use |
|---|---|
| Impedance, ZMA | Import ZMA... reads a `.zma` file or a DATS or CLIO export of the free-air impedance. It fits the whole curve at once: Le, L2 and R2 with Re held. Measured Re, Fs, Qms and Bl replace typed values that are off by more than 2 %. |
| Fit Le, L2, R2 only... | Fits the voice coil alone at 300-3000 Hz with Re held. Uses the entry's ZMA, or an impedance file in free air or in the cabinet. |
| Fit Fs, Qms, Qes only... | Fits the suspension to a free-air curve near its resonance, Re and the coil held. Uses the entry's ZMA when it is a free-air curve, else a file. |
| Response, FRD | Import FRD... reads the measured response. Set Condition, Distance, Drive and Transition. Condition is infinite baffle or free field. |

The two partial fits sit on one row under the impedance. With a ZMA attached, they fit it and open no file dialog.
Remove the ZMA to fit to a file.

Fit Fs, Qms, Qes fits the curve from Fs / 2.5 to Fs × 2.5. Mms stays as it is. Cms and Bl follow from the fit. Fs,
Qms and Bl go into their fields. A curve without the low side of the peak is refused. The reason is on the fit's
line and in the button's tooltip. Datasheet values often differ from a real driver by several %. A measured curve
gives the driver the model needs.

A value corrected by a fit is tinted in the accent colour. Its tooltip gives the datasheet and the measured value. The
fit's line beside the buttons gives the fit error and the fitted values. Data that stop below the band are refused
with the reason. A file that is no impedance, such as an SPL file, is refused too.

A measured value replaces the file's stated values that follow from it, such as a WinISD file's Qts and Rms. They
were the datasheet's set and no longer check the entry. Qes and Vas then show what the measured values give. Their
tooltips give the file's values.

The FRD corrects the simulated driver. Below the transition frequency SolidWaves uses its own simulation, above it the
measurement. The two are blended over one octave. The measurement carries what a piston model lacks: cone break-up,
the dome and the cone's own directivity. The driver's position still comes from the 3D model.

In the Driver tool, Use FRD & ZMA data switches the measurements on or off for that driver. Off: T/S values only.

Right-click the SPL plot > Frequency range to extend the plots above the run with each driver's FRD. That part is
shaded and has no cabinet, port or line effects.

The library imports WinISD `.wdr`, DATS and CLIO `.txt`, Hornresp records and Dayton Audio packages. A Dayton package
becomes one entry with its T/S values, ZMA and 0° FRD. Choose the `.zip` or any file of the unpacked folder. Fields
the package does not give are marked until you type them. A Hornresp record brings a plain Le. Fit Le, L2, R2 only
adds L2 and R2.

## 14. Settings and air

### 14.1 The Settings window

File > Settings has sections on the left and a search field. Each row's tooltip explains it. Restore defaults resets a
section. OK, Cancel and Apply act on all sections.

![File > Settings, Controls: the mouse of the 3D view](images/ref_settings_window.png){small}

| Section | Settings |
|---|---|
| Appearance | Theme: dark, light or follow the system. Interface scale, 3D background, Check paths line thickness, Edge pick sensitivity, Origin and axes. |
| Air | Local air, Temperature, Altitude, Relative humidity, with the speed of sound and density shown. |
| Results | Markers, Max SPL, Accuracy band, Results tabs shown and their order. |
| Geometry | Replace geometry, Watch the STEP file, Distance, Area change, Angle. |
| Tier 2 | Memory for 3D fields. Auto: a quarter of the free memory, at most 2 GB. Memory cap: the largest share of the free memory a run may take. Auto: 75 %. |
| Controls | The 3D view's mouse. Orbit: middle, left or right button. Pan: Shift + left, middle or right button. Ctrl + middle-drag always pans. Invert orbit up and down, Invert zoom direction, Zoom step per wheel notch with Auto at 15 %, Zoom toward the pointer. |
| Colours | The colours of the 3D view, the path lines and the plots. |

**Controls.** The defaults: middle-drag turns the view, Shift + left-drag pans, the wheel zooms toward the pointer.
To turn the view with a left-drag, set Orbit to Left button and Pan to Middle button. Pan never takes the orbit's
button.

**Edge pick sensitivity** sets how close to an edge on screen a click takes it, in pixels. Tab cycles through the
edges in range.

**Colours.** To change one colour in place, right-click an air space's swatch in the tree or the Paths tab. A plot's
key entry works the same way.

### 14.2 Air

Local air off uses standard air: 1.20 kg/m³ and 343 m/s. Local air on uses the temperature, altitude and humidity.
The speed of sound changes by about 0.6 m/s per °C. Tunings shift by about 1 % per 5 °C. Altitude sets the pressure
and with it the density. Humidity has a small effect.

A project can carry its own air: Simulation settings > Air > This project. It is saved in the project file, for the
conditions of a measurement. The line below the fields shows the speed of sound and the density.

![Simulation settings, Air tab](images/ref_settings_air.png){small}

## 15. Quick reference

| Task | Command | Section |
|---|---|---|
| Import a STEP file | File > New project from STEP... (Ctrl+N) | 3.1, 5.2 |
| Open or save a project | File > Open project... (Ctrl+O), Save project (Ctrl+S) | 3.10, 8.1 |
| Heal an assembly of panels | The Healing panel. Later: right-click the STEP file > Heal assembly... | 8.2 |
| Load a new export of the cabinet | File > Replace geometry... (Ctrl+R) | 8.3 |
| Place a driver | Elements > Driver (D) | 3.2, 9.3 |
| Place a passive radiator | Elements > Passive radiator | 9.4 |
| Define a port | Elements > Port (P) | 3.3, 9.5 |
| Define a mouth, throat, interface or cap | Elements > Boundary (B), Role | 4, 9.2 |
| Pick a surface | Surface selection: Detected (1), Geometry (2), Driver surfaces | 7 |
| Define a brace | Elements > Brace, or right-click a detected plate | 9.6 |
| Stuff an air space | Right-click the air space > Edit stuffing... | 4.1, 9.7 |
| Set the floor and walls | Elements > Environment | 3.4, 9.8 |
| Set the listening point | Elements > Ear | 3.5, 9.9 |
| See how Tier 1 models the air | Analysis > Check paths (Ctrl+P) | 3.6, 9.11 |
| Textbook values | Analysis > Tier 0 | 10.1 |
| Run Tier 1 | Analysis > Tier 1 (F5) | 3.7, 10.2 |
| Run Tier 2 | Analysis > Tier 2 | 3.9, 10.3 |
| Set one air space to Tier 2 | Right-click the air space > Model > Tier 2 (FEM) | 10.3 |
| Change ranges, mesh and solver | Analysis > Simulation settings | 10.4 |
| Install the fast solver | Simulation settings > Tier 2 > Get Intel MKL... | 1.5 |
| Read the plots | The Results pane | 3.8, 11 |
| Compare runs | The Analysis tab: tick the box beside a row | 11.4 |
| Show the pressure along the lines | Line tab > Show in 3D view | 11.5 |
| Show the field on a plane, place probes | Results > Section plot | 11.6 |
| Save the 3D view as a picture | Results > Image | 2.3 |
| Export curves | Results > Export | 8.4 |
| Add a crossover | Crossover > 2-way, 3-way or Signal chain | 12 |
| Edit drivers and measurements | Tools > Driver library | 9.10, 13 |
| Change the mouse, colours, memory cap | File > Settings... | 14.1 |

## 16. Change log

### 0.1 beta, December 2026

The first public release.

What you'll notice:
- **Import and define on the CAD model.** A STEP file of the cabinet becomes air spaces. Drivers, ports, mouths,
  openings and stuffing are clicked on the real geometry. Model check names faults in the import and how to heal them.
- **Check paths** draws the middle line of every line and horn and lists the areas along it.
- **Three tiers.** Tier 0 gives textbook values. Tier 1 runs a 1D network in seconds and shows the frequency up to which
  it holds. Tier 2 solves the air inside in 3D with FEM.
- **Tier 2 window.** Before a run it shows the mesh points, the memory and the time per FEM group. The auto mesh size is
  capped at 150,000 mesh points per group. A run that needs more than the memory cap is refused. The cap is 75 % of
  the free memory by default.
- **Fast solver.** With Intel oneMKL 2026 installed, Tier 2 solves with PARDISO. Without it, SuperLU gives the same
  results in a longer run. Simulation settings > Tier 2 finds MKL or points to Intel's download.
- **Results:** impedance, SPL, cone excursion, port and mouth velocity, the Line tab with the area and the pressure along
  each line, and the 3D pressure field. Every run adds a numbered row to the Analysis tab. A project stores its results
  and opens them without a run.
- **Mouse as in SolidWorks.** Middle-drag turns the view, Shift + left-drag pans. File > Settings > Controls changes
  the buttons and the zoom.
- **Seven example designs** with starter projects: sealed, ported, bandpass, transmission line, front-loaded horn,
  back-loaded horn and compound horn.
- **Three documents** in the folder `guides`: the User Guide, About SolidWaves and the SolidWaves Reference Suite.

Known limits:
- Windows only. The build is not code-signed.
- The outside is modelled as pistons in both tiers. The cabinet's diffraction and the baffle step are not modelled.
  About SolidWaves gives the accuracy limits in chapter 6 and the known limitations in chapter 8.
- Panel flex and leaks are not modelled.
