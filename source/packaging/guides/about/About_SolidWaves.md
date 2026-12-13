# About SolidWaves
<!-- subtitle: Version 0.1 beta. How the engine works, how it is checked and where its limits are. -->

## About this document

**Purpose.** This document explains what SolidWaves computes and how. It states how far each result can be trusted
and what this version does not model yet. It is the companion of the SolidWaves User Guide, which describes how to use
the program.

**Who it is for.** It is written for loudspeaker designers who know Thiele/Small parameters, ports, horns and stuffing.
Knowledge of CAD helps. Numerical methods are explained where they are used. A few equations are kept, each with a
short explanation.

**How it is organised.** Each chapter builds on the ones before it.

| Chapter | Content |
|---|---|
| 1 | The three levels of modelling and what each one covers. |
| 2 | How the STEP file becomes air spaces, chambers and lines. |
| 3 | The textbook values of Tier 0, the 1D network of Tier 1, the driver and the radiation. |
| 4 | Wall losses, port losses, QB, QP and the stuffing model. |
| 5 | The 3D solve of Tier 2, its solvers and its memory rule. |
| 6 | The accuracy band and what makes a run fast. |
| 7 | What SolidWaves is checked against, with the results against measured builds. |
| 8 | What this version does not do yet, what to watch for and what to do about it. |

**Conventions.** Names in the app are written as the app shows them. A menu path reads Analysis > Tier 2. Air spaces,
drivers and boundaries carry the names of the tree: Air 1, Driver 1, Port 1. Section numbers refer to this document
unless the User Guide is named.

**Terms.** These terms are used throughout.

| Term | Meaning |
|---|---|
| Air space | A connected volume of air inside the cabinet, named Air 1, Air 2 and so on. |
| Exterior | The air outside the cabinet. |
| Surface | A driver, a port end or a boundary placed in the air. Surfaces split the air into air spaces. |
| Boundary | A surface with a role: mouth, throat, interface or cap. |
| Opening | Where an air space meets another space or the outside: a driver side, a port end, an interface or a mouth. |
| Chamber | An air space modelled as one lumped volume. |
| Line | An air space modelled by its cross-section area along a path: a duct, horn or transmission line. |
| Middle path | The path along the middle of a line, from which its length and area profile are measured. |
| FEM group | Air spaces that touch and are solved together in one Tier 2 FEM. |
| Mesh points | The points of the FEM mesh where the pressure is solved. |
| Accuracy band | The red band on the plots above the frequency where Tier 1 loses accuracy. |

## 1. Three tiers

SolidWaves computes a loudspeaker enclosure from the CAD model of its cabinet. It reads the air inside and decides how
to model each air space. It then solves the driver, the air and the radiation together.

SolidWaves has three tiers. Each one models more of the physics and takes longer.

| Tier | What it is | Valid up to |
|---|---|---|
| Tier 0 | Closed-form textbook values: box tunings, alignments, quarter-waves, the baffle step. No mesh and no solve. | The formulas' own limits. |
| Tier 1 | A 1D network of chambers, lines, ports and drivers. The areas and lengths are measured from the CAD air. | The accuracy limit set by the size of the cabinet and its passages. |
| Tier 2 | A 3D FEM of the air inside the cabinet, coupled to the same network. | The Tier 2 range. The radiation outside stays as in Tier 1. |

![The parts of a simulation. The tiers differ only in how they model the air inside the cabinet. The signal chain, the driver and the radiation outside are the same in every tier.](images/tiers.png)

Tier 1 runs in seconds to minutes and covers most of the range of a subwoofer or a bass cabinet. Tier 2 takes longer.
It holds where a chamber stops acting as one volume and where a fold changes the path length. It also holds where a
passage is wide against the wavelength.

A typical design starts with Tier 1. The accuracy band, section 6.1, shows where Tier 1 may lose accuracy. Tier 2
then checks that part of the range, or the whole design.

## 2. From the CAD model to air spaces

### 2.1 From STEP to air spaces

The STEP file describes the wood, not the air. SolidWaves puts a box round the model and subtracts the solid. What is
left is the air. Air that reaches the box's edge is the outside, called Exterior. Every other connected piece of air
is an enclosed air space. A space under 10 cm³ is a sliver between touching faces and is never modelled.

Drivers, ports and boundaries are surfaces in that air. Each surface cuts the air further. A boundary across a passage
turns one air space into two. The program lists the result after every change.

![A 4th-order bandpass box in section. The driver and the two ends of Port 1 are surfaces. They split the air inside into Air 1, Air 2 and the port's bore, Air 3.](images/air_spaces.png)

The model check also tests whether the cabinet is a 2.5D extrusion. Such a cabinet is one section repeated along an
axis, as many folded horns are built. The lines of such a model are measured on the 2D section, which is much faster
than in 3D. Section 2.4 describes how.

### 2.2 Chambers and lines

Each enclosed air space becomes a chamber or a line.

- A **chamber** is one lumped volume. Its whole air has one pressure. It acts as an acoustic spring.
- A **line** is a duct, horn or transmission line. Pressure and flow change along its length. SolidWaves models it by
  its cross-section area along its path, S(x).

The rule, simplified:

- A space with two openings, neither a driver, is a line. The flow passes through it, as in a port or a horn.
- A space with one opening and a closed far end is a closed line: a transmission line or a tapped horn. Drivers
  along it are tapped in where they sit.
- A space with a driver at one end and a length large against the wavelength is a line.
- Every other space is a chamber.

An interface between two spaces keeps their kind. A chamber split by an interface stays a chamber, and a line split
by one stays a line. A throat, a port end or a mouth is different: each side is judged on its own. You can
override the rule for each space with Model in its right-click menu.

A chamber of volume V is a spring for the air. Its acoustic compliance is

```latex
C_A = \frac{V}{\rho c^2}
```

ρ is the density of air and c the speed of sound. A larger box is a softer spring.

### 2.3 The middle path

A line's length and area profile come from the CAD air, not from a drawing. SolidWaves solves the flow of air through
the passage as if it were very slow:

```latex
\nabla^2 \phi = 0
```

This is the potential flow. φ is 0 at one end and 1 at the other. The surfaces where φ is constant are the wavefronts
at low frequency. Their areas give S(x), and their spacing gives the path length. The flow follows the middle of the
passage, round folds and past braces. The 1D length is chosen so that the line keeps the volume and the air mass of
the passage.

![A folded line in section, solved as above. The blue lines are surfaces of constant φ, the low-frequency wavefronts. The orange line joins their centres. On the right, the width across the flow along the path. Times the depth W, it is the area profile S(x) that Tier 1 uses.](images/middle_path.png)

A closed line has no second end. SolidWaves finds its deepest dead end from a second flow: air compressed everywhere,
leaving only through the open end. The point the air comes from is the closed end.

Analysis > Check paths draws the middle path of every line in the 3D view. The drawn line follows the centre of the
moving air. Where the air passes a motor on one side, the line passes it on that side.
Where the flow divides round the motor, the line runs through the motor's place, as the sound does. A port's outer end
counts as a mouth, so the air behind a port is drawn through the port. The drawn line is a view of the paths. Tier 1
measures each line's length and area profile itself, as described above.

![Check paths on the Back_Loaded_Horn example, in section. The line of Air 1 runs from the throat at the top along the middle of the folded passage to the mouth.](images/check_paths_blh.png){small}

Where the flow of one line splits into parallel paths of different length, a single S(x) no longer describes it. Check
paths reports such a fork and proposes interfaces that cut the line into parts. It proposes cuts for side branches
and pockets too, so each part gets a path of its own. A proposed cut must close the part off as the model builds
it. Where it does not, the nearest plane that closes it is proposed. Without one, the cut is left out, and the Log
says why. Mirror-image paths of a symmetric design are found and measured once.

### 2.4 Lines of a 2.5D extrusion

A line of a 2.5D extrusion is measured on its 2D section, the cut through the middle of its depth W. The section
gives the same line as a 3D mesh would. On the reference designs that are extrusions, the two agree within 0.4 % on
every impedance feature. Three parts of the build are not uniform along the depth, and each is counted as built.

**A cut-out's bore.** The section cuts a driver's bore at mid-depth, where it looks like a slot across the whole
depth. Each point in that slot keeps only the bore's own depth along the axis. The section then holds the air of the
build to a few mL.

**The driver's near field.** The air next to a driver face does not flow evenly over the depth. Its static flow is
split into depth modes cos(nπz/W), each a 2D problem on the section:

```latex
-\nabla^2 u_n + \left(\frac{n\pi}{W}\right)^2 u_n = 0
```

u<sub>n</sub> is the flow potential of mode n. Mode 0 carries the flow to the open ends. Mode n dies out within
W/(nπ) of the face, so it is solved there only. The energies of the modes add up to the face's air mass to the open
end. The part the 1D line already holds is taken off, as in a 3D solve.

**A body inside the line.** A motor or another body takes its share of the depth. The modes are then solved together
over the air only. The line's flow loses what the body blocks, and its air mass rises by that much.

Tapped horns are measured this way too, with the motor in the line.

### 2.5 Assemblies and healing

A STEP file exported from a manufacturing model is often an assembly of separate panels. Their joints have clearances,
and the panels have screw holes. Air would leak through both, so SolidWaves heals the assembly into one closed solid
first. The STEP file itself is not changed.

Healing does the following, each step set in the Healing panel:

- Joints between different bodies are glued up to a width of 1 mm by default. Gaps up to 3 mm are listed.
- Dead-end holes and the screw holes round a driver's cut-out are filled up to 15 mm across by default.
- Holes that run to the outside air are filled as leaks. A hole between two inner spaces stays open unless Fill
  through-holes too is ticked.
- Bodies you leave out, such as a grille or a foot, are removed.
- Sealed pockets under 1 cm³ are closed, and the result is sewn into one solid.

The view shows what is glued, what is filled and what is left open. A joint left open is shown in red. Raise the glue
width in Healing settings... until no joint stays open.

## 3. Tier 0 and Tier 1

### 3.1 Tier 0

Tier 0 uses textbook formulas only. One example is the tuning of a vented box:

```latex
f_b = \frac{c}{2\pi}\sqrt{\frac{S_p}{V_b \, L_\mathrm{eff}}}
```

S<sub>p</sub> is the port area, V<sub>b</sub> the box volume and L<sub>eff</sub> the port length with its end
corrections. Tier 0 gives such values as a check and a starting point. Tier 1 does not use them.

### 3.2 Tier 1: a network

Tier 1 joins every part into one network, like an electrical circuit. Pressure p plays the role of voltage. The volume
velocity U, the air flow in m³/s, acts as the current.

![The Tier 1 network of a vented box. The cone couples the voice coil to the air on both sides. Each opening to the outside radiates, and the ear sums all sources.](images/network.png)

Sound in air obeys the wave equation. At one frequency it reads

```latex
\nabla^2 p + k^2 p = 0, \qquad k = \frac{\omega}{c}
```

k is the wavenumber: 2π divided by the wavelength. In a line the wave travels along one axis only. A short piece of
line of length L and area S then links the pressure and flow at its two ends:

```latex
\begin{bmatrix} p_1 \\ U_1 \end{bmatrix} =
\begin{bmatrix} \cos kL & j Z_0 \sin kL \\ \dfrac{j \sin kL}{Z_0} & \cos kL \end{bmatrix}
\begin{bmatrix} p_2 \\ U_2 \end{bmatrix}, \qquad Z_0 = \frac{\rho c}{S}
```

This is the transfer matrix. Tier 1 chains one such matrix per slice of the line, each with its own area. A horn or
tapered line is many slices of different areas.

Air rubbing on the walls of a line loses energy. This makes the wavenumber complex, after Kirchhoff:

```latex
k = \frac{\omega}{c} + (1-j)\,\frac{P}{2Sc}\sqrt{\frac{\omega\nu}{2}}\left(1+\frac{\gamma-1}{\sqrt{Pr}}\right)
```

P is the wetted perimeter, ν the viscosity of air, γ and Pr constants of air. The second term damps the wave. It is
large in narrow passages and small in wide ones. The characteristic impedance Z<sub>0</sub> takes the same loss to
the same order, after Keefe. The viscous layer then acts on the flow and the thermal layer on the pressure. Section 4.1
describes all losses.

Where a line enters a chamber, the air moving in and out of the opening adds mass. Tier 1 works out this end
correction from a potential flow of chamber and line together. Junctions between lines get their own masses the same
way.

Once built, the network is small. Tier 1 solves it in milliseconds per frequency. Changes to the driver, the drive,
the ear or the signal chain therefore show at once. Only a change of the geometry or the boundaries needs the lines
measured again.

### 3.3 The driver

A driver links the electrical side to the air. Two equations describe it:

```latex
E = Z_e\, i + Bl\, u
```

```latex
Bl\, i = Z_m\, u + S_d\,(p_\mathrm{front} - p_\mathrm{rear}), \qquad Z_m = R_{ms} + j\omega M_m + \frac{1}{j\omega C_{ms}}
```

E is the voltage, i the current and u the cone velocity. The first equation says the voltage drives a current through
the coil, less the back voltage of the moving coil. The second says the force on the coil moves the cone. Its mass,
suspension and losses resist, and so does the air pressure on both sides.

The voice coil's electrical impedance uses the LR-2 model:

```latex
Z_e = R_e + j\omega L_e + \frac{j\omega L_2 R_2}{R_2 + j\omega L_2}
```

Re and Le are the familiar values. L2 and R2 add the losses in the motor's iron. They make the impedance rise more
slowly with frequency than a plain inductance does. A fit to a measured impedance finds them. Without L2 and R2 the
model is the plain Re + jωLe.

**The moving mass.** A published Mms is measured on a driver in free air. It holds the air load of a thin disk moving
in free space, 8ρa³/3 for both faces together, after Lamb. Here a is the radius of the piston of area Sd. Each face holds
half of it. The model supplies each face's own air load and takes that half off Mms:

- A face that radiates gets its air load from its radiation impedance in the network.
- A face in the Tier 2 FEM gets it from the field. With both faces in the FEM, the moving mass is Mms − 8ρa³/3.
- A face that opens into a Tier 1 chamber or line carries the air mass in and next to its cut-out. Tier 1 works it
  out from the cut-out, the panel thickness and the space behind it. Side walls close to the driver add to it.

Tier 0 uses Mms as published.

The motor proxy, a cylinder for the magnet and basket, takes its volume out of the space behind the driver. The air in
the cone's dish, the cone volume, is added to the space in front and taken from the space behind. This holds wherever
each side is inside air, in both tiers.

### 3.4 Radiation

Every opening to the outside and every driver front facing out radiates. Both tiers treat each as a piston with its
radiation impedance: the air mass and resistance the piston pushes against. Pistons close to each other also load each
other. The pressure at the ear sums all sources, each with its own distance:

```latex
p(r) = \frac{j\omega\rho\, U}{4\pi r}\, e^{-jkr}
```

U is the source's volume velocity and r its distance to the ear. A floor or a wall adds a mirror source behind the
plane. That is how half, quarter and eighth space are modelled. A driver's measured FRD adds its break-up and its own
directivity above a transition frequency. Section 8.1 describes what this model of the outside leaves out.

## 4. Losses and stuffing

### 4.1 The losses

| Loss | Tier 1 | Tier 2 |
|---|---|---|
| Walls of lines and ports | Kirchhoff's complex wavenumber and characteristic impedance, section 3.2. | The thermal layer as a normal admittance. The viscous layer on the pressure gradient along the wall. |
| Walls of chambers | The thermal layer. | As for lines, on every wall. |
| Port ends | Ingard's viscous end loss at both ends of every Port element. | Held by the FEM where the panel round the end is FEM air. Ingard's term at a bore's outer opening. |
| QB | The box loss Q of a chamber, as in Thiele/Small. A constant loss factor on its compliance. | The same. |
| QP | The port loss Q for flow, flare and edge losses. A resistance at the port's outer end. | The same. |
| Stuffing | An equivalent fluid after a random-fibre model, section 4.2. | The same fluid, averaged over the space. |

**The wall layers.** Two thin layers of air lie on every wall. In the viscous layer the air's motion along the wall
falls to zero. In the thermal layer the air's temperature follows the wall's. At 50 Hz the viscous layer is 0.3 mm
thick. Both grow thinner as 1/√f.

Tier 2 puts the thermal layer on every wall as a normal admittance: the wall gives a little under the pressure. The
viscous layer acts on the pressure gradient along the wall, after Berggren, Bernland and Noreland. That is where the
air moves along the wall, as in a port's bore. For a wave grazing along a wall, both terms give Kirchhoff's loss.

Tier 1 has no flow field. In a line or a port, Kirchhoff's characteristic impedance holds both layers. The viscous
layer acts on the flow and the thermal layer on the pressure. A chamber below its first mode has no flow along its walls. It gets the
thermal layer only, over its walls without the openings.

**The port ends.** Where the flow turns into a port's end, it rubs along the panel round the opening. Ingard gives
this loss as the bore's wall loss over one more radius at each end:

```latex
R = \frac{R_s P a}{S^2}, \qquad R_s = \sqrt{\frac{\omega \rho \mu}{2}}, \qquad a = \sqrt{\frac{S}{\pi}}
```

R is a series resistance at the end. S is the opening's area, P its rim and μ the viscosity of air. A slot takes the
radius of a circle of the same area. Tier 1 adds R at both ends of every Port element. A line's mouth or throat and an
interface get none. Tier 2 holds this loss in the FEM wherever the panel round the end is FEM air. It adds R at a
bore's outer opening, where the outside has no panel in the model.

**QP** sits at the port's outer end in both tiers. Its tuning comes from the chamber's air without the port's own.

**Not modelled** in Tier 1: the viscous loss where the flow leaves the cone. Tier 2 holds it where the cone faces FEM
air. It is a small share of a box's wall loss.

### 4.2 How SolidWaves models stuffing

Stuffing makes the air in the space behave as a different gas. Its density and stiffness become complex and depend on
frequency. A stuffed chamber looks larger at low frequency. A stuffed line has lower and better damped resonances.

SolidWaves treats stuffing as an equivalent fluid after Tarnow's random-fibre model. Each fibre is a cylinder in air,
screened by the fibres around it. The air's drag on the fibres follows Spielman and Goren's law for cylinders. Its
strength is the flow resistivity σ, worked out from the packed density ρ<sub>m</sub> and the fibre diameter d:

| Material | Fibre diameter | Flow resistivity law |
|---|---|---|
| Polyester fibre | 20 µm | Bies and Hansen: σ = 3.18·10⁻⁹ ρ<sub>m</sub><sup>1.53</sup> / d² |
| Wool | 25 µm | Garai and Pompoli: σ = 25.989·10⁻⁹ ρ<sub>m</sub><sup>1.404</sup> / d² |
| Glass / mineral wool | 7 µm | Bies and Hansen |

A typed flow resistivity overrides the law. Polyester's default, 20 µm with Bies and Hansen's law, is fitted once over
every measured stuffed line in the reference designs.

The fibres also exchange heat with the air and stay at a fixed temperature. This softens the air and lowers the speed
of sound. The fibre frame is fixed by default: the fibres are held by the walls. A moving frame after Panneton is an
option for loose fill. It adds the fibres' mass to the air at low frequency.

A stuffed stretch of line is a uniform duct of this fluid. A stuffed chamber gains the compliance of its fill, for the
share of its volume that is filled. In a chamber only the stiffness counts, which both frames share.

**Sources**

- V. Tarnow, "Compressibility of air in fibrous materials", JASA 99(5), 1996. "Calculation of the dynamic air flow
  resistivity of fiber materials", JASA 102(3), 1997.
- L. A. Spielman and S. L. Goren, "Model for predicting pressure drop and filtration efficiency in fibrous media",
  Environ. Sci. Technol. 2(4), 1968.
- D. A. Bies and C. H. Hansen, Applied Acoustics 13, 1980.
- M. Garai and F. Pompoli, Applied Acoustics 66(12), 2005.
- J. F. Allard and N. Atalla, Propagation of Sound in Porous Media, 2nd ed., Wiley, 2009.
- R. Panneton, "Comments on the limp frame equivalent fluid model for porous media", JASA 122(6), 2007.
- G. Kirchhoff, Pogg. Ann. 134, 1868, for the wall losses of section 3.2.
- D. H. Keefe, "Acoustical wave propagation in cylindrical ducts", JASA 75(1), 1984, for the characteristic
  impedance with wall losses.
- M. Berggren, A. Bernland and D. Noreland, "Acoustic boundary layers as boundary conditions", J. Comput. Phys. 371,
  2018, for Tier 2's wall layers.
- U. Ingard, "On the theory and design of acoustic resonators", JASA 25(6), 1953, for the viscous loss at a port's
  ends.

## 5. Tier 2: the FEM

### 5.1 The mesh and the reduced model

Tier 2 solves the wave equation in the full 3D air of the cabinet. SolidWaves meshes the air into small elements and
solves the pressure at every mesh point, frequency by frequency. This is the finite element method, FEM.

The FEM sees what Tier 1 cannot. Standing waves across a chamber, flow round sharp folds and a driver close to a wall
are all in it. Drivers inside the cabinet are cut into the mesh as thin surfaces with pressure on both sides. Port
bores are air in the mesh. Air spaces that touch are one FEM group. The interfaces between them lie inside the mesh.

**The mesh.** The automatic mesh size follows the highest frequency of the Tier 2 range. It is 18 elements per
wavelength, and at most 1/15 of the space's size. A FEM group is held to 150,000 mesh points. A group above that is
meshed again coarser, but never coarser than 6 elements per wavelength and a fifth of the space. Simulation settings >
Tier 2 > Mesh size sets a size of your own. Mesh quality High uses quadratic elements, which are accurate on a coarse
mesh. Draft uses linear elements and needs a finer mesh.

**The range.** With Auto f max, the Tier 2 range ends at the Tier 1 f max, at most 500 Hz. Where Tier 1 runs higher,
the FEM is solved a sixth of an octave further on the same mesh. Over that band the result moves over to Tier 1
without a step.

**The coupling.** The FEM result is reduced to a small model. It links the pressures and flows at the openings of the
FEM group. These are the driver sides, the port ends, the interfaces and the mouths. In the network, that small model takes the
place of the chambers and lines. The outside radiation, the drivers and the signal chain stay as in Tier 1.

**The solver.** Simulation settings > Tier 2 > Solver offers two choices that give the same result.

- **Reduced model**, the default, solves a few frequencies fully and fits the rest. The fit is checked against the
  full FEM at every frequency. A frequency that fails the check is solved fully. Section 5.2 describes the memory the
  check needs.
- **Direct** solves every frequency fully. It is slower.

Tier 2 has the losses of section 4.1 by default. Simulation settings > Tier 2 > Losses switches them off.

### 5.2 How PARDISO is used

Every frequency the FEM solves fully is one large system, with one equation per mesh point. The direct solver
does this at every frequency, the reduced model at a few. SolidWaves solves each system directly. It uses PARDISO from
Intel's oneMKL when MKL is installed, else SuperLU from SciPy. Both give the same result. MKL is free, but its licence
does not let SolidWaves ship it. The User Guide, chapter 1, installs it.

**Why PARDISO is faster.** The system is a sum of fixed matrices, each times a factor that depends on frequency. Its
pattern is therefore the same at every frequency. PARDISO orders the unknowns and plans the solve once per mesh.
Each frequency then costs only the numerical solve. The matrix is also symmetric, so PARDISO stores and solves only
its upper half. SuperLU orders, plans and solves the whole matrix at every frequency. A lossless run solves real
numbers, a lossy run complex ones.

**Processes and cores.** Each FEM group runs in its own process. Several groups run at once where the cores and the
memory allow. PARDISO in a process can use several cores when MKL's threading library is found beside it. Otherwise
each solve runs on one core. With the direct solver, a group's frequencies can also be shared out to several
processes. Tier 1's path measurements use PARDISO too where it loads.

**When SuperLU takes over.**

- MKL not found or incomplete: SuperLU for the whole run. The Log line "Tier 2 solver: SuperLU." gives the reason.
- PARDISO fails on a mesh, for its memory or in its planning: SuperLU for the rest of that group. The Log line
  "Tier 2 Air 1: SuperLU used." gives the reason.
- A frequency on a cavity mode makes the matrix nearly singular. PARDISO then perturbs its pivots. That one solve is
  done again by SuperLU. The Log counts them, as in "Tier 2 Air 1: SuperLU took 2 solves near a cavity mode."

**The reduced model's check.** The check needs working memory that grows with the mesh and the fit. Where that fits
in the free memory, the check is fast. Where it does not, the check runs in a slower form that needs less memory. The
result is the same.

**The memory rule.** Before a run, SolidWaves works out each FEM group's memory from its mesh points. It adds three
parts:

- The solver's own memory, estimated from the mesh points. A lossy run needs more.
- 0.5 GB for the process.
- 5 kB per mesh point for a lossless run and 10 kB for a lossy one. This holds the mesh, the matrices and the field.
  Where the reduced model's fit and check need more, that counts.

The rule was checked against the measured peak memory of 13 groups of 3,000 to 300,000 mesh points. Groups of 100,000
mesh points and more read within -4 % to +25 %. Small groups read high, up to about 3 times the measured peak, because
of the fixed 0.5 GB.

The groups that run at once must fit under the memory cap, the largest first. The cap is 75 % of the memory free when
the run is planned. File > Settings > Tier 2 > Memory cap sets it from 25 to 95 %. The other groups wait for a free
process. The processes are at most the logical cores less a reserve of 2 cores, or 1/8 of them when that is more. A
group that alone does not fit is refused before it starts. The text reads "Air 1 needs 19.4 GB, above the cap of
18.8 GB. Increase the memory cap in Settings > Tier 2 or use a larger mesh size."

![The Tier 2 window before a run on the Ported_Box example. Each FEM group shows its mesh, mesh points, memory and time. Peak memory counts the groups that run at once.](images/pb17_tier2_popup.png)

### 5.3 Where the FEM does not run

Each space keeps a Tier 1 model in the network. At the FEM frequencies the FEM takes its place. Elsewhere the Tier 1
model carries the result. How much of Tier 1 is kept depends on how Tier 2 was started.

- **A space set to Tier 2 alone,** with Model > Tier 2 (FEM) in its right-click menu. Tier 1 runs as usual. Below and
  above the Tier 2 range the space runs as its Tier 1 chamber or line. So does a group whose FEM fails.
- **Analysis > Tier 2,** all air spaces as FEM. Tier 1's path measurements are skipped, which saves their time. Tier 1
  runs over the Tier 2 range only. A port with a QP keeps its Tier 1 line, which the port loss needs. When a run fails
  or is stopped, the last result stays shown. Without a last result, the group runs as plain chambers.

The Log names the model used outside the FEM. An example is "Air 1 + Air 2: FEM 10-500 Hz, Tier 1 line + chamber
outside". A
space the FEM cannot take, such as one without a driver or an opening, keeps its Tier 1 model. The Log says why.

## 6. Accuracy and speed

### 6.1 Accuracy limits

Each model holds below a certain frequency. Without a Tier 2 result, SolidWaves draws the lowest of these as the
accuracy band.

| Limit | Frequency | Reason |
|---|---|---|
| Cross-mode of a line | c / 2w | Above it, a wave fits across the line's width w. The 1D model misses it. |
| First standing wave of a chamber | c / 2L | Above it, a chamber of length L is no longer one pressure. |
| Fold limit of a folded line | 0.080 c / √ΣE² | E: how much wider each turn is than its legs. Below it, a folded line is within about 3 % of Tier 2. |
| Baffle step | c / πW | W is the baffle width. The cabinet's diffraction is not modelled. |
| Box size | ka = 1 | k times the cabinet's equivalent radius. Above it, the cabinet shapes the radiation. |

![Tier 1 SPL of the Ported_Box example. The red band above 212 Hz marks where Tier 1 may lose accuracy. Its label names the limit.](images/pb12_spl.png){small}

One constant cannot fit every folded design. The constant was set on five folded horns. With 0.080, every feature below the limit lies
within 3 % of Tier 2 on all five. A Tier 2 result shows the real limit. With one, the band starts at the first
peak or dip where Tier 1 is more than 2 % off Tier 2. The limits of the outside radiation stay,
since the outside is modelled the same way in both tiers. The User Guide, section 11.2, lists the band's labels.

### 6.2 Speed

- Tier 1 measures each line once and keeps the result in the project. Later runs reuse it.
- The air is built once per run and shared by every measurement.
- Mirror-image lines share one measurement.
- Lines of a 2.5D extrusion are measured on the 2D section.
- Tier 1's measurements run in parallel processes, as many as the cores and the memory allow.
- The window keeps the last built models. Switching between Tier 1 and Tier 2 needs no new build.
- The Tier 2 window meshes each group before the run, each in its own process. The run reads that mesh and does
  not mesh again.
- Tier 2 uses PARDISO when Intel MKL is installed, section 5.2.
- A Tier 2 result is stored with its geometry, range and settings. The same run is not solved again.

## 7. Validation

SolidWaves is checked at three levels.

- **Closed forms.** Ducts, horns, chambers, pistons, end corrections, air masses and the driver equations are tested
  against their textbook solutions.
- **Lumped models.** Lines and horns are described by their area profile, as lumped-model tools such as Hornresp
  take them. Tier 1 runs the same profiles, and the results are compared.
- **Its own Tier 2.** Tier 1 is compared with the FEM on the same geometry. The fold limit of section 6.1 was set
  this way, on a set of folded lines.

Beyond these checks, SolidWaves is compared with measured builds. The reference suite holds 49 designs, 48 of them
with measurements. They cover sealed and vented boxes, bandpasses, transmission lines, tapped horns, front-loaded horns
and compound horns. Each comparison states its tolerance, chosen for the measurement's own uncertainty. The SolidWaves
Reference Suite document shows 15 of them across these types, with their sources and results.

At this release, an impedance peak or dip deviates from the measurement by a median of 3.6 % in Tier 1. In Tier 2
the median is 3.1 %. The median RMS deviation of the SPL shape is 1.7 dB in Tier 1 and 1.8 dB in Tier 2. The tolerances are
mostly 3-5 % for impedance features and 1.5-3 dB for the SPL shape. About 60 % of the compared features fall within
them.

Where the checks agree and a measurement differs, the driver data and the build are the likely cause. A datasheet
often differs from the driver sample by several %. A measured free-air impedance with its fitted coil gives the model
the driver that was built. A cabinet built from a plan can differ from its CAD model. Chapter 8 names what the model
leaves out.

## 8. Current known limitations

SolidWaves 0.1 beta models sealed and vented boxes, bandpasses, transmission lines and horns from their CAD model.
Below the accuracy band, Tier 1 and Tier 2 agree within a few %. Against measured builds, impedance features land
within a few % on average, chapter 7. This chapter lists what the beta does not model yet and where its results are
less certain. Each item says what to watch for and what to do.

### 8.1 The outside air and the cabinet

**The outside is modelled as pistons in both tiers.** Openings and cones radiate as pistons with mirror sources for
floors and walls, section 3.4. The cabinet's diffraction and the baffle step are therefore not in the SPL. The
accuracy band marks the baffle step and the box size, section 6.1. Above them, read the SPL as the response without
the cabinet's shape. A Tier 2 model of the outside air is the main item planned.

**A wide horn mouth.** As a piston, a wide horn mouth reads 1-4 % low in Tier 2 against an FEM that includes the
outside air.

**The cabinet is rigid and sealed.** Panel flex and air leaks are not modelled. Foam or felt linings on the walls are
not modelled either. A lining tool is planned.

### 8.2 Driver data

Most differences from a measured build come from the driver data. A datasheet describes an average driver, and the
sample in a build often differs by several %.

- Impedance peaks read higher than measured on many builds, up to 4 times. Lumped-model tools give the same on the
  same driver data. The wall losses are not the cause.
- The first impedance peak of large horns and tapped horns follows the driver sample, not the datasheet.
- Tapped horns put their impedance minima 4-7 % above the measurement, in both tiers.

To match a build, measure the driver in free air and use Import ZMA... on its library entry. Fit Fs, Qms, Qes only...
fits the suspension to the measured curve. The User Guide, chapter 13, describes both.

A driver imported from a Hornresp record has a plain Le. Its semi-inductance values are not used yet. Fit Le, L2, R2
only... adds L2 and R2 from a measured impedance.

### 8.3 Lines, horns and stuffing

**Tier 1 holds below its accuracy band.** Above the band, run Tier 2 to check. Where a Tier 2 result exists, the band
shows the actual deviation, section 6.1.

- Folded lines read a few % high on their upper resonances in Tier 1 above the fold limit. Tier 2 is closer.
- Side chambers and pockets of a folded line can put Tier 1 2-6 % off Tier 2 well below the geometric limits. The
  band shows it once a Tier 2 result exists.
- A driver face tapped into a line is placed at one point of the line. On tapped horns with a large driver, Tier 2
  places the upper impedance peak up to 4 % below Tier 1. The measurements side with Tier 1.
- On some designs a 1 % change of Tier 1's line mesh moves peak heights by 3-14 %. Peak frequencies move by up to
  0.9 %.
  Treat peak heights in Tier 1 as less certain than peak frequencies.

**Stuffing.** The stuffing model is fitted to measured lines. A single stuffed line can still differ from it by a few
points of its resonance shift. At high packing densities the shift of a line's upper modes is too small. Compare
stuffed designs at the packing density you plan to build.

### 8.4 Tier 2 runs: time and memory

A large design can take minutes to tens of minutes in Tier 2. The Tier 2 window shows the mesh points, the memory and
the time of each FEM group before the run.

- Install Intel MKL. PARDISO solves Tier 2 several times faster than SuperLU.
- A group whose mesh stays above 150,000 mesh points at the coarsest auto size keeps that size. Its memory can then
  refuse the run on a small computer. Close other programs, raise the memory cap or set a larger Mesh size.
- At the auto mesh, port tunings in Tier 2 read up to 0.3 % high. A smaller Mesh size closes the gap.
- A driver modelled as a solid cone gets no finer mesh near it. Its air load can be 1 % off.

### 8.5 Geometry and import

- An assembly whose joints stay open after healing leaks air. Raise the glue width in Healing settings... until no
  joint is shown in red, section 2.5. Gaps above 3 mm are not taken as joints. Close them in CAD.
- Rarely, healing leaves a crack of no width between two panels that touch exactly. The box then leaks through it. A driver faces the Exterior on both sides, or a port end does not close its space. Export the cabinet as one solid from CAD, or heal again with a larger glue width.
- A STEP file with tiny sealed gaps inside the wood can make the wood count as air. The air spaces then show a volume
  far too large. Remove the gaps in CAD.
- Many screw holes in an as-built model can leave a line open to the outside. Close them with healing or with a cap.
- A port whose mouth sits exactly in the baffle plane can leave a thin exit space of its own. End the port a little
  inside the baffle.
- Meshing can fail on a model of several solids whose edges meet. Join them into one solid in CAD.
- Check paths can draw a line with a sharp bend near a mouth where the flow fans out. The drawing is a view only. Tier 1
  measures its own lengths, section 2.3.
- Name SPL files `.frd` and impedance files `.zma` before adding them to a driver. A file of another name is judged
  by its values. An SPL curve that dips below 40 dB can then be read as an impedance.

### 8.6 Run times and the computer

- Tier 1 takes over a minute on large designs with many chambers or braces. Simulation settings > Tier 1 > Braces >
  All ignored gives a quick preview.
- Run time estimates can be off on a computer's first runs. They learn from each run and get closer after a few.
- SolidWaves runs on 64-bit Windows only. The build is not code-signed, so Windows SmartScreen may warn on the first
  start.
- The 3D view needs OpenGL 3.2 or later. Without it, the view uses software rendering and
  turns more slowly.

Report a problem in the Issues of the SolidWaves-Releases repository on GitHub. Attach the project file where you can.
