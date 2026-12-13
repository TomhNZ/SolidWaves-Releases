# Changelog

## 0.1 beta, December 2026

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
