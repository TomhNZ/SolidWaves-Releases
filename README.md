# SolidWaves

![SolidWaves with a folded nine-driver cabinet: the Tier 2 pressure field on a section through the air inside](images/solidwaves_6x6.5_fem.png)

SolidWaves simulates a loudspeaker enclosure from its CAD model. You import a STEP file of the cabinet and click the
drivers, ports and openings on the real geometry. SolidWaves finds the air spaces, measures the paths through folded
lines and horns, and computes impedance, SPL, cone excursion and air velocity. Tier 1 models the air as a network of
chambers and lines and runs in seconds. Tier 2 solves the air inside in 3D with FEM, for the frequencies where the
cabinet's size and folds matter.

Tier 2 solves several times faster with Intel's PARDISO solver, which SolidWaves uses when Intel oneMKL is installed.

This is the first public release, **SolidWaves 0.1 beta**, for 64-bit Windows. It is free software under the GNU GPL,
version 3 or later.

## Download

**[SolidWaves-portable-windows.zip](https://github.com/TomhNZ/SolidWaves-Releases/releases/latest/download/SolidWaves-portable-windows.zip)**,
the newest build. Each release also carries the complete source of that build.

## Documentation

| Document | What it covers |
|---|---|
| [SolidWaves User Guide](https://github.com/TomhNZ/SolidWaves-Releases/releases/latest/download/SolidWaves_User_Guide.pdf) | How to use the software: Install, first projects and more complex designs |
| [About SolidWaves](https://github.com/TomhNZ/SolidWaves-Releases/releases/latest/download/About_SolidWaves.pdf) | How the engine works, its accuracy and its current known limitations |
| [SolidWaves Reference Suite](https://github.com/TomhNZ/SolidWaves-Releases/releases/latest/download/SolidWaves_Reference_Suite.pdf) | 15 measured designs: their impedance and SPL compared with SolidWaves simulations. |

The zip holds the same three documents in its folder `guides`, and seven example designs with starter projects in its
folder `examples`.

## Security
SolidWaves is built without the ability to connect to the internet. The download zip is also checked by VirusTotal. The report for the current zip can be seen here:
https://www.virustotal.com/gui/file/5792f5f73437581a5c74ca443222e634df6f2ba6ac4b35c85273734899a35a5d/detection

## Install

1. Unzip the download anywhere. No installer and no admin rights are needed.
2. Run `SolidWaves.exe`. The build is not code-signed, so Windows SmartScreen may warn about an unknown app on the first
   start. Click More info, then Run anyway.
3. Optional: install Intel oneMKL 2026 for PARDISO. MKL is free, but its licence does not let SolidWaves ship it.
   Without it, Tier 2 uses SuperLU, with the same results and a longer run. User Guide, section 1.5, gives the steps.

The 3D view needs OpenGL 3.2 or later. Without it, SolidWaves uses software rendering and the view turns more slowly.

## Report a bug

Open an [issue](https://github.com/TomhNZ/SolidWaves-Releases/issues/new/choose) and choose **Bug report**. The form asks
for:
- the build, from ? > About SolidWaves
- what you did, what you expected and what happened
- the text of the Log tab, and screenshots where they help
- the project file, `.sbox`, where you can share the design

Suggestions and questions are welcome as issues too.

## Beta status

The engine is checked against textbook solutions, lumped-model tools and its own Tier 2 FEM. The Reference Suite
compares it with measured builds. About SolidWaves states the accuracy and the known limitations. Results can still be
wrong for designs unlike those tested, so check a new design against a measurement before you build it.

See [CHANGELOG.md](CHANGELOG.md) for what each release changed. Third-party components and their licences:
`THIRD-PARTY.txt` in the zip.

## Credits

SolidWaves is developed with help from Claude
