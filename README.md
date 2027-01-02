# A Universal Density Law for the Bosma Effect

Code and results for the paper *A Universal Density Law for the Bosma Effect: Dark Matter from Baryon Number Density in 175 SPARC Galaxies* ([PDF](paper/darkmass.pdf)).

The model predicts the density of dark matter at any point from the local number density of ordinary matter particles, *n*:

$$\rho_{\rm dm} = k\,\frac{m_e \alpha^2}{a_B}\,n^{2/3}$$

Here *m<sub>e</sub>* is the electron mass, *α* the fine structure constant, *a<sub>B</sub>* the Bohr radius, and *k* a dimensionless constant near one that is the same for every galaxy. It is an empirical law: the paper leaves its physical meaning open and tests it on the rotation curves of all 175 galaxies in the [SPARC](https://astroweb.case.edu/SPARC/) database. The fits are comparable in quality to MOND with about the same number of free parameters, and a standard circumgalactic gas profile gives each galaxy a dark matter halo.

**Plots for every galaxy and every run: https://tomandersen.github.io/darkmatter/**

## How it works

**3D model and accelerations.** Each galaxy is a cylindrical grid of cells in radius, height and angle, reaching 1.1 times the last observed radius: about 3.6 million cells in the final runs and 300,000 in the fits. Each cell holds a gas particle density. The observed gas is a disk with an exponential vertical profile, and the optional core gas and circumgalactic gas (CGM) are spherical. All the gas in a cell is added up first, and only then is the formula applied, because it is not linear in density. That gives each cell a gas mass and a dark matter mass. The acceleration at a radius in the disk plane is the direct sum of the Newtonian pull of every cell, including those further out, with no thin disk or spherical shell approximation. The sums become velocities through *V*² = *aR*, are interpolated to the observed radii, and are added in quadrature to the SPARC velocities for the stellar disk and bulge, with mass to light ratios fixed at 0.5 and 0.7. In the runs with no added gas, the SPARC gas velocity is used directly for the gas's own pull, and the grid only supplies the dark matter. The stars are not put on the grid and make no dark matter. The code is in [sparc_dm_bruteCGM.py](sparc/sparc_dm_bruteCGM.py).

**Gas densities from the SPARC gas velocities.** The model needs gas densities, but the SPARC mass models only list the velocity due to the gas, *V*<sub>gas</sub>, so [calc_gas_checkit.py](sparc/calc_gas_checkit.py) works backwards from it. Each galaxy's gas is split into thin, flat rings, one per observed radius. The gravity of a ring at any radius is an integral over elliptic integrals, which gives a matrix from ring surface densities to *V*<sub>gas</sub>². A least squares fit then finds the surface densities that reproduce *V*<sub>gas</sub>. They can't be negative, and a penalty on curvature keeps the profile smooth, since many jagged profiles would fit almost as well. Where SPARC has a negative *V*<sub>gas</sub> (a net outward pull), the sign is kept. The result is divided by 1.33 to remove helium and stored as hydrogen atoms per cm² in an extra `Sigma_gas` column, in [MassModels_Lelli2016_SigmaGas.mrt](sparc/MassModels_Lelli2016_SigmaGas.mrt). The model spreads this over the disk thickness to get a 3D density. The smoothing means the match to *V*<sub>gas</sub> is not exact: it is usually within a few km/s, but is worse for some galaxies, with NGC 5005 the worst. Each galaxy's plot shows the original and rebuilt gas curves together.

## Replicating the paper

Everything runs from the root of the repository. The SPARC tables are included, so there is nothing else to download.

### 1. Install

Python 3.12 or later is needed.

```bash
git clone https://github.com/tomandersen/darkmatter.git
cd darkmatter
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Check that it runs

This puts 5 galaxies through every step at low resolution, in a minute or two. The numbers mean nothing; it only shows that the code works. Output goes to `sparc/results/quick`, which is emptied each time.

```bash
.venv/bin/python sparc/paper.py --quick --power 16.54 --beta 2.8392 --density 0.75406
```

### 3. Full run

```bash
.venv/bin/python sparc/paper.py --power 16.54 --beta 2.8392 --density 0.75406
```

Allow 12 hours or more. You can stop it at any time, and the same command carries on from where it stopped. It does these steps:

| Step | What it does |
|---|---|
| 1 | Fits all galaxies together with *k* free, and lists the best trade-offs between fit quality and *k* |
| 1b | Fits the core gas at the chosen *k* |
| 2 | Tests how much the CGM affects the fits |
| 3 | Fits the core gas density of each galaxy, with and without CGM |
| 4 | Makes the final high resolution runs, with their plots |
| 5 | Makes the added gas and halo mass tables |
| 6 | Draws the four-panel acceleration figure |

Three numbers are chosen by hand from the results of steps 1 and 1b. The options above give the paper's choices; without them, `paper.py` stops and asks for each one.

| Option | Paper's value | Meaning |
|---|---|---|
| `--power` | 16.54 | *k* as a power in watts: *k* = power / 24.70, so *k* = 0.67 |
| `--beta` | 2.8392 | Core gas exponent, which is 3/2 times the paper's β<sub>core</sub> = 1.8928 |
| `--density` | 0.75406 | Core gas central density in particles per cm³, for the "Add gas" run |

**To skip steps 1 and 1b**, put the three numbers in the run's `pareto_front.txt` first, then run `paper.py` with no options:

```bash
mkdir -p sparc/results/2026_12_08-production
```

```bash
printf 'power_w = 16.54\ncore_gas_beta = 2.8392\ncore_gas_central_density = 0.75406\n' > sparc/results/2026_12_08-production/pareto_front.txt
```

```bash
.venv/bin/python sparc/paper.py
```

All other settings are in [paper_params.py](sparc/paper_params.py). To change them, also change `run_tag` there, which starts a new results folder.

### 4. Compare with the paper

Results are in `sparc/results/2026_12_08-production`. The fits in `test_results.json` should be close to these. The searches are random, so the "Add gas fit" can differ slightly.

| Run in the paper | Name in `test_results.json` | Fitted parameters | *k* | χ² per point | MOND χ² per point |
|---|---|---|---|---|---|
| Newton | `newton` | 0 | - | 22.2 | - |
| No added gas | `no_gas` | 1 | 1.44 | 3.21 | 1.23 |
| Add gas | `single_gas_cgm` | 2 | 0.67 | 1.43 | 1.23 |
| Add gas fit | `core_file_cgm` | 177 | 0.67 | 0.59 | 0.65 |

The halo masses are in the `added_gas_cgm` folder. The published tables are in [results](results/README.md).

### 5. Figures

This draws the paper's figures from the finished run in seconds. Leave out `--out` to replace the ones in `paper/images`.

```bash
.venv/bin/python sparc/paper_figures.py --out my_figures
```

## Scripts and their options

Run each one as `.venv/bin/python <script> <options>`. All options are optional unless noted.

| Script | Options |
|---|---|
| `sparc/paper.py`<br>The whole pipeline | `--quick` 5 galaxies at low resolution<br>`--fast` all galaxies with less effort, to try out settings. Use a new `run_tag`<br>`--power W`, `--beta B`, `--density N` see above<br>`--plot-data [TEST ...]` only fills in missing plot data for a finished run |
| `sparc/paper_figures.py`<br>The paper's figures, as PDFs | `NAME ...` only figures with one of these in their name, e.g. `NGC5985 halo`<br>`--run RUN_TAG` draw from another run, needs `--out`<br>`--out FOLDER` default `paper/images` |
| `sparc/redraw.py`<br>Redraws a run's plots without running the model | `RUN` (required) a run tag or a folder<br>`--test FOLDER` only this part of the run, e.g. `core_file_cgm`<br>`--galaxies NAME ...` only these galaxies<br>`--pdf` PDFs in the paper's style instead of PNGs |
| `sparc/single/single.py`<br>One galaxy, with your own numbers. Asks for any you leave out | `--galaxy NAME`<br>`--disk X`, `--bulge X` mass to light ratios<br>`--power W` 0 fits it<br>`--core-gas N` central density per cm³ |
| `sparc/calc_gas_checkit.py`<br>Rebuilds the gas densities. Overwrites the included table | none |
| `sparc/mond_upsilon_fit.py`<br>The MOND comparison fit. Overwrites `sparc/mond_upsilon.txt` | `PRIOR_DEX [F_MIN F_MAX]` width of the prior on the mass to light factor, default 0.1, 0 for no prior, and the range to search |
| `sparc/optimize_individual_galaxies.py`<br>Step 3 on its own | `cgm` (default) or `no_cgm` |
| `sparc/added_gas_table.py`<br>Step 5 on its own | `cgm` (default) or `no_cgm` |
| `sparc/accel_panels.py`<br>Step 6 on its own | none |
| `sparc/renzo.py`<br>Do bumps in the model line up with bumps in the data? | `--min-points N` only galaxies with at least this many points<br>`--minutes M` model resolution |
| `sparc/halo_shape.py`<br>How far from spherical a galaxy's gravity is, compared with NFW halos | `GALAXY ...` default `NGC5907` |
| `sparc/compare_runs.py`<br>Compares two finished runs | `RUN_TAG_A RUN_TAG_B` (required) |

`single.py`, `renzo.py`, `halo_shape.py` and the scripts for single steps use the numbers in `pareto_front.txt`, so do the full run first, or for `single.py` just create that file as above. For example:

```bash
.venv/bin/python sparc/single/single.py --galaxy NGC2403 --disk 0.5 --bulge 0.7 --power 16.54 --core-gas 0.75
```

## Other folders

| Folder | Contents |
|---|---|
| [paper](paper) | LaTeX source and PDF. The main bibliography file is not included, so the PDF can't be fully rebuilt from here |
| [results](results) | The published result tables |
| [website](website) | Source of the website |
| [sparc/gas3d](sparc/gas3d) | A test using measured HI and CO maps |
| [NGC1560](NGC1560), [elliptical](elliptical), [cloud9](cloud9) | The model on objects outside SPARC |
| [fire2](fire2) | Early work on FIRE-2 simulated galaxies |

## Data and license

The rotation curve data are from SPARC: Lelli, McGaugh & Schombert (2016). The code is under the [MIT license](LICENSE).
