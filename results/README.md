# Results tables

The numbers behind the paper, from the run `2026_12_08-production`. The plots for all 175 galaxies are at
https://tomandersen.github.io/darkmatter/

| File | Contents |
|---|---|
| `halo_masses.csv` | Gas, dark matter and total masses for each galaxy, in the Add gas fit run. `n0_core` is the fitted core gas density |
| `halo_masses_notes.txt` | Units and column notes for `halo_masses.csv` |
| `fit_quality.csv` | Number of points and total chi2 for each galaxy in each run, for this model and MOND |
| `accel_points_*.txt` | Predicted and observed acceleration at all 3391 SPARC data points, one file per run |
| `mond_upsilon.txt` | The MOND mass to light factor fitted for each galaxy |
| `run_parameters.json` | Settings used for the runs |

The runs are named in the paper as: `core_file_cgm` Add gas fit, `single_gas_cgm` Add gas, `no_gas` No added gas, `Newton` Newton.

These are copies of the `data` folder that `website/build_site.py` writes. After a new run, build the site and copy them again.
