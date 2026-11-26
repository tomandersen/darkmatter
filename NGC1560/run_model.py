"""Runs the dark mass model (sparc/sparc_dm_bruteCGM.py) on NGC 1560, from MassModels_NGC1560_SigmaGas.mrt and
NGC1560_properties.mrt (both made by make_mrt.py).

The settings are those of the paper's single_gas test in paper.py: the power, core gas and CGM numbers of the current run in
sparc/paper_params.py (and its pareto_front.txt), one core gas density, power fixed, not fitted. NGC 1560 is not in
mond_upsilon.txt, so MOND is shown at the default Upsilon. Output goes to NGC1560/dm_mass_<case>, with _core<density> added
when --core-density is given.

  .venv/bin/python NGC1560/run_model.py                 the cgm case
  .venv/bin/python NGC1560/run_model.py --case no_cgm
  .venv/bin/python NGC1560/run_model.py --case no_cgm --core-density 0    no added gas at all
  .venv/bin/python NGC1560/run_model.py --galaxy NGC1560-2.94 ...          the galaxy at 2.94 Mpc (see make_mrt.py)
  .venv/bin/python NGC1560/run_model.py --galaxy all ...                   every galaxy in the file, in one run
  .venv/bin/python NGC1560/run_model.py --upsilon-disk 0.35 ...            disk M/L at 3.6 um, instead of Lelli's 0.5

The data file's Vdisk is scaled so that the model's Upsilon 0.5 gives Gentile et al.'s M/L_I = 1.43 (see make_mrt.py), so
Upsilon 0.35 is M/L_I = 1.0. MOND uses the same Upsilon. --upsilon-disk adds _ml<Upsilon> to the output folder's name.

For --galaxy other than NGC1560 alone, the names (or "all") are added to the output folder's name. The power is fixed, so
each galaxy's fit is the same whether it runs alone or with the others.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "sparc"))

KINEMATICS_FILE = HERE / "MassModels_NGC1560_SigmaGas.mrt"
PROPERTIES_FILE = HERE / "NGC1560_properties.mrt"
GALAXY = "NGC1560"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=("cgm", "no_cgm"), default="cgm")
    parser.add_argument("--minutes", type=float, help="the model's num_minutes (grid size). Default: the paper's test_num_minutes")
    parser.add_argument("--core-density", type=float, help="core gas central density, per cc. Default: the paper's")
    parser.add_argument("--upsilon-disk", type=float, help="disk mass to light ratio, Vdisk at Upsilon 1 times its sqrt. Default: 0.5")
    parser.add_argument("--galaxy", nargs="+", default=[GALAXY],
                        help=f"galaxies in {KINEMATICS_FILE.name}, e.g. NGC1560-2.94, or all. Default: {GALAXY}")
    args = parser.parse_args()

    os.chdir(REPO)  # the model opens some files relative to the repo root
    from paper_params import PAPER_PARAMS, case_params
    from sparc_data import load_rotation_curves
    from sparc_dm_bruteCGM import run_sparc_dm_brute_cgm

    galaxies = list(load_rotation_curves(None, KINEMATICS_FILE)) if args.galaxy == ["all"] else args.galaxy
    if args.galaxy == [GALAXY]:
        galaxies_suffix = ""
    elif args.galaxy == ["all"]:
        galaxies_suffix = "_all"
    else:
        galaxies_suffix = "_" + "_".join(galaxies)

    params = case_params(args.case)
    if args.core_density is not None:
        params["core_gas_central_density"] = args.core_density
    num_minutes = args.minutes if args.minutes is not None else PAPER_PARAMS["effort"]["test_num_minutes"]
    output_dir = HERE / (f"dm_mass_{args.case}" + ("" if args.core_density is None else f"_core{args.core_density:g}")
                         + galaxies_suffix + ("" if args.upsilon_disk is None else f"_ml{args.upsilon_disk:g}"))
    print(f"Run {PAPER_PARAMS['run_tag']}, {', '.join(galaxies)}, case {args.case}: power {PAPER_PARAMS['power_w']} W, {params}, "
          f"upsilon_disk {args.upsilon_disk or 0.5}, num_minutes {num_minutes}")

    err_per_point, power, unobserved_gas_fraction = run_sparc_dm_brute_cgm(
        add_core_gas_central_density=params["core_gas_central_density"],
        add_core_gas_beta=params["core_gas_beta"],
        r_core_factor_gas=PAPER_PARAMS["r_core_factor_gas"],
        add_real_cgm_central_density=params["cgm_central_density"],
        r_core_factor_cgm=params["r_core_factor_cgm"],
        cgm_beta=params["cgm_beta"],
        dm_cutoff_density=PAPER_PARAMS["dm_cutoff_density"],
        power_override=PAPER_PARAMS["power_w"],
        num_minutes=num_minutes,
        output_graphs=True,
        output_dir_override=str(output_dir),
        only_galaxies=galaxies,
        kinematics_file=KINEMATICS_FILE,
        properties_file=PROPERTIES_FILE,
        upsilon_disk=args.upsilon_disk,
    )
    print(f"\nDone. Err per point {err_per_point:.4f}, power {power} W, unobserved gas fraction {unobserved_gas_fraction:.3f}")
    print(f"Output in {output_dir}")


if __name__ == "__main__":
    main()
