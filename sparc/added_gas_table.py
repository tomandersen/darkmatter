"""Added gas budget per galaxy: integrate the core gas and CGM density profiles.

Reads core_densities.txt and the two Lelli 2016 files, writes a table and graphs to OUTPUT_DIR.
Masses in the table are in 10^9 solar masses, the units of the Lelli table.

Runs for one case of paper_params.py (cgm or no_cgm, on the command line), after that case's fits are done.
Column 3 of the core densities file (upsilon factor) is ignored. The densities are fitted with Upsilon 0.5 / 0.7.

Dark mass inside R_200 has two parts:
  - the analytic integral over the added gas, with the dark mass cutoff
  - disk dark mass = grid dark mass inside R_max - analytic dark mass inside R_max, all treated as enclosed
The grid values need a model run of a few minutes, so they are cached in OUTPUT_DIR. The cache is
rebuilt when the core densities or the parameters change.

The graphs are drawn from the table alone, so redraw.py and paper_figures.py can draw them for any run, whatever paper_params.py says.
"""
import contextlib
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import LogLocator
from scipy.optimize import brentq

from cgm_integral import ADDED_GAS_MASS_PER_PARTICLE, evaluate_dm_mass_integral
from mond_upsilon_fit import OUTPUT_FILE as MOND_UPSILON_FILE
from paper_params import PAPER_PARAMS, core_densities_file, model_args, output_dir, working_dir
from plots import SCREEN_STYLE, label_exponents, plt, save_figure
from sparc_data import lelli_baryonic_mass, load_properties, load_rotation_curves

SPARC_DIR = Path(__file__).resolve().parent
TABLE_FILE = "added_gas_table.txt"

HE_FACTOR = 1.33
HUBBLE = 71.0                   # km/s/Mpc
COSMIC_BARYON_FRACTION = 0.157  # Omega_b / Omega_m, Planck 2018

G_SI = 6.67430e-11
C_SI = 2.9979e8
M_P = 1.67262e-27
KPC_TO_M = 3.086e19
M_SUN = 1.98847e30
MPC_TO_M = KPC_TO_M * 1000.0

RHO_CRIT = 3.0 * (HUBBLE * 1000.0 / MPC_TO_M) ** 2 / (8.0 * np.pi * G_SI)  # kg/m^3
TO_1E9_MSUN = 1.0 / (M_SUN * 1e9)
PER_CC_TO_M3 = 100.0 ** 3


def use_case(case):
    """Sets the parameters and paths below from paper_params.py for one case."""
    global CORE_DENSITIES_FILE, OUTPUT_DIR, GRID_RUN_DIR, GRID_CACHE_FILE, POWER_W, DM_CUTOFF_DENSITY, CORE_GAS_BETA, CORE_GAS_EXPONENT
    global R_CORE_FACTOR_GAS, CGM_CENTRAL_DENSITY, CGM_BETA, CGM_EXPONENT, R_CORE_FACTOR_CGM, GRID_NUM_MINUTES
    args = model_args(case)
    CORE_DENSITIES_FILE = core_densities_file(case)
    OUTPUT_DIR = Path(output_dir(f"added_gas_{case}"))
    GRID_RUN_DIR = working_dir(f"added_gas_grid_{case}")
    GRID_CACHE_FILE = OUTPUT_DIR / "grid_dm_r_max.txt"
    POWER_W = PAPER_PARAMS["power_w"]
    DM_CUTOFF_DENSITY = args["dm_cutoff_density"]
    CORE_GAS_BETA = args["add_core_gas_beta"]
    CORE_GAS_EXPONENT = -CORE_GAS_BETA  # add_core_gas_beta is used directly as the exponent
    R_CORE_FACTOR_GAS = args["r_core_factor_gas"]
    CGM_CENTRAL_DENSITY = args["add_real_cgm_central_density"]  # particles per cc
    CGM_BETA = args["cgm_beta"]
    CGM_EXPONENT = -3.0 * CGM_BETA / 2.0
    R_CORE_FACTOR_CGM = args["r_core_factor_cgm"]
    GRID_NUM_MINUTES = PAPER_PARAMS["effort"]["table_num_minutes"]  # grid resolution of the model run


def load_core_densities(path):
    densities = {}
    for line in open(path):
        parts = line.split()
        if len(parts) >= 2:
            densities[parts[0]] = float(parts[1])
    return densities


def load_mond_upsilon(path=MOND_UPSILON_FILE):
    """Returns {galaxy: f} from mond_upsilon_fit.py, where MOND uses Upsilon_disk = 0.5 f and Upsilon_bulge = 0.7 f."""
    factors = {}
    for line in open(path):
        parts = line.split()
        if parts and not parts[0].startswith("#"):
            factors[parts[0]] = float(parts[1])
    return factors


def load_grid_dark_mass(galaxy_names):
    """Returns {galaxy: model grid dark mass inside R_max in 10^9 Msun}, disk gas included. Runs the model if not cached."""
    params = (POWER_W, CORE_GAS_BETA, R_CORE_FACTOR_GAS, CGM_CENTRAL_DENSITY, CGM_BETA, R_CORE_FACTOR_CGM, DM_CUTOFF_DENSITY, GRID_NUM_MINUTES)
    cache_key = f"{params} {hashlib.sha256(CORE_DENSITIES_FILE.read_bytes()).hexdigest()}"

    if GRID_CACHE_FILE.exists():
        lines = GRID_CACHE_FILE.read_text().splitlines()
        if lines and lines[0] == f"# {cache_key}":
            print(f"Using cached grid dark mass from {GRID_CACHE_FILE}")
            return {line.split()[0]: float(line.split()[1]) for line in lines[1:]}

    print("Running the model for the grid dark mass, this takes a few minutes...")
    os.chdir(SPARC_DIR.parent)  # the model opens its data files relative to the repo root
    from sparc_dm_bruteCGM import run_sparc_dm_brute_cgm
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        _, _, _, galaxies = run_sparc_dm_brute_cgm(
            add_core_gas_central_density=0.0,  # ignored, the densities come from the core densities file
            add_core_gas_beta=CORE_GAS_BETA,
            r_core_factor_gas=R_CORE_FACTOR_GAS,
            add_real_cgm_central_density=CGM_CENTRAL_DENSITY,
            r_core_factor_cgm=R_CORE_FACTOR_CGM,
            cgm_beta=CGM_BETA,
            num_minutes=GRID_NUM_MINUTES,
            output_graphs=False,
            power_override=POWER_W,
            output_dir_override=GRID_RUN_DIR,
            use_core_gas_file=True,
            core_file=CORE_DENSITIES_FILE,
            only_galaxies=galaxy_names,
            dm_cutoff_density=DM_CUTOFF_DENSITY,
            return_galaxies=True,
        )
    grid_dark_mass = {name: POWER_W / C_SI ** 3 * g["sum_dm_mass_integral"] * TO_1E9_MSUN for name, g in galaxies.items()}

    with open(GRID_CACHE_FILE, "w") as f:
        f.write(f"# {cache_key}\n")
        for name, value in grid_dark_mass.items():
            f.write(f"{name} {value:.6e}\n")
    return grid_dark_mass


def integrate(r_kpc, gas_only, n0_core, rc_core_kpc, n0_cgm, rc_cgm_kpc):
    """Particles (gas_only) or dark mass in particle units, inside r_kpc. Densities in particles per cc."""
    value, _ = evaluate_dm_mass_integral(
        0, r_kpc * KPC_TO_M, gas_only, POWER_W, C_SI,
        rc_core_kpc * KPC_TO_M, n0_core * PER_CC_TO_M3, CORE_GAS_EXPONENT,
        rc_cgm_kpc * KPC_TO_M, n0_cgm * PER_CC_TO_M3, CGM_EXPONENT, DM_CUTOFF_DENSITY * PER_CC_TO_M3)
    return value


def gas_mass(r_kpc, n0, rc_kpc, exponent_is_core):
    """Added gas mass inside r_kpc in 10^9 Msun, ionized, for one profile on its own."""
    if exponent_is_core:
        particles = integrate(r_kpc, True, n0, rc_kpc, 0.0, 1.0)
    else:
        particles = integrate(r_kpc, True, 0.0, 1.0, n0, rc_kpc)
    return particles * M_P * ADDED_GAS_MASS_PER_PARTICLE * TO_1E9_MSUN


def dark_mass(r_kpc, n0_core, rc_core_kpc, n0_cgm, rc_cgm_kpc):
    """Dark mass inside r_kpc in 10^9 Msun. The two profiles combine before the 2/3 power, so they can't be split."""
    return integrate(r_kpc, False, n0_core, rc_core_kpc, n0_cgm, rc_cgm_kpc) * M_P * TO_1E9_MSUN


def solve_r200(lelli_mass, disk_dark_mass, n0_core, rc_core_kpc, n0_cgm, rc_cgm_kpc):
    """Radius where the mean enclosed density is 200 rho_crit. Lelli mass and disk dark mass are treated as enclosed."""
    def excess(r_kpc):
        enclosed = (lelli_mass + disk_dark_mass
                    + gas_mass(r_kpc, n0_core, rc_core_kpc, True)
                    + gas_mass(r_kpc, n0_cgm, rc_cgm_kpc, False)
                    + dark_mass(r_kpc, n0_core, rc_core_kpc, n0_cgm, rc_cgm_kpc))
        return enclosed - (4.0 / 3.0) * np.pi * (r_kpc * KPC_TO_M) ** 3 * 200.0 * RHO_CRIT * TO_1E9_MSUN
    return brentq(excess, 0.01, 1e4, xtol=1e-3)


def build_row(name, n0_core, properties, curves, grid_dark_mass, mond_f):
    luminosity, hi, v_flat = (properties[name][key] for key in ("L36", "MHI", "Vflat"))
    r_max = float(curves[name]["R"][-1])  # the last observed radius

    lelli_gas = HE_FACTOR * hi
    lelli_mass = lelli_baryonic_mass(properties[name], curves[name])

    # Same core radius as sparc_dm_bruteCGM.py, which uses L + HI rather than the Upsilon weighted mass
    r_core_kpc = 2.0 * ((luminosity + hi) * 1e9 / 1e11) ** (1.0 / 3.0)
    rc_core = r_core_kpc * R_CORE_FACTOR_GAS
    rc_cgm = r_core_kpc * R_CORE_FACTOR_CGM
    profiles = (n0_core, rc_core, CGM_CENTRAL_DENSITY, rc_cgm)

    # The grid can land slightly under the analytic value where the disk adds little, so floor at zero
    disk_dark_mass = max(grid_dark_mass[name] - dark_mass(r_max, *profiles), 0.0)

    r_200 = solve_r200(lelli_mass, disk_dark_mass, *profiles)
    core_r_max = gas_mass(r_max, n0_core, rc_core, True)
    core_r_200 = gas_mass(r_200, n0_core, rc_core, True)
    cgm_r_max = gas_mass(r_max, CGM_CENTRAL_DENSITY, rc_cgm, False)
    cgm_r_200 = gas_mass(r_200, CGM_CENTRAL_DENSITY, rc_cgm, False)
    added_r_max = core_r_max + cgm_r_max
    added_r_200 = core_r_200 + cgm_r_200
    dm_r_200 = dark_mass(r_200, *profiles) + disk_dark_mass

    return {
        "Galaxy": name,
        "n0_core": n0_core,
        "L36": luminosity,
        "HI": hi,
        "Gas": lelli_gas,
        "Mass": lelli_mass,
        "R_max": r_max,
        "R200": r_200,
        "Core_Rmax": core_r_max,
        "Core_R200": core_r_200,
        "CGM_Rmax": cgm_r_max,
        "CGM_R200": cgm_r_200,
        "Add_Rmax": added_r_max,
        "Add_R200": added_r_200,
        "Add/Gas": added_r_max / lelli_gas if lelli_gas > 0 else np.nan,
        "Add/Mass": added_r_max / lelli_mass,
        "DM_Rmax": grid_dark_mass[name],
        "DM_Disk": disk_dark_mass,
        "DM_R200": dm_r_200,
        "Tot_R200": lelli_mass + added_r_200 + dm_r_200,
        "Vflat": v_flat,
        "MOND_f": mond_f.get(name, np.nan),
    }


def write_table(rows, path):
    columns = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(f"# Masses in 10^9 Msun, radii in kpc, n0_core in particles/cc. P = {POWER_W} W, H0 = {HUBBLE}, dark mass cutoff n_c = {DM_CUTOFF_DENSITY}/cc.\n")
        f.write("# Gas = 1.33 HI. Mass = 0.5 L_disk + 0.7 L_bulge + Gas.\n")
        f.write(f"# Added gas: ADDED_GAS_MASS_PER_PARTICLE = {ADDED_GAS_MASS_PER_PARTICLE} m_p. Taken as fully ionized, with electrons counted as particles: (m_e + m_p)/2 is about 0.5 m_p for hydrogen alone, and helium and metals raise the average to about 0.6 m_p.\n")
        f.write("# R200: mean enclosed density of Tot_R200 = 200 rho_crit.\n")
        f.write("# Add/Gas and Add/Mass use Add_Rmax. Vflat 0 = not measured.\n")
        f.write("# DM_Rmax: model grid dark mass inside R_max. DM_Disk: DM_Rmax minus the analytic added gas part.\n")
        f.write("# DM_R200: analytic added gas dark mass inside R200 + DM_Disk.\n")
        f.write(f"# MOND_f: MOND's Upsilon factor for the galaxy, from {MOND_UPSILON_FILE.name}. nan = not fitted.\n")
        f.write(f"{columns[0]:<12}" + "".join(f"{c:>11}" for c in columns[1:]) + "\n")
        for row in rows:
            f.write(f"{row['Galaxy']:<12}" + "".join(f"{row[c]:>11.4g}" for c in columns[1:]) + "\n")


def read_table(path):
    """The table as {column: array}, as written by write_table. Galaxy is an array of names, the rest are numbers."""
    lines = [line.split() for line in Path(path).read_text().splitlines() if not line.startswith("#")]
    columns = dict(zip(lines[0], zip(*lines[1:])))
    if "MOND_f" not in columns:
        raise SystemExit(f"{path} was written before it had the MOND_f column. Run added_gas_table.py again for that run")
    return {name: np.array(values) if name == "Galaxy" else np.array(values, dtype=float) for name, values in columns.items()}


BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "black"
GRID = "#e4e3df"
BACKGROUND = "white"
LOG_MASS = r"$\log(M)$ [$M_\odot$]"  # the graphs are in solar masses, labelled with the exponent


def new_axes(xlabel, ylabel, title, style):
    fig, ax = plt.subplots(figsize=style["halo_size"], facecolor=BACKGROUND, layout=style["layout"])
    ax.set_facecolor(BACKGROUND)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=INK, fontsize=style["halo_label"])
    ax.set_ylabel(ylabel, color=INK, fontsize=style["halo_label"])
    ax.set_title(title, loc="left", fontsize=style["halo_title"])
    ax.grid(True, color=GRID, linewidth=style["halo_grid_line"])
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, which="both", length=3, labelsize=style["halo_tick"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    return fig, ax


def points(ax, x, y, style, color=BLUE, label=None):
    ax.scatter(x, y, s=style["halo_marker"], color=color, alpha=0.75, edgecolors=BACKGROUND, linewidths=style["halo_marker_edge"], label=label, zorder=3)


def ratio_lines(ax, x, y, ratios, style):
    """Dashed y = ratio * x reference lines across the data range, labelled at the right end."""
    x_max = np.nanmax(x)
    lo = np.nanmin(x)
    y_max = np.nanmax(y)
    for ratio in ratios:
        end = min(x_max, y_max / ratio)
        xs = np.array([lo, end])
        ax.plot(xs, ratio * xs, color=INK, linewidth=style["halo_line"], linestyle="--", zorder=2)
        ax.annotate(f"{ratio:g}:1", (end, ratio * end), xytext=(4, 0), textcoords="offset points", color=INK, fontsize=style["halo_note"])


def added_gas_vs_lelli_gas(table, style=SCREEN_STYLE):
    has_gas = table["Gas"] > 0
    gas, added = table["Gas"][has_gas] * 1e9, table["Add_Rmax"][has_gas] * 1e9
    fig, ax = new_axes(f"Lelli gas mass (1.33 HI), {LOG_MASS}", f"Added gas inside $R_{{max}}$, {LOG_MASS}", "Added gas vs observed gas", style)
    label_exponents(ax.xaxis, ax.yaxis)
    points(ax, gas, added, style)
    ratio_lines(ax, gas, added, [1, 0.1], style)
    return fig


def added_gas_vs_lelli_mass(table, style=SCREEN_STYLE):
    mass, added = table["Mass"] * 1e9, table["Add_Rmax"] * 1e9
    fig, ax = new_axes(f"Lelli total mass, {LOG_MASS}", f"Added gas inside $R_{{max}}$, {LOG_MASS}", "Added gas vs observed baryons", style)
    label_exponents(ax.xaxis, ax.yaxis)
    points(ax, mass, added, style)
    ratio_lines(ax, mass, added, [1, 0.1], style)
    return fig


def total_r200_vs_lelli_mass(table, style=SCREEN_STYLE):
    mass, total = table["Mass"] * 1e9, table["Tot_R200"] * 1e9
    fig, ax = new_axes(f"Lelli total mass, {LOG_MASS}", f"Total mass inside $R_{{200}}$, {LOG_MASS}", "Halo mass vs observed baryons", style)
    label_exponents(ax.xaxis, ax.yaxis)
    ax.yaxis.set_minor_locator(LogLocator(subs=[2.5, 5, 7.5]))  # the decades are too short for all the ticks
    points(ax, mass, total, style)
    ratio_lines(ax, mass, total, [100, 10, 1], style)
    return fig


def baryon_fraction_vs_lelli_mass(table, style=SCREEN_STYLE):
    fig, ax = new_axes(f"Lelli total mass, {LOG_MASS}", r"Baryon fraction inside $R_{200}$", "Baryon fraction vs observed baryons", style)
    label_exponents(ax.xaxis)
    ax.set_yscale("linear")
    ax.set_ylim(0, 0.3)
    points(ax, table["Mass"] * 1e9, (table["Mass"] + table["Add_R200"]) / table["Tot_R200"], style)
    ax.axhline(COSMIC_BARYON_FRACTION, color=INK, linewidth=style["halo_line"], linestyle="--", zorder=2)
    ax.annotate(f"cosmic mean {COSMIC_BARYON_FRACTION}", (ax.get_xlim()[0], COSMIC_BARYON_FRACTION),
                xytext=(6, 4), textcoords="offset points", color=INK, fontsize=style["halo_note"])
    return fig


def baryonic_tully_fisher(table, style=SCREEN_STYLE):
    """Is the relation still tight once the added gas is counted?"""
    has_v_flat = table["Vflat"] > 0
    v_flat, mass, added = table["Vflat"][has_v_flat], table["Mass"][has_v_flat] * 1e9, table["Add_Rmax"][has_v_flat] * 1e9
    fig, ax = new_axes(r"$V_{flat}$ (km/s)", f"Baryonic mass, {LOG_MASS}", "Baryonic Tully-Fisher, with and without added gas", style)
    label_exponents(ax.yaxis)
    for y, color, name in ((mass, BLUE, "Lelli mass"), (mass + added, ORANGE, r"Lelli + added gas inside $R_{max}$")):
        log_v, log_m = np.log10(v_flat), np.log10(y)
        slope, intercept = np.polyfit(log_v, log_m, 1)
        scatter = np.std(log_m - (slope * log_v + intercept))
        print(f"BTFR {name}: slope {slope:.2f}, rms scatter {scatter:.3f} dex, {has_v_flat.sum()} galaxies")
        points(ax, v_flat, y, style, color=color, label=f"{name}: slope {slope:.2f}, scatter {scatter:.2f} dex")
    ax.legend(frameon=False, labelcolor=INK, fontsize=style["halo_note"])
    return fig


def added_fraction_vs_mond(table, style=SCREEN_STYLE):
    """MOND's one parameter per galaxy scales the stellar mass, Upsilon = (0.5, 0.7) f, which adds (f - 1) M_star of mass,
    positive or negative. Shown beside the added gas inside R_max (positive by design), both as a fraction of the Lelli mass. Only the
    spread is meant to compare: the two are not strictly the same quantity, so no statistics on the points."""
    mass, f = table["Mass"], table["MOND_f"]
    has_f = np.isfinite(f)
    stellar = mass - table["Gas"]  # 0.5 L_disk + 0.7 L_bulge
    mond_fraction = (f - 1.0) * stellar / mass
    added_fraction = table["Add_Rmax"] / mass
    fig, ax = new_axes(f"Lelli total mass, {LOG_MASS}", "Added mass / Lelli total mass",
                       "Added mass fraction: added gas vs MOND Upsilon fit", style)
    label_exponents(ax.xaxis)
    ax.set_yscale("linear")
    ax.axhline(0.0, color=INK, linewidth=style["halo_line"], zorder=2)
    ax.scatter(mass[has_f] * 1e9, mond_fraction[has_f], s=style["halo_cross"], marker="+", color=ORANGE, linewidths=style["halo_cross_line"],
               label=r"MOND, $(f - 1)\,M_\star$", zorder=3)
    points(ax, mass * 1e9, added_fraction, style, color=BLUE, label=r"Added gas inside $R_{max}$")
    ax.set_xlim(10 ** 7.5, 1e12)
    y_max = 1.05 * np.nanmax(np.abs(np.concatenate([mond_fraction[has_f], added_fraction])))
    ax.set_ylim(-y_max, y_max)
    ax.legend(frameon=False, labelcolor=INK, fontsize=style["halo_note"], loc=style["halo_mond_legend"])
    return fig


GRAPHS = {
    "1_added_gas_vs_lelli_gas": added_gas_vs_lelli_gas,
    "2_added_gas_vs_lelli_mass": added_gas_vs_lelli_mass,
    "3_total_r200_vs_lelli_mass": total_r200_vs_lelli_mass,
    "4_baryon_fraction_vs_lelli_mass": baryon_fraction_vs_lelli_mass,
    "5_baryonic_tully_fisher": baryonic_tully_fisher,
    "6_added_fraction_vs_mond": added_fraction_vs_mond,
}


def draw_graphs(folder, style=SCREEN_STYLE, file_type="png"):
    """Every graph, from the table in folder."""
    table = read_table(Path(folder) / TABLE_FILE)
    for name, graph in GRAPHS.items():
        fig = graph(table, style)
        if style["layout"] is None:
            fig.tight_layout()
        save_figure(fig, Path(folder) / f"{name}.{file_type}", tight=False)


def main(case="cgm"):
    use_case(case)
    core_densities = load_core_densities(CORE_DENSITIES_FILE)
    properties = load_properties()
    curves = load_rotation_curves()
    OUTPUT_DIR.mkdir(exist_ok=True)
    grid_dark_mass = load_grid_dark_mass(list(core_densities))
    mond_f = load_mond_upsilon()
    rows = [build_row(name, n0, properties, curves, grid_dark_mass, mond_f) for name, n0 in core_densities.items()]

    table_file = OUTPUT_DIR / TABLE_FILE
    write_table(rows, table_file)
    draw_graphs(OUTPUT_DIR)

    inside = sum(row["R200"] < row["R_max"] for row in rows)
    print(f"{len(rows)} galaxies written to {table_file}")
    print(f"R200 inside R_max for {inside} galaxies (treating all Lelli mass as enclosed is then only approximate)")
    print(f"Total added gas inside R_max / total Lelli gas: {sum(r['Add_Rmax'] for r in rows) / sum(r['Gas'] for r in rows):.3f}")
    print(f"Total added gas inside R_max / total Lelli mass: {sum(r['Add_Rmax'] for r in rows) / sum(r['Mass'] for r in rows):.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cgm")
