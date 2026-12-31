"""Draws the graphs of one model run, from the data the run saved. No physics here, and no model run needed.

The model (sparc_dm_bruteCGM.py) saves its data in the run's output folder, then calls draw_run. redraw.py calls draw_run again
later, and paper_figures.py draws the figures of the paper with its own style. So a graph looks the same whoever draws it.

  plot_data.npz            settings, and every per-galaxy number and curve
  gas_slices.npz           the gas density slices of the heatmaps, on runs that draw heatmaps
  global_accel_points.txt  the points of the acceleration graph, for accel_panels.py

A style holds the sizes: figures in inches, text and lines in points. SCREEN_STYLE is the PNGs. The paper's is in paper_figures.py.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.stats import gaussian_kde

from cgm_integral import dm_density_term
from sparc_data import GRAPH_DPI

PLOT_DATA_FILE = "plot_data.npz"
GAS_SLICES_FILE = "gas_slices.npz"
ACCEL_POINTS_FILE = "global_accel_points.txt"

# same axes on every run, so the graphs can be compared
ACCEL_PLOT_MIN = 1e-13
ACCEL_PLOT_MAX = 5e-8

KPC_TO_M = 3.086e19
PDF_MESH_DPI = 600  # the heatmap colours are an image inside a PDF, at this resolution. Everything else in a PDF is vector

# Rotation curve dash patterns: (0, (dash, gap, ...)) in line widths
DARK_MATTER_DASHES = (0, (8, 2.5))            # long dashes
MOND_DASHES = (0, (5, 1.5, 1, 1.5, 1, 1.5))   # dash, dot, dot
GAS_LELLI_DOTS = (0, (1, 2.6))                # dots further apart than "dotted", so they show on top of the gas (as used) line
GAS_IN_DISK_DASHES = (0, (4, 8))              # loosely dashed
DARK_GREY = "#444444"
STARS_COLOR = "#FFBF00"                       # disk and bulge, told apart by their dashes

SCREEN_STYLE = {
    "layout": None,       # matplotlib layout engine
    "tight": True,        # crop the saved file to what is drawn. The paper needs exact sizes instead
    # rotation curves
    "curve_size": (9, 6),
    "curve_label": 12, "curve_title": 12, "curve_tick": 10, "curve_legend": "small",
    "curve_legend_below": False,  # True: under the plot, where it hides no data. Needs the constrained layout
    "total_line": 2, "dark_matter_line": 1.0, "gas_used_line": 0.5, "gas_in_disk_line": 0.9, "gas_lelli_line": 1.5,
    "disk_line": 0.7, "bulge_line": 0.7, "baryons_line": 0.7, "mond_line": 1,
    "observed_marker": 2, "error_line": 0.6, "error_cap": 1.5, "error_cap_line": 1.0, "curve_grid_line": 0.5,
    # heatmaps
    "heatmap_size": (9, 8),
    "heatmap_label": 10, "heatmap_title": 12, "heatmap_tick": 10, "contour_label": 7, "contour_line": 0.8,
    "heatmap_bar_aspect": 20,  # colour bar height over width
    # halo graphs, added_gas_table.py
    "halo_size": (7, 5.2),
    "halo_label": 10, "halo_title": 12, "halo_tick": 10, "halo_note": 9, "halo_marker": 26, "halo_marker_edge": 0.5,
    "halo_cross": 40, "halo_cross_line": 1.2,
    "halo_line": 0.9, "halo_grid_line": 0.7, "halo_mond_legend": "upper left",
    # the 2 x 2 acceleration figure, accel_panels.py
    "panels_size": (18, 17),
    "panels_label": 22, "panels_title": 24, "panels_tick": 19, "panels_marker": 12, "panels_line": 1.2, "panels_grid_line": 0.8,
}


@dataclass
class Run:
    folder: Path
    settings: dict
    galaxies: dict  # {galaxy: {name: array or float}}, in the order of the run

    def gas_slice(self, gal):
        """Gas density [m^-3] on the R_grid_kpc x Z_grid_kpc plane, out to 1.1 R_max."""
        with np.load(self.folder / GAS_SLICES_FILE) as slices:
            return slices[gal].astype(float)


# ---------------------------------------------------------
# SAVED DATA
# ---------------------------------------------------------

def save_run(folder, settings, galaxies, with_slices):
    """Writes everything the graphs need. Every entry of each galaxy's dict is kept, so new graphs can be made later too."""
    folder = Path(folder)
    arrays = {f"{gal}/{name}": value for gal, g in galaxies.items() for name, value in g.items() if name != "gas_density_slice_m3"}
    np.savez_compressed(folder / PLOT_DATA_FILE, settings=json.dumps(settings), galaxy_names=list(galaxies), **arrays)

    slices_file = folder / GAS_SLICES_FILE
    if with_slices:
        np.savez_compressed(slices_file, **{gal: g["gas_density_slice_m3"].astype(np.float32) for gal, g in galaxies.items()})
    else:
        slices_file.unlink(missing_ok=True)  # left from an earlier run in this folder

    save_accel_points(load_run(folder))


def load_run(folder):
    path = Path(folder) / PLOT_DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"No {PLOT_DATA_FILE} in {folder}. The run was made before the model saved it, or has not been done")
    with np.load(path) as data:
        galaxies = {str(gal): {} for gal in data["galaxy_names"]}
        for key in data.files:
            gal, slash, name = key.partition("/")
            if slash:
                value = data[key]
                galaxies[gal][name] = value if value.ndim else value.item()
        return Run(Path(folder), json.loads(str(data["settings"])), galaxies)


def accel_points(run):
    """(labels, g_pred, g_obs) in m/s^2 for every observed point. A label is (galaxy, R in kpc)."""
    labels, g_pred, g_obs = [], [], []
    for gal, g in run.galaxies.items():
        r_m = g["R"] * KPC_TO_M
        valid = r_m > 0
        g_pred.extend((g["V_tot_kms"][valid] * 1000.0) ** 2 / r_m[valid])
        g_obs.extend((g["Vobs"][valid] * 1000.0) ** 2 / r_m[valid])
        labels.extend((gal, r) for r in g["R"][valid])
    return labels, np.array(g_pred), np.array(g_obs)


def save_accel_points(run):
    settings = run.settings
    with open(run.folder / ACCEL_POINTS_FILE, "w") as f:
        f.write("# Every point of global_predicted_accel_vs_obs.png, before the cut to the axes. Read by accel_panels.py\n")
        f.write(f"# power_w = {settings['power_w']}\n")
        f.write(f"# k = {settings['k']}\n")
        for name in ("use_core_gas_file", "add_core_gas_central_density", "add_real_cgm_central_density"):
            f.write(f"# {name} = {settings[name]}\n")
        f.write("# galaxy R_kpc g_pred g_obs (m/s^2)\n")
        for (gal, r), g_p, g_o in zip(*accel_points(run)):
            f.write(f"{gal} {r:.3f} {g_p:.6e} {g_o:.6e}\n")


# ---------------------------------------------------------
# ONE GALAXY
# ---------------------------------------------------------

def rotation_curve(run, gal, style=SCREEN_STYLE):
    g, settings = run.galaxies[gal], run.settings
    fig, ax = plt.subplots(figsize=style["curve_size"], layout=style["layout"])

    # baryons + dm only over the observed range, R_min to R_max, with the ends put on exactly
    r_min, r_max = g["R"][0], g["R"][-1]
    inside = (g["R_grid_kpc"] > r_min) & (g["R_grid_kpc"] < r_max)
    r_total = np.concatenate(([r_min], g["R_grid_kpc"][inside], [r_max]))
    ax.plot(r_total, np.interp(r_total, g["R_grid_kpc"], g["V_tot_grid_kms"]), "r-", linewidth=style["total_line"], label="baryons + dm")
    ax.plot(g["R_grid_kpc"], g["V_dm_grid_kms"], color=DARK_GREY, linestyle=DARK_MATTER_DASHES, label="dark matter (dm)",
            linewidth=style["dark_matter_line"])
    ax.plot(g["R_grid_kpc"], g["Vgas_test_grid_kms"], "g", label="gas (as used)", linewidth=style["gas_used_line"])
    ax.plot(g["R_grid_kpc"], g["Vgas_test_inDisk_grid_kms"], "g", label="gas (in disk)", linestyle=GAS_IN_DISK_DASHES, linewidth=style["gas_in_disk_line"])
    ax.plot(g["R"], g["Vgas"], "g", label="gas (Lelli)", linestyle=GAS_LELLI_DOTS, linewidth=style["gas_lelli_line"])

    # Lelli 2016 used 0.5 and 0.7. Other Upsilons are shown in the legend, and the baryons are then not Lelli's
    upsilon_disk, upsilon_bulge = settings["upsilon_disk"], settings["upsilon_bulge"]
    disk_is_lelli, bulge_is_lelli = np.isclose(upsilon_disk, 0.5), np.isclose(upsilon_bulge, 0.7)
    disk_label = "disk (Lelli)" if disk_is_lelli else rf"disk ($\Upsilon$:{upsilon_disk:.2f})"
    bulge_label = "bulge (Lelli)" if bulge_is_lelli else rf"bulge ($\Upsilon$:{upsilon_bulge:.2f})"
    baryons_label = "baryons (Lelli)" if disk_is_lelli and bulge_is_lelli else "baryons (SPARC)"
    has_bulge = np.any(g["Vbul"] > 0)

    ax.plot(g["R"], g["Vdisk"], STARS_COLOR, label=disk_label, linestyle="dashdot", linewidth=style["disk_line"])
    if has_bulge:
        ax.plot(g["R"], g["Vbul"], STARS_COLOR, label=bulge_label, linestyle="dashed", linewidth=style["bulge_line"])
    v_baryons = np.sqrt(np.clip(g["Vdisk"] ** 2 + g["Vbul"] ** 2 + g["Vgas"] * np.abs(g["Vgas"]), 0, None))
    ax.plot(g["R"], v_baryons, "blue", label=baryons_label, linewidth=style["baryons_line"])
    ax.set_xlim(0.0, r_max + r_max * 0.02)

    # MOND is left out of the Newton run, where the power is effectively off, and when only the dark matter fit has a parameter per galaxy
    mond_style = dict(color="c", linestyle=MOND_DASHES, linewidth=style["mond_line"])
    if settings["k"] < 1e-3:
        pass
    elif settings["mond_is_fitted"]:
        mond_label = rf"MOND $\Upsilon_\star$:{g['mond_upsilon_disk']:.2f}"
        if has_bulge:
            mond_label += rf" $\Upsilon_b$:{g['mond_upsilon_bulge']:.2f}"
        ax.plot(g["R"], g["V_mond_kms"], label=mond_label, **mond_style)
    elif not settings["use_core_gas_file"]:
        ax.plot(g["R"], g["V_mond_kms"], label="MOND", **mond_style)

    ax.errorbar(g["R"], g["Vobs"], yerr=g["eVobs"], fmt="ko", label="observed", markersize=style["observed_marker"],
                capsize=style["error_cap"], capthick=style["error_cap_line"], elinewidth=style["error_line"])

    ax.set_xlabel("Radius [kpc]", fontsize=style["curve_label"])
    ax.set_ylabel(r"$V_\mathrm{obs}$ [km/s]", fontsize=style["curve_label"])
    title = f"{gal} Kinematics (k = {settings['k']:.2f}, added gas: {g['added_gas_fraction']:.3f})"
    if settings["upsilon_factor"] != 1.0:
        title += rf"$\Upsilon_f$:{settings['upsilon_factor']:.2f}"
    ax.set_title(title, fontsize=style["curve_title"])
    ax.tick_params(labelsize=style["curve_tick"])
    if style["curve_legend_below"]:
        fig.legend(fontsize=style["curve_legend"], loc="outside lower center", ncols=5, frameon=False,
                   handlelength=2.4, columnspacing=0.6, handletextpad=0.4)  # handles long enough to show the dash patterns
    else:
        ax.legend(fontsize=style["curve_legend"]).get_frame().set_linewidth(0.0)
    ax.grid(True, linewidth=style["curve_grid_line"], alpha=0.7)
    return fig


def _edge_on_heatmap(g, density_cm3, cmap, colorbar_label, title, style):
    """Whole disk seen edge on, in a square frame out to the edge of the model, 1.1 R_max. The -R half is a mirror of the +R half."""
    x_kpc = np.concatenate((-g["R_grid_kpc"][::-1], g["R_grid_kpc"]))
    density_full = np.concatenate((density_cm3[::-1, :], density_cm3), axis=0)
    x_mesh, z_mesh = np.meshgrid(x_kpc, g["Z_grid_kpc"], indexing="ij")

    fig, ax = plt.subplots(figsize=style["heatmap_size"], layout=style["layout"])
    vmin = max(density_cm3.max() * 1e-4, 1e-6)
    mesh = ax.pcolormesh(x_mesh, z_mesh, density_full, shading="auto", cmap=cmap, rasterized=True,
                         norm=mcolors.LogNorm(vmin=vmin, vmax=density_cm3.max()))
    colorbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04, aspect=style["heatmap_bar_aspect"])
    colorbar.set_label(colorbar_label, fontsize=style["heatmap_label"])
    colorbar.ax.tick_params(labelsize=style["heatmap_tick"])

    # white lines at each factor of 10. Empty cells are NaN so no line gets drawn around the edge of the sphere
    levels = 10.0 ** np.arange(np.ceil(np.log10(vmin)), np.floor(np.log10(density_cm3.max())) + 1)
    if len(levels) > 0:
        contours = ax.contour(x_mesh, z_mesh, np.where(density_full > 0, density_full, np.nan), levels=levels, colors="white",
                              linewidths=style["contour_line"])
        ax.clabel(contours, fmt="%.0e", fontsize=style["contour_label"])

    edge_kpc = g["R_grid_kpc"][-1]
    ax.set_xlim(-edge_kpc, edge_kpc)
    ax.set_ylim(-edge_kpc, edge_kpc)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (kpc)", fontsize=style["heatmap_label"])
    ax.set_ylabel("z (kpc)", fontsize=style["heatmap_label"])
    ax.set_title(title, fontsize=style["heatmap_title"])
    ax.tick_params(labelsize=style["heatmap_tick"])
    return fig


def gas_heatmap(run, gal, style=SCREEN_STYLE):
    return _edge_on_heatmap(run.galaxies[gal], run.gas_slice(gal) / 1e6, "viridis", "Gas Density (particles / cm$^3$)",
                            f"{gal} 2D Gas Density (y=0 slice)", style)


def dm_heatmap(run, gal, style=SCREEN_STYLE):
    settings = run.settings
    dm_density_cm3 = settings["dm_protons_per_cm3"] * dm_density_term(run.gas_slice(gal), settings["dm_cutoff_density"] * 100 ** 3)
    return _edge_on_heatmap(run.galaxies[gal], dm_density_cm3, "plasma", "DM Density Equivalent (protons / cm$^3$)",
                            f"{gal} 2D Dark Mass Density (y=0 slice)\n$k={settings['k']:.2f}$", style)


# ---------------------------------------------------------
# ALL GALAXIES TOGETHER
# ---------------------------------------------------------

def _global_title(run):
    k = run.settings["k"]
    return f"Global Fit\n(k = {'0' if k == 0 else f'{k:.2f}'})"


def global_fit(run):
    v_obs = np.concatenate([g["Vobs"] for g in run.galaxies.values()])
    v_pred = np.concatenate([g["V_tot_kms"] for g in run.galaxies.values()])
    max_val = max(v_obs.max(), v_pred.max())
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(v_pred, v_obs, alpha=0.3, edgecolors="none", c="blue")
    ax.plot([0, max_val], [0, max_val], "k--", linewidth=2, label="Newton")
    ax.set_xlabel("Predicted Velocity (km/s)", fontsize=12)
    ax.set_ylabel("Observed Velocity (km/s)", fontsize=12)
    ax.set_title(_global_title(run), fontsize=14)
    ax.legend(fontsize="small")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlim(0, max_val + 20)
    ax.set_ylim(0, max_val + 20)
    return fig


def label_exponents(*axes):
    """Labels log axes -13 and not 10^-13. For ax.xaxis and ax.yaxis."""
    for axis in axes:
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{np.log10(value):.0f}"))


def log_accel_axes(ax):
    """The axes every acceleration graph shares: log, ACCEL_PLOT_MIN to ACCEL_PLOT_MAX, labelled -13 and not 10^-13."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ACCEL_PLOT_MIN, ACCEL_PLOT_MAX)
    ax.set_ylim(ACCEL_PLOT_MIN, ACCEL_PLOT_MAX)
    ax.set_aspect("equal", adjustable="box")  # not ax.axis('square'), which autoscales and pads the limits
    label_exponents(ax.xaxis, ax.yaxis)


def inside_accel_axes(g_pred, g_obs):
    return (g_pred >= ACCEL_PLOT_MIN) & (g_pred <= ACCEL_PLOT_MAX) & (g_obs >= ACCEL_PLOT_MIN) & (g_obs <= ACCEL_PLOT_MAX)


def global_accel(run):
    labels, g_pred, g_obs = accel_points(run)
    inside = inside_accel_axes(g_pred, g_obs)
    for i in np.flatnonzero(~inside):
        print(f"Not plotted, outside the axes: {labels[i][0]} R = {labels[i][1]:.2f} kpc, g_pred = {g_pred[i]:.2e}, g_obs = {g_obs[i]:.2e}")
    x, y = g_pred[inside], g_obs[inside]

    fig, ax = plt.subplots(figsize=(9, 9))
    try:
        log_xy = np.vstack([np.log10(x), np.log10(y)])
        density = gaussian_kde(log_xy)(log_xy)
        order = density.argsort()  # densest points on top
        points = ax.scatter(x[order], y[order], c=density[order], cmap="viridis", s=12, alpha=0.7, edgecolors="none")
        fig.colorbar(points, ax=ax, fraction=0.046, pad=0.04).set_label("Point Density (log-space KDE)", fontsize=11)
    except (ValueError, np.linalg.LinAlgError):  # too few points for a KDE
        ax.scatter(x, y, alpha=0.3, edgecolors="none", c="blue")
    ax.plot([ACCEL_PLOT_MIN, ACCEL_PLOT_MAX], [ACCEL_PLOT_MIN, ACCEL_PLOT_MAX], "k--", linewidth=1.2, label="Newton")
    log_accel_axes(ax)
    ax.set_ylabel(r"Observed Acceleration $\log(g_\mathrm{obs})$ [m s$^{-2}$]", fontsize=12)
    ax.set_xlabel(r"Predicted Acceleration $\log(g_\mathrm{pred})$ [m s$^{-2}$]", fontsize=12)
    ax.set_title(_global_title(run), fontsize=14)
    ax.legend(fontsize="small", loc="upper left")
    ax.grid(True, which="major", ls="--", alpha=0.5)
    return fig


# file name: (entry of each galaxy, colour, x label, title)
MASS_SCATTERS = {
    "mb_vs_R_max_DM_Mass": ("M_b", "blue", r"R_max Baryon Mass $M_b$ [$M_{\odot}$]", "Baryon Mass $M_b$ vs Dark Mass (to R_max)"),
    "gas_plus_tl_vs_R_max_DM_Mass": ("Gas_Plus_TL", "darkgreen", r"R_max Gas Mass + Stellar Mass (TL) [$M_{\odot}$]",
                                     "Gas + Stellar Mass vs Total Dark Mass (to R_max)"),
    "gas_mass_vs_R_max_DM_Mass": ("R_max_Gas_Mass", "purple", r"R_max Integrated Gas Mass [$M_{\odot}$]", "Gas Mass vs Total Dark Mass (to R_max)"),
}


def mass_scatter(run, name):
    key, color, xlabel, title = MASS_SCATTERS[name]
    mass = np.array([g[key] for g in run.galaxies.values()])
    dm_mass = np.array([g["R_max_DM_Mass"] for g in run.galaxies.values()])
    valid = (mass > 0) & (dm_mass > 0)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(mass[valid], dm_mass[valid], alpha=0.6, color=color, edgecolors="k", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(r"R_max Dark Mass [$M_{\odot}$]", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    return fig


# ---------------------------------------------------------
# FILES
# ---------------------------------------------------------

def save_figure(fig, path, tight=True):
    """Saves and closes a figure, as a PNG or a PDF by the path's ending."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_pdf = path.suffix == ".pdf"
    fig.savefig(path, bbox_inches="tight" if tight else None, dpi=PDF_MESH_DPI if is_pdf else GRAPH_DPI,
                metadata={"CreationDate": None} if is_pdf else None)  # no date, so an unchanged figure is an unchanged file
    plt.close(fig)


def draw_run(folder, style=SCREEN_STYLE, galaxies=None, file_type="png"):
    """Every graph of the run saved in folder. With a list of galaxies, only the graphs of those."""
    run = load_run(folder)
    print("\nDrawing the galaxy graphs...")
    has_slices = (run.folder / GAS_SLICES_FILE).exists()
    for gal in galaxies or run.galaxies:
        save_figure(rotation_curve(run, gal, style), run.folder / "galaxies" / f"{gal}_dm_mass.{file_type}", style["tight"])
        if has_slices:
            save_figure(gas_heatmap(run, gal, style), run.folder / "gas_heatmaps" / f"{gal}_gas_heatmap.{file_type}", style["tight"])
            save_figure(dm_heatmap(run, gal, style), run.folder / "dm_heatmaps" / f"{gal}_dm_heatmap.{file_type}", style["tight"])
    if galaxies:
        return
    print("Drawing the global graphs...")
    save_figure(global_fit(run), run.folder / f"global_fit_vs_obs.{file_type}")
    save_figure(global_accel(run), run.folder / f"global_predicted_accel_vs_obs.{file_type}")
    if run.settings["add_core_gas_central_density"] >= 0.0:
        for name in MASS_SCATTERS:
            save_figure(mass_scatter(run, name), run.folder / f"{name}.{file_type}")
