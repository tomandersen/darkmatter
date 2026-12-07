"""Four global acceleration plots side by side for the paper, with one point density colour scale.

Reads global_accel_points.txt, which the model writes next to global_predicted_accel_vs_obs.png, from four of paper.py's
step 4 test runs. A run without that file, from before the model wrote it, is run again first, into its own folder, with
the same arguments as paper.py. That takes a few minutes for each.

The point density is a Gaussian KDE in (log g_pred, log g_obs) with one kernel for all four panels, so a colour is the
same density in every panel: Scott's rule for one panel's number of points, on the spread of all four panels together.
Each panel has the same points, so the densities can be compared directly.

  .venv/bin/python sparc/accel_panels.py
Writes accel_panels.png to the run folder.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
from scipy.spatial.distance import cdist

from paper import test_runs
from paper_params import output_dir, run_dir
from sparc_data import GRAPH_DPI
from sparc_dm_bruteCGM import ACCEL_PLOT_MAX, ACCEL_PLOT_MIN, ACCEL_POINTS_FILE, run_sparc_dm_brute_cgm

# (test run in paper.py, title). The title can use k and density, from the run's points file
PANELS = (
    ("newton", "Newton - baryons only"),
    ("no_gas", "No added gas, k = {k:.2f}"),
    ("single_gas_cgm", "Add gas {density:.3g} cm$^{{-3}}$, k = {k:.2f}"),
    ("core_file_cgm", "Add gas fit, k = {k:.2f}"),
)
PANEL_SIZE_IN = 9  # each panel as wide as global_predicted_accel_vs_obs.png, which is 9 x 9 in


def points_file(name):
    """The run's points file, after running the test again if the file is not there."""
    folder, kwargs = test_runs()[name]
    path = Path(output_dir(folder)) / ACCEL_POINTS_FILE
    if not path.exists():
        print(f"No {path}: running test {name} again, with paper.py's arguments")
        run_sparc_dm_brute_cgm(output_graphs=True, output_dir_override=output_dir(folder), **kwargs)
    return path


def read_points(path):
    """(header values, g_pred, g_obs), only the points inside the axes."""
    header = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") and "=" in line:
            name, _, value = line[1:].partition("=")
            header[name.strip()] = value.strip()
    g_pred, g_obs = np.loadtxt(path, comments="#", usecols=(2, 3), unpack=True)
    inside = (g_pred >= ACCEL_PLOT_MIN) & (g_pred <= ACCEL_PLOT_MAX) & (g_obs >= ACCEL_PLOT_MIN) & (g_obs <= ACCEL_PLOT_MAX)
    if not inside.all():
        print(f"{path}: {np.count_nonzero(~inside)} points outside the axes, not plotted")
    return header, g_pred[inside], g_obs[inside]


def shared_kernel_densities(panels_xy):
    """Density at every point of every panel, in points per dex^2 over the panel's point count, with one Gaussian kernel."""
    n_panel = np.mean([xy.shape[1] for xy in panels_xy])
    kernel_cov = np.cov(np.hstack(panels_xy)) * n_panel ** (-1 / 3)  # Scott's rule in 2D: factor n^(-1/6), squared
    whiten = np.linalg.inv(np.linalg.cholesky(kernel_cov))
    norm = 1.0 / (2 * np.pi * np.sqrt(np.linalg.det(kernel_cov)))
    densities = []
    for xy in panels_xy:
        u = (whiten @ xy).T
        densities.append(norm * np.exp(-0.5 * cdist(u, u, "sqeuclidean")).mean(axis=1))
    return densities


def main():
    os.chdir(Path(__file__).resolve().parent.parent)  # the model opens its data files relative to the repo root

    panels = []
    for name, title in PANELS:
        header, g_pred, g_obs = read_points(points_file(name))
        k = float(header["k"])
        density = float(header["add_core_gas_central_density"])
        panels.append((title.format(k=k, density=density), g_pred, g_obs))
        print(f"{name}: {len(g_pred)} points, k = {k:.4f}")

    densities = shared_kernel_densities([np.log10(np.vstack([g_pred, g_obs])) for _, g_pred, g_obs in panels])
    norm = Normalize(vmin=min(d.min() for d in densities), vmax=max(d.max() for d in densities))

    fig, axes = plt.subplots(1, len(panels), figsize=(PANEL_SIZE_IN * len(panels), PANEL_SIZE_IN), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (title, g_pred, g_obs), density in zip(axes, panels, densities):
        order = density.argsort()  # densest points on top
        sc = ax.scatter(g_pred[order], g_obs[order], c=density[order], cmap="viridis", norm=norm, s=12, alpha=0.7, edgecolors="none")
        ax.plot([ACCEL_PLOT_MIN, ACCEL_PLOT_MAX], [ACCEL_PLOT_MIN, ACCEL_PLOT_MAX], "k--", linewidth=1.2, label="Newton")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(ACCEL_PLOT_MIN, ACCEL_PLOT_MAX)
        ax.set_ylim(ACCEL_PLOT_MIN, ACCEL_PLOT_MAX)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=18)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda value, _: f"{np.log10(value):.0f}"))  # -13, not 10^-13
        ax.tick_params(labelsize=13)
        ax.grid(True, which="major", ls="--", alpha=0.5)

    axes[0].set_ylabel(r"Observed Acceleration $\log(g_\mathrm{obs})$ [m s$^{-2}$]", fontsize=16)
    axes[0].legend(fontsize=13, loc="upper left")
    fig.supxlabel(r"Predicted Acceleration $\log(g_\mathrm{pred})$ [m s$^{-2}$]", fontsize=16)
    cbar = fig.colorbar(sc, ax=axes, fraction=0.012, pad=0.01)
    cbar.set_label("Point Density (log-space KDE)", fontsize=16)
    cbar.ax.tick_params(labelsize=13)

    out = run_dir() / "accel_panels.png"
    fig.savefig(out, dpi=GRAPH_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
