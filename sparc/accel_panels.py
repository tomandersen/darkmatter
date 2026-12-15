"""Four global acceleration plots in a 2 x 2 figure for the paper, with one point density colour scale.

Reads global_accel_points.txt, which the model writes next to global_predicted_accel_vs_obs.png, from four of paper.py's
step 4 test runs. Stops if any of the four is missing: those tests have not run yet, or ran before the model wrote the file.
paper.py runs this as step 6, once the tests are done.

The point density is a Gaussian KDE in (log g_pred, log g_obs) with one kernel for all four panels, so a colour is the
same density in every panel: Scott's rule for one panel's number of points, on the spread of all four panels together.
Each panel has the same points, so the densities can be compared directly.

  .venv/bin/python sparc/accel_panels.py
Writes accel_panels.png to the run folder. paper_figures.py makes the PDF for the paper.
"""
from pathlib import Path

import numpy as np
from matplotlib.colors import Normalize
from scipy.spatial.distance import cdist

from paper_params import PAPER_PARAMS, RESULTS_DIR
from plots import ACCEL_PLOT_MAX, ACCEL_PLOT_MIN, ACCEL_POINTS_FILE, SCREEN_STYLE, inside_accel_axes, log_accel_axes, plt, save_figure

# (folder of the test run in paper.py's test_runs, title). The title can use k and density, from the run's points file
PANELS = (
    ("Newton", "Newton - baryons only"),
    ("no_gas", "No added gas, k = {k:.2f}"),
    ("single_gas_cgm", "Add gas {density:.3g} cm$^{{-3}}$, k = {k:.2f}"),
    ("core_file_cgm", "Add gas fit, k = {k:.2f}"),
)


def points_files(run_folder):
    """The points file of each panel's test run. Stops, naming them, if any are missing."""
    paths = [run_folder / folder / ACCEL_POINTS_FILE for folder, _ in PANELS]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit("No points files yet for:\n  " + "\n  ".join(missing) +
                         f"\nRun paper.py to step 4 (the tests) for run {run_folder.name} first. This script runs no models.")
    return paths


def read_points(path):
    """(header values, g_pred, g_obs), only the points inside the axes."""
    header = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") and "=" in line:
            name, _, value = line[1:].partition("=")
            header[name.strip()] = value.strip()
    g_pred, g_obs = np.loadtxt(path, comments="#", usecols=(2, 3), unpack=True)
    inside = inside_accel_axes(g_pred, g_obs)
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


def figure(run_folder, style=SCREEN_STYLE):
    panels = []
    for (folder, title), path in zip(PANELS, points_files(run_folder)):
        header, g_pred, g_obs = read_points(path)
        k = float(header["k"])
        density = float(header["add_core_gas_central_density"])
        panels.append((title.format(k=k, density=density), g_pred, g_obs))
        print(f"{folder}: {len(g_pred)} points, k = {k:.4f}")

    densities = shared_kernel_densities([np.log10(np.vstack([g_pred, g_obs])) for _, g_pred, g_obs in panels])
    norm = Normalize(vmin=min(d.min() for d in densities), vmax=max(d.max() for d in densities))

    fig, axes = plt.subplots(2, 2, figsize=style["panels_size"], sharex=True, sharey=True, layout="compressed")
    for ax, (title, g_pred, g_obs), density in zip(axes.flat, panels, densities):
        order = density.argsort()  # densest points on top
        sc = ax.scatter(g_pred[order], g_obs[order], c=density[order], cmap="viridis", norm=norm, s=style["panels_marker"], alpha=0.7, edgecolors="none")
        ax.plot([ACCEL_PLOT_MIN, ACCEL_PLOT_MAX], [ACCEL_PLOT_MIN, ACCEL_PLOT_MAX], "k--", linewidth=style["panels_line"], label="Newton")
        log_accel_axes(ax)
        ax.set_title(title, fontsize=style["panels_title"])
        ax.tick_params(labelsize=style["panels_tick"])
        ax.grid(True, which="major", ls="--", alpha=0.5, linewidth=style["panels_grid_line"])

    axes[0, 0].legend(fontsize=style["panels_tick"], loc="upper left")
    fig.supylabel(r"Observed Acceleration $\log(g_\mathrm{obs})$ [m s$^{-2}$]", fontsize=style["panels_label"])
    fig.supxlabel(r"Predicted Acceleration $\log(g_\mathrm{pred})$ [m s$^{-2}$]", fontsize=style["panels_label"])
    cbar = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.015, aspect=45)  # tall enough for both rows
    cbar.set_label("Point Density (log-space KDE)", fontsize=style["panels_label"])
    cbar.ax.tick_params(labelsize=style["panels_tick"])
    return fig


def main():
    run_folder = RESULTS_DIR / PAPER_PARAMS["run_tag"]
    out = run_folder / "accel_panels.png"
    save_figure(figure(run_folder), out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
