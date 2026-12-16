"""Makes the figures of the paper, as PDFs in paper/images, from the saved data of one run. Takes seconds, runs no models.

  .venv/bin/python sparc/paper_figures.py                      every figure
  .venv/bin/python sparc/paper_figures.py NGC5985 halo         only the figures with one of these in their name
  .venv/bin/python sparc/paper_figures.py --out /tmp/try       somewhere else, to try out a style
  .venv/bin/python sparc/paper_figures.py --run <run_tag> --out /tmp/try     from another run

To change how the figures print, edit PRINT_STYLE and PRINT_RC. To add a figure, add a line to FIGURES, and use it in
paper/darkmass.tex. To move the paper to a new run, change PAPER_RUN. It is set here, and not taken from paper_params.py, so starting
a new run doesn't change the paper.

Each figure is drawn at the size it is printed, so a 0.5 pt line here is 0.5 pt on the page, and text is the size given here. This
holds while the width in \\includegraphics matches the width here: an MNRAS column is 3.38 in, the page is 7.03 in.
"""
import argparse
from functools import cache
from pathlib import Path

import accel_panels
import added_gas_table
import plots
from paper_params import RESULTS_DIR

PAPER_RUN = "2026_12_08-production"
IMAGES_DIR = Path(__file__).resolve().parent.parent / "paper" / "images"

COLUMN_IN = 3.38
PAGE_IN = 7.03

PRINT_RC = {
    "font.family": "STIXGeneral",  # Times, like the paper's text
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,            # real fonts in the PDF, so text can be selected and journals accept it
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "lines.markeredgewidth": 0.5,
    "legend.labelspacing": 0.3,
}

# Text and lines in points, figures in inches. The names are explained by SCREEN_STYLE in plots.py, and used in the drawing code
PRINT_STYLE = {
    "layout": "constrained",
    "tight": False,
    # rotation curves, 0.7 of the page as in the appendix
    "curve_size": (0.7 * PAGE_IN, 0.5 * PAGE_IN),
    "curve_label": 9, "curve_title": 10, "curve_tick": 8, "curve_legend": 7, "curve_legend_below": True,
    "total_line": 1.5, "dark_matter_line": 1.0, "gas_used_line": 0.7, "gas_in_disk_line": 1.0, "gas_lelli_line": 1.4,
    "disk_line": 0.8, "bulge_line": 0.8, "baryons_line": 0.8, "mond_line": 1.0,
    "observed_marker": 2.2, "error_line": 0.6, "error_cap": 1.3, "error_cap_line": 0.6, "curve_grid_line": 0.4,
    # heatmap, one column
    "heatmap_size": (COLUMN_IN, 0.87 * COLUMN_IN),
    "heatmap_label": 8, "heatmap_title": 9, "heatmap_tick": 7, "contour_label": 6, "contour_line": 0.6,
    "heatmap_bar_aspect": 22,
    # halo graphs, one column
    "halo_size": (0.95 * COLUMN_IN, 0.74 * COLUMN_IN),
    "halo_label": 8, "halo_title": 8, "halo_tick": 7, "halo_note": 7, "halo_marker": 9, "halo_marker_edge": 0.3,
    "halo_cross": 16, "halo_cross_line": 0.7,
    "halo_line": 0.7, "halo_grid_line": 0.5, "halo_mond_legend": "lower left",
    # acceleration panels, the full page width
    "panels_size": (PAGE_IN, 0.94 * PAGE_IN),
    "panels_label": 10, "panels_title": 10, "panels_tick": 8, "panels_marker": 2.5, "panels_line": 0.8, "panels_grid_line": 0.5,
}


# Reading a run or a table once is enough for all the figures that use it
load_run = cache(plots.load_run)
read_table = cache(added_gas_table.read_table)


def curve(folder, gal):
    return lambda run: plots.rotation_curve(load_run(run / folder), gal, PRINT_STYLE)


def gas_heatmap(folder, gal):
    return lambda run: plots.gas_heatmap(load_run(run / folder), gal, PRINT_STYLE)


def halo(graph):
    return lambda run: graph(read_table(run / "added_gas_cgm" / added_gas_table.TABLE_FILE), PRINT_STYLE)


def panels(run):
    return accel_panels.figure(run, PRINT_STYLE)


# The figures of the paper: file in paper/images, without .pdf: how to draw it. The folders are the test runs of paper.py's test_runs
FIGURES = {
    "ESO116-G012_gas_heatmap": gas_heatmap("core_file_cgm", "ESO116-G012"),
    "all/accel_panels": panels,
    "halo/3_total_r200_vs_lelli_mass": halo(added_gas_table.total_r200_vs_lelli_mass),
    "halo/4_baryon_fraction_vs_lelli_mass": halo(added_gas_table.baryon_fraction_vs_lelli_mass),
    "halo/6_added_fraction_vs_mond": halo(added_gas_table.added_fraction_vs_mond),
    # one galaxy in all four fits
    "compare/NGC5985_dm_mass_newton": curve("Newton", "NGC5985"),
    "compare/NGC5985_dm_mass_no_gas": curve("no_gas", "NGC5985"),
    "compare/NGC5985_dm_mass_single": curve("single_gas_cgm", "NGC5985"),
    "compare/NGC5985_dm_mass_variable_gas": curve("core_file_cgm", "NGC5985"),
    # gallery
    **{f"gallery/{gal}_dm_mass": curve("core_file_cgm", gal) for gal in (
        "IC2574", "UGC05721", "NGC2976", "NGC2403", "UGC02885", "ESO116-G012", "UGC04483", "NGC6503", "NGC3953")},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="only figures with one of these in their name. Default: all")
    parser.add_argument("--run", default=PAPER_RUN, help=f"run_tag to draw from. Default: {PAPER_RUN}")
    parser.add_argument("--out", type=Path, default=IMAGES_DIR, help="folder to write to. Default: paper/images")
    args = parser.parse_args()
    if args.run != PAPER_RUN and args.out == IMAGES_DIR:
        parser.error("the paper uses one run, PAPER_RUN. Give --out to draw another run somewhere else")

    chosen = [name for name in FIGURES if not args.names or any(part in name for part in args.names)]
    if not chosen:
        parser.error(f"no figure matches {args.names}. The figures are:\n  " + "\n  ".join(FIGURES))
    for name in chosen:
        with plots.plt.rc_context(PRINT_RC):
            path = args.out / f"{name}.pdf"
            plots.save_figure(FIGURES[name](RESULTS_DIR / args.run), path, tight=False)
        print(f"{path}  {path.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
