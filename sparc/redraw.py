"""Draws the graphs of a finished run again, from its saved data. Runs no models. For after a change to the drawing code.

  .venv/bin/python sparc/redraw.py 2026_12_08-production                              every graph of the run, in place
  .venv/bin/python sparc/redraw.py 2026_12_08-production --test core_file_cgm         only one of its test runs
  .venv/bin/python sparc/redraw.py 2026_12_08-production --galaxies NGC5985 IC2574    only these galaxies
  .venv/bin/python sparc/redraw.py 2026_12_08-production --pdf                        PDFs in the paper's style, next to the PNGs
  .venv/bin/python sparc/redraw.py some/folder                                        any folder the model wrote to

Test runs made before the model saved plot_data.npz are skipped. paper.py --plot-data fills those in.
"""
import argparse
from contextlib import nullcontext
from pathlib import Path

import accel_panels
import added_gas_table
import plots
from paper_figures import PRINT_RC, PRINT_STYLE
from paper_params import RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a run_tag in sparc/results, or a folder with a plot_data.npz")
    parser.add_argument("--test", help="only this folder of the run, eg core_file_cgm or added_gas_cgm")
    parser.add_argument("--galaxies", nargs="+", help="only the graphs of these galaxies")
    parser.add_argument("--pdf", action="store_true", help="PDFs in the paper's style instead of PNGs")
    args = parser.parse_args()

    run_folder = RESULTS_DIR / args.run if (RESULTS_DIR / args.run).is_dir() else Path(args.run)
    style, file_type = (PRINT_STYLE, "pdf") if args.pdf else (plots.SCREEN_STYLE, "png")
    folders = [run_folder / args.test] if args.test else [run_folder, *sorted(path for path in run_folder.glob("*") if path.is_dir())]

    drawn = 0
    with plots.plt.rc_context(PRINT_RC) if args.pdf else nullcontext():
        for folder in folders:
            if (folder / plots.PLOT_DATA_FILE).exists():
                print(f"\n{folder}")
                plots.draw_run(folder, style, args.galaxies, file_type)
            elif (folder / added_gas_table.TABLE_FILE).exists() and not args.galaxies:
                print(f"\n{folder}")
                added_gas_table.draw_graphs(folder, style, file_type)
            else:
                if (folder / plots.ACCEL_POINTS_FILE).exists():
                    print(f"\n{folder}: skipped, it has no {plots.PLOT_DATA_FILE}")
                continue
            drawn += 1
        has_panels = all((run_folder / folder / plots.ACCEL_POINTS_FILE).exists() for folder, _ in accel_panels.PANELS)
        if has_panels and not args.test and not args.galaxies:
            plots.save_figure(accel_panels.figure(run_folder, style), run_folder / f"accel_panels.{file_type}", style["tight"])
            drawn += 1
    if not drawn:
        raise SystemExit(f"Nothing to draw in {run_folder}")


if __name__ == "__main__":
    main()
