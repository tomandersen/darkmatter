"""Builds the results website from one finished run. Runs no models.

  .venv/bin/python website/build_site.py                     into the gh-pages worktree, .claude/worktrees/gh-pages
  .venv/bin/python website/build_site.py --out /tmp/try      somewhere else

Copies website/pages, shrinks the run's PNGs to half size WebP, and writes the numbers as CSV and as data.js, which the pages read.
Needs Ghostscript (gs) to draw the front page of the paper.
The gh-pages worktree is made with: git worktree add .claude/worktrees/gh-pages gh-pages
"""
import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "sparc" / "results" / "2026_12_08-production"  # PAPER_RUN in sparc/paper_figures.py
POINTS = 3391
TORN_AT = 0.40  # how far down the front page the callout is torn
VELOCITY_ERROR = 0.15  # fraction of the predicted velocity, as in the paper's chi2

# folder of the run, name in the paper, fitted parameters, name in test_results.json
RUNS = [
    ("core_file_cgm", "Add gas fit", 177, "core_file_cgm"),
    ("single_gas_cgm", "Add gas", 2, "single_gas_cgm"),
    ("no_gas", "No added gas", 1, "no_gas"),
    ("Newton", "Newton", 0, "newton"),
]
KINDS = {"galaxies": "curve", "dm_heatmaps": "dm", "gas_heatmaps": "gas"}
FIGURES = {
    RUN / "accel_panels.png": "accel_panels",
    RUN / "added_gas_cgm" / "3_total_r200_vs_lelli_mass.png": "halo_mass",
    RUN / "added_gas_cgm" / "4_baryon_fraction_vs_lelli_mass.png": "baryon_fraction",
    RUN / "added_gas_cgm" / "6_added_fraction_vs_mond.png": "added_gas_vs_mond",
}


def shrink(job):
    source, target = job
    image = Image.open(source).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    image = Image.alpha_composite(white, image).convert("RGB")
    image = image.resize((image.width // 2, image.height // 2), Image.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "WEBP", quality=85, method=6)
    return target.stat().st_size


def torn_front_page(pdf, target):
    """The top of the paper's front page, torn off across the abstract."""
    with tempfile.TemporaryDirectory() as folder:
        page_file = Path(folder) / "page.png"
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dFirstPage=1", "-dLastPage=1", "-sDEVICE=png16m", "-r200",
                        "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={page_file}", str(pdf)], check=True)
        page = np.array(Image.open(page_file).convert("RGB"))
    height, width = int(page.shape[0] * TORN_AT), page.shape[1]
    random = np.random.default_rng(3)  # fixed, so the tear only changes when this does

    def ragged(steps):
        """Noise across the page. steps: (number of bumps, their size in pixels)"""
        return sum(size * np.interp(np.arange(width), np.linspace(0, width, bumps), random.uniform(-1, 1, bumps)) for bumps, size in steps)

    paper_edge = height - 50 + ragged([(7, 26), (30, 10), (120, 5), (500, 2.5)])
    print_edge = paper_edge - 9 - np.abs(ragged([(40, 7), (300, 4)]))  # the bare fibres along a tear
    row = np.arange(height)[:, None]
    page = page[:height]
    page[row > print_edge] = (236, 233, 226)
    alpha = np.clip(paper_edge - row, 0, 1) * 255
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack([page, alpha.astype(np.uint8)])).save(target, "WEBP", quality=88, method=6)


def image_jobs(names, out):
    jobs = [(source, out / "images" / f"{name}.webp") for source, name in FIGURES.items()]
    for folder, *_ in RUNS:
        for kind, short in KINDS.items():
            if folder == "Newton" and kind == "dm_heatmaps":
                continue  # the model is off in this run, there is no dark matter to show
            for name in names:
                found = list((RUN / folder / kind).glob(f"{name}_*.png"))
                if len(found) != 1:
                    raise SystemExit(f"expected one {kind} image for {name} in {folder}, found {len(found)}")
                jobs.append((found[0], out / "images" / folder / short / f"{name}.webp"))
    return jobs


def chi2(predicted, observed, error):
    return float((((predicted - observed) ** 2) / ((VELOCITY_ERROR * predicted) ** 2 + error ** 2)).sum())


def read_fits(folder, expected):
    """chi2 of the model and of MOND for each galaxy. Stops if the total is not the one the run reported."""
    data = np.load(RUN / folder / "plot_data.npz")
    fits, points = {}, 0
    for name in map(str, data["galaxy_names"]):
        observed, error = data[f"{name}/Vobs"], data[f"{name}/eVobs"]
        fits[name] = (len(observed), chi2(data[f"{name}/V_tot_kms"], observed, error), chi2(data[f"{name}/V_mond_kms"], observed, error))
        points += len(observed)
    per_point = sum(fit[1] for fit in fits.values()) / points
    if points != POINTS or abs(per_point / expected - 1) > 0.002:
        raise SystemExit(f"{folder}: chi2 per point is {per_point:.4f} over {points} points, the run says {expected:.4f}")
    return fits, json.loads(str(data["settings"])), per_point, sum(fit[2] for fit in fits.values()) / points


def read_halo_table():
    lines = (RUN / "added_gas_cgm" / "added_gas_table.txt").read_text().splitlines()
    notes = [line.lstrip("# ") for line in lines if line.startswith("#")]
    header, *rows = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    return notes, header, {row[0]: row for row in rows}


def read_sparc():
    """Hubble type, distance in Mpc, inclination and quality flag from the SPARC galaxy table."""
    galaxies = {}
    for line in (REPO / "sparc" / "SPARC_Lelli2016c.mrt.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 18:
            try:
                galaxies[parts[0]] = {"type": int(parts[1]), "distance": float(parts[2]), "inc": float(parts[5]), "q": int(parts[17])}
            except ValueError:
                continue
    return galaxies


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def number(text):
    value = float(text)
    return value if np.isfinite(value) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / ".claude" / "worktrees" / "gh-pages")
    out = parser.parse_args().out
    if not out.is_dir():
        raise SystemExit(f"{out} does not exist")

    reported = json.loads((RUN / "test_results.json").read_text())
    notes, header, halo = read_halo_table()
    sparc = read_sparc()
    names = sorted(halo)

    runs, fits = [], {}
    for folder, title, params, key in RUNS:
        fits[folder], settings, model, mond = read_fits(folder, reported[key]["err_per_point"])
        if sorted(fits[folder]) != names:
            raise SystemExit(f"{folder} and the halo table list different galaxies")
        runs.append({"id": folder, "name": title, "params": params, "k": None if folder == "Newton" else round(settings["k"], 3),
                     "chi2": round(model, 4), "mond": None if folder == "Newton" else round(mond, 4)})
    missing = [name for name in names if name not in sparc]
    if missing:
        raise SystemExit(f"not in the SPARC table: {missing}")

    galaxies = []
    for name in names:
        row = dict(zip(header, halo[name]))
        galaxies.append({
            "name": name, **sparc[name], "points": fits["Newton"][name][0],
            "chi2": {folder: round(fits[folder][name][1] / fits[folder][name][0], 3) for folder in fits},
            "mond": {folder: round(fits[folder][name][2] / fits[folder][name][0], 3) for folder in fits},
            **{key: number(row[column]) for key, column in {
                "mass": "Mass", "rmax": "R_max", "r200": "R200", "added": "Add_Rmax", "addedFraction": "Add/Mass",
                "dmRmax": "DM_Rmax", "dmR200": "DM_R200", "totR200": "Tot_R200", "vflat": "Vflat"}.items()},
        })

    for old in ("images", "data"):
        shutil.rmtree(out / old, ignore_errors=True)
    shutil.copytree(REPO / "website" / "pages", out, dirs_exist_ok=True)
    shutil.copy(REPO / "paper" / "darkmass.pdf", out / "darkmass.pdf")
    (out / ".nojekyll").touch()

    write_csv(out / "data" / "halo_masses.csv", header, [halo[name] for name in names])
    (out / "data" / "halo_masses_notes.txt").write_text("\n".join(notes) + "\n")
    write_csv(out / "data" / "fit_quality.csv", ["Galaxy", "points"] + [f"{kind}_{folder}" for folder in fits for kind in ("chi2_model", "chi2_mond")],
              [[name, fits["Newton"][name][0]] + [f"{fits[folder][name][i]:.4f}" for folder in fits for i in (1, 2)] for name in names])
    for folder in fits:
        shutil.copy(RUN / folder / "global_accel_points.txt", out / "data" / f"accel_points_{folder}.txt")
    shutil.copy(RUN / "params_used.json", out / "data" / "run_parameters.json")
    shutil.copy(REPO / "sparc" / "mond_upsilon.txt", out / "data" / "mond_upsilon.txt")
    (out / "data.js").write_text(f"const RUNS = {json.dumps(runs)};\nconst GALAXIES = {json.dumps(galaxies)};\n")

    torn_front_page(out / "darkmass.pdf", out / "images" / "paper.webp")
    jobs = image_jobs(names, out)
    with ProcessPoolExecutor() as pool:
        size = sum(pool.map(shrink, jobs, chunksize=20))
    print(f"{len(names)} galaxies, {len(jobs)} images, {size / 1e6:.0f} MB, in {out}")
    for run in runs:
        print(run)


if __name__ == "__main__":
    main()
