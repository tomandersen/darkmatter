"""Builds MassModels_NGC1560_SigmaGas.mrt, NGC 1560 in the format of sparc/MassModels_Lelli2016_SigmaGas.mrt, from the values
digitize_gentile2010.py read off Gentile et al. 2010 (gentile2010_digitized.txt).

One row per rotation curve point (63, from 0.25 to 9.53 kpc), D = 3.45 Mpc (the paper's adopted TRGB distance).
  Vobs, e_Vobs: the Fig. 10 points. e_Vobs is half the error bar (they are symmetric), floored at the paper's 2 km/s minimum
  Vgas: the Fig. 10 gas curve x sqrt(1.33). The paper says its gas curve is HI x 1.33, but the plotted curve matches Fig. 4's
        Sigma_HI with no helium (V^2 ratio 1.33 +- 0.03 from 2 to 9.5 kpc), and Fig. 4 is HI only (its label and Sec. 3), so
        the helium is put back here, as in SPARC. Inside 0.43 kpc the gas curve is below zero and not drawn: there Vgas is
        from the Fig. 4 profile x 1.33 (thin disk), signed like SPARC (Vgas |Vgas| = V^2)
  Vdisk: the Fig. 10 stellar curve (I band, M/L_I = 2.3 of the Burkert fit), rescaled by VDISK_SCALE below
  Vbul, SBbul: 0, NGC 1560 has no bulge
  SBdisk: the Vdisk column turned back into a surface density (thin disk, M/L = 1), with the solver calc_gas_checkit.py uses
  Sigma_gas: Fig. 4, the mean of the northern and southern halves, as hydrogen atoms / cm^2 (no helium, like the SPARC column)

  ../.venv/bin/python make_mrt.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sparc"))
from calc_gas_checkit import build_gravity_matrix, fit_galaxy_surface_density, MILLIONS_SOLAR_MASS_PER_KPC_2_TO_PROTONS_PER_CM_2  # noqa: E402

DIGITIZED = HERE / "gentile2010_digitized.txt"
OUTPUT = HERE / "MassModels_NGC1560_SigmaGas.mrt"

GALAXY = "NGC1560"
DISTANCE_MPC = 3.45
HE_FACTOR = 1.33
MIN_ERROR = 2.0  # km/s, Gentile et al. Sec. 4
ML_I_PLOTTED = 2.3  # the stellar curve in Fig. 10 is at the Burkert fit's M/L_I
ML_I_POPSYNTH = 1.43  # Bell & de Jong (2001) from V - I, Gentile et al. Sec. 5.1
UPSILON_DEFAULT = 0.5  # what sparc_dm_bruteCGM.py multiplies Vdisk^2 by, unless told otherwise
# Vdisk is scaled so the default Upsilon = 0.5 gives the population-synthesis stars, M/L_I = 1.43. The other choices:
#   1 / sqrt(UPSILON_DEFAULT)  -> Upsilon = 0.5 gives the plotted (Burkert fit, M/L_I = 2.3) stars
#   1 / sqrt(ML_I_PLOTTED)     -> Vdisk at M/L_I = 1
VDISK_SCALE = np.sqrt(ML_I_POPSYNTH / ML_I_PLOTTED / UPSILON_DEFAULT)


def section(name):
    rows, on = [], False
    for line in open(DIGITIZED):
        if line.startswith("# ["):
            on = line.startswith(f"# [{name}]")
            continue
        if on and not line.startswith("#"):
            rows.append([float(v) for v in line.split()])
    return np.array(rows)


def line_at(r, r_line, v_line, fit_span=0.15):
    """The line at r. Past either end of where it is drawn, carried straight on from its last fit_span kpc."""
    ok = ~np.isnan(v_line)
    rl, vl = r_line[ok], v_line[ok]
    if rl[0] <= r <= rl[-1]:
        return float(np.interp(r, rl, vl))
    near = rl <= rl[0] + fit_span if r < rl[0] else rl >= rl[-1] - fit_span
    slope, icpt = np.polyfit(rl[near], vl[near], 1)
    return float(slope * r + icpt)


def main():
    rc = section("rotation_curve")
    lines = section("mass_model_lines")
    sigma = section("sigma_HI")

    R, V = rc[:, 0], rc[:, 1]
    halves = rc[:, 2:4]
    caps = rc[:, 4:6].astype(bool)
    e_v = np.array([h[c].mean() if c.any() else h.max() for h, c in zip(halves, caps)])
    e_v = np.maximum(e_v, MIN_ERROR)

    r_line, v_gas_line, v_star_line = lines[:, 0], lines[:, 1], lines[:, 2]

    # Fig. 4: mean of the two halves, HI only, Msun/pc^2
    r_sig = np.clip(sigma[:, 0], 0, None)
    sig_hi = (sigma[:, 1] + sigma[:, 2]) / 2
    sig_hi_at_r = np.interp(R, r_sig, sig_hi)

    # gas from the Fig. 4 profile with helium, thin disk, for where the plotted gas curve is off the bottom of the plot
    r_grid = r_sig.copy()
    r_grid[0] = 0.02
    g = build_gravity_matrix(r_grid) @ (sig_hi * HE_FACTOR)
    v_gas_profile = np.sign(g) * np.sqrt(np.abs(g))
    gas_start = r_line[~np.isnan(v_gas_line)][0]

    v_gas = np.array([line_at(r, r_line, v_gas_line) * np.sqrt(HE_FACTOR) if r >= gas_start
                      else np.interp(r, r_grid, v_gas_profile) for r in R])
    v_disk = np.array([line_at(r, r_line, v_star_line) for r in R]) * VDISK_SCALE
    print(f"gas curve drawn from {gas_start:.2f} kpc; stellar curve from {r_line[~np.isnan(v_star_line)][0]:.2f} to "
          f"{r_line[~np.isnan(v_star_line)][-1]:.2f} kpc; last point at {R[-1]:.2f} kpc")

    # SBdisk: surface density (Msun/pc^2 at M/L = 1, i.e. Lsun/pc^2) whose thin disk gives Vdisk
    sb_disk = fit_galaxy_surface_density(R, v_disk)
    g = build_gravity_matrix(R) @ sb_disk
    worst = np.max(np.abs(np.sign(g) * np.sqrt(np.abs(g)) - v_disk))
    print(f"SBdisk inversion: worst Vdisk mismatch {worst:.2f} km/s")

    n_h = sig_hi_at_r * MILLIONS_SOLAR_MASS_PER_KPC_2_TO_PROTONS_PER_CM_2

    with open(OUTPUT, "w") as f:
        f.write(HEADER.format(scale=VDISK_SCALE, popsynth=ML_I_POPSYNTH, plotted=ML_I_PLOTTED, ups=UPSILON_DEFAULT))
        # Sigma_gas sits at bytes 79-88 in the SPARC file (one more than its header says), so the same here
        for i in range(len(R)):
            f.write(f"{GALAXY:<11s} {DISTANCE_MPC:6.2f} {R[i]:6.2f} {V[i]:6.2f} {e_v[i]:5.2f} {v_gas[i]:6.2f} {v_disk[i]:6.2f} "
                    f"{0.0:6.2f} {sb_disk[i]:7.2f} {0.0:8.2f}  {n_h[i]:10.3e}\n")
    print(f"Wrote {OUTPUT.name}: {len(R)} rows")


HEADER = """Title: NGC 1560 mass model, digitized from Gentile, Baes, Famaey & Van Acoleyen 2010, MNRAS 406, 2493
       (arXiv:1004.3421), Figs. 4 and 10, in the format of SPARC (Lelli, McGaugh & Schombert 2016)
Authors: digitized with NGC1560/digitize_gentile2010.py and NGC1560/make_mrt.py
Table: Mass Models
================================================================================
Byte-by-byte Description of file: MassModels_NGC1560_SigmaGas.mrt
--------------------------------------------------------------------------------
   Bytes Format Units        Label   Explanations
--------------------------------------------------------------------------------
   1- 11 A11    ---          ID      Galaxy identifier
  13- 18 F6.2   Mpc          D       Assumed distance (1)
  20- 25 F6.2   kpc          R       Galactocentric radius
  27- 32 F6.2   km/s         Vobs    Observed circular velocity
  34- 38 F5.2   km/s       e_Vobs    Uncertainty in Vobs (2)
  40- 45 F6.2   km/s         Vgas    Gas velocity contribution (3)
  47- 52 F6.2   km/s         Vdisk   Disk velocity contribution (4)
  54- 59 F6.2   km/s         Vbul    Bulge velocity contribution (no bulge)
  61- 67 F7.2   solLum/pc2   SBdisk  Disk surface brightness (5)
  69- 76 F8.2   solLum/pc2   SBbul   Bulge surface brightness (no bulge)
  78- 87 E10.3  part/cm2 Sigma_gas Calculated HI particle density (6)
--------------------------------------------------------------------------------
Note (1): TRGB distance of Karachentsev et al. (2003), adopted by Gentile et al.
Note (2): Half the error bar of Fig. 10: the difference between the approaching
  and receding sides, with a minimum of 2 km/s.
Note (3): The Fig. 10 gas curve x sqrt(1.33), so it includes helium, as in SPARC.
  The plotted curve matches the HI-only Fig. 4 profile without the 1.33 the
  text says was applied. Inside 0.44 kpc (curve below zero, not plotted) it is
  from the Fig. 4 profile x 1.33, thin disk, signed: Vgas|Vgas| = Vgas^2.
Note (4): The Fig. 10 stellar disk is I band at M/L_I = {plotted} (Burkert fit). Here it is
  scaled by {scale:.4f}, so Upsilon = {ups} gives the population-synthesis
  M/L_I = {popsynth} (Bell & de Jong 2001, Gentile et al. Sec. 5.1). Not [3.6].
Note (5): Not measured. The surface density (M/L = 1) whose thin disk gives Vdisk.
Note (6): Hydrogen atoms per cm^2, no helium: Fig. 4, the mean of the northern and
  southern halves, x 1.249e20 (cm^-2 per Msun/pc^2).
--------------------------------------------------------------------------------
"""

if __name__ == "__main__":
    main()
