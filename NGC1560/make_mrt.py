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

Also writes NGC1560_properties.mrt, one row in the format of SPARC's Table 1, for sparc_dm_bruteCGM.py, which reads L[3.6],
Rdisk and MHI from it.

Both files also hold the galaxy at the other distances in OTHER_DISTANCES, each as a galaxy of its own (e.g. NGC1560-2.94),
scaled from the 3.45 Mpc values: radii as D, Vgas and Vdisk as sqrt(D), L[3.6] and MHI as D^2. Vobs, e_Vobs, SBdisk,
Sigma_gas and Vflat do not depend on distance.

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
PROPERTIES_OUTPUT = HERE / "NGC1560_properties.mrt"  # one row in the format of sparc/SPARC_Lelli2016c.mrt.txt

GALAXY = "NGC1560"
DISTANCE_MPC = 3.45
DISTANCE_ERROR_MPC = 0.36
# The same galaxy at other distances, each under its own name: (name, distance Mpc, error on it, SPARC distance method)
# 2.94 Mpc is the best-fit distance of Gentile et al.'s MOND fit (Sec. 6, Fig. 12). Method 0: not one of SPARC's
OTHER_DISTANCES = [("NGC1560-2.94", 2.94, 0.0, 0)]
HUBBLE_TYPE = 7  # Sd
INCLINATION_DEG, INCLINATION_ERROR_DEG = 82.0, 4.0  # Gentile et al. Sec. 4: 78 from the velocity field, 82 to match the HI map
QUALITY = 1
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


def versions():
    """(name, distance, error on it, distance method, distance / DISTANCE_MPC) for the galaxy and each of OTHER_DISTANCES."""
    return [(name, d, e_d, method, d / DISTANCE_MPC) for name, d, e_d, method in [(GALAXY, DISTANCE_MPC, DISTANCE_ERROR_MPC, 2)] + OTHER_DISTANCES]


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
        # Sigma_gas sits at bytes 79-88 in the SPARC file (one more than its header says), so the same here.
        # A 12 character name takes byte 12, the space before D, so the other columns stay where they are
        for name, d, _, _, s in versions():
            for i in range(len(R)):
                f.write(f"{name:<12s}{d:6.2f} {R[i] * s:6.2f} {V[i]:6.2f} {e_v[i]:5.2f} {v_gas[i] * np.sqrt(s):6.2f} "
                        f"{v_disk[i] * np.sqrt(s):6.2f} {0.0:6.2f} {sb_disk[i]:7.2f} {0.0:8.2f}  {n_h[i]:10.3e}\n")
    print(f"Wrote {OUTPUT.name}: {len(R)} rows for each of {', '.join(v[0] for v in versions())}")
    write_properties(R, V, sb_disk, r_sig, sig_hi)


def write_properties(R, V, sb_disk, r_sig, sig_hi):
    """NGC1560_properties.mrt. The model reads L36, Rdisk and MHI from it; the rest is for completeness."""
    # L[3.6]: the disk 'luminosity' at Upsilon = 1 that goes with the Vdisk column, so 0.5 L[3.6] is the stellar mass the model uses
    l36 = np.trapezoid(2 * np.pi * R * sb_disk, R) * 1e6 / 1e9  # Lsun/pc^2 kpc^2 -> 10^9 Lsun
    # Rdisk, central SBdisk: exponential fitted to the SBdisk column between 1 and 7 kpc
    fit = (R >= 1) & (R <= 7)
    slope, icpt = np.polyfit(R[fit], np.log(sb_disk[fit]), 1)
    r_disk, sb_disk0 = -1 / slope, np.exp(icpt)
    # MHI from Fig. 4 (to 10 kpc), RHI where it drops through 1 Msun/pc^2
    m_hi = np.trapezoid(2 * np.pi * r_sig * sig_hi, r_sig) * 1e6 / 1e9
    above = np.where(sig_hi >= 1)[0][-1]
    r_hi = np.interp(1.0, sig_hi[above:above + 2][::-1], r_sig[above:above + 2][::-1])
    # Vflat as in Lelli et al. 2016: the mean of the outer points that are within 5% of it, working in from the last three
    n = 3
    while n < len(V) and abs(V[-n - 1] - V[-n:].mean()) <= 0.05 * V[-n:].mean():
        n += 1
    v_flat, e_v_flat = V[-n:].mean(), V[-n:].std()
    print(f"Properties at {DISTANCE_MPC} Mpc: L[3.6] equivalent {l36:.3f}e9, Rdisk {r_disk:.2f} kpc, SBdisk0 {sb_disk0:.1f}, "
          f"MHI {m_hi:.3f}e9, RHI {r_hi:.2f} kpc, Vflat {v_flat:.1f} +- {e_v_flat:.1f} km/s from the last {n} points")

    with open(PROPERTIES_OUTPUT, "w") as f:
        f.write(PROPERTIES_HEADER)
        # the SPARC file's fields are each one wider than its header says, so they are separated by spaces; the same here.
        # A 12 character name takes one place from the Hubble type, so the other columns stay where they are
        for name, d, e_d, method, s in versions():
            prefix = f"{name:>11s}"
            f.write(f"{prefix}{HUBBLE_TYPE:{14 - len(prefix)}d}{d:7.2f}{e_d:6.2f}{method:3d}{INCLINATION_DEG:5.1f}{INCLINATION_ERROR_DEG:5.1f}"
                    f"{l36 * s**2:8.3f}{0.0:8.3f}{0.0:6.2f}{0.0:9.2f}{r_disk * s:6.2f}{sb_disk0:9.2f}{m_hi * s**2:8.3f}{r_hi * s:6.2f}"
                    f"{v_flat:6.1f}{e_v_flat:6.1f}{QUALITY:4d}{'Ge10':>15s}\n")
    print(f"Wrote {PROPERTIES_OUTPUT.name}")


HEADER = """Title: NGC 1560 mass model, digitized from Gentile, Baes, Famaey & Van Acoleyen 2010, MNRAS 406, 2493
       (arXiv:1004.3421), Figs. 4 and 10, in the format of SPARC (Lelli, McGaugh & Schombert 2016)
Authors: digitized with NGC1560/digitize_gentile2010.py and NGC1560/make_mrt.py
Table: Mass Models
================================================================================
Byte-by-byte Description of file: MassModels_NGC1560_SigmaGas.mrt
--------------------------------------------------------------------------------
   Bytes Format Units        Label   Explanations
--------------------------------------------------------------------------------
   1- 11 A11    ---          ID      Galaxy identifier (1)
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
Note (1): NGC1560 is at the TRGB distance of Karachentsev et al. (2003), adopted
  by Gentile et al. NGC1560-2.94 is the same galaxy at 2.94 Mpc, the best-fit
  distance of their MOND fit (Sec. 6): R x 2.94/3.45, Vgas and Vdisk
  x sqrt(2.94/3.45); Vobs, e_Vobs, SBdisk and Sigma_gas do not depend on distance.
  Its 12 character name takes byte 12.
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

PROPERTIES_HEADER = """Title: NGC 1560 galaxy properties, in the format of SPARC Table 1 (Lelli, McGaugh & Schombert 2016)
Authors: NGC1560/make_mrt.py, from Gentile et al. 2010 (MNRAS 406, 2493) and MassModels_NGC1560_SigmaGas.mrt
Table: Galaxy Sample
================================================================================
Byte-by-byte Description of file: NGC1560_properties.mrt
--------------------------------------------------------------------------------
   Bytes Format Units         Label   Explanations
--------------------------------------------------------------------------------
   1- 11 A11    ---           Galaxy  Galaxy Name (6)
  12- 13 I2     ---           T       Hubble Type (7 = Sd)
  14- 19 F6.2   Mpc           D       Distance (6)
  20- 24 F5.2   Mpc         e_D       Mean error on D
  25- 26 I2     ---         f_D       Distance Method (2 = TRGB, 0 = MOND fit)
  27- 30 F4.1   deg           Inc     Inclination (1)
  31- 34 F4.1   deg         e_Inc     Mean error on Inc
  35- 41 F7.3   10+9solLum    L[3.6]  Total Luminosity at [3.6] (2)
  42- 48 F7.3   10+9solLum  e_L[3.6]  Mean error on L[3.6] (not known)
  49- 53 F5.2   kpc           Reff    Effective Radius at [3.6] (not known)
  54- 61 F8.2   solLum/pc2    SBeff   Effective Surface Brightness at [3.6] (not known)
  62- 66 F5.2   kpc           Rdisk   Disk Scale Length (3)
  67- 74 F8.2   solLum/pc2    SBdisk  Disk Central Surface Brightness (3)
  75- 81 F7.3   10+9solMass   MHI     Total HI mass (4)
  82- 86 F5.2   kpc           RHI     HI radius at 1 Msun/pc2 (4)
  87- 91 F5.1   km/s          Vflat   Asymptotically Flat Rotation Velocity (5)
  92- 96 F5.1   km/s        e_Vflat   Mean error on Vflat (5)
  97- 99 I3     ---           Q       Quality Flag (1 = High)
 100-113 A14    ---           Ref.    Ge10 = Gentile, G. et al. 2010, MNRAS, 406, 2493
--------------------------------------------------------------------------------
Note (1): 78 deg from the velocity field, 82 deg to match the total HI map
  (Gentile et al. Sec. 4).
Note (2): Not measured at [3.6]. The disk luminosity at Upsilon = 1 that goes
  with the Vdisk column of MassModels_NGC1560_SigmaGas.mrt (the integral of its
  SBdisk column), so Upsilon = 0.5 gives the stellar mass at M/L_I = 1.43.
Note (3): Exponential fitted to the SBdisk column between 1 and 7 kpc.
Note (4): From Gentile et al. Fig. 4, the mean of the two halves, out to 10 kpc.
  Their HI flux (294.6 Jy km/s) gives 0.826e9 Msun at 3.45 Mpc.
Note (5): Mean of the outer points within 5% of it, as in Lelli et al. 2016.
Note (6): NGC1560-2.94 is the same galaxy at 2.94 Mpc, the best-fit distance of
  Gentile et al.'s MOND fit (Sec. 6). Scaled from NGC1560: Rdisk and RHI x
  2.94/3.45, L[3.6] and MHI x (2.94/3.45)^2. Its 12 character name takes one
  place from the Hubble type.
--------------------------------------------------------------------------------
"""

if __name__ == "__main__":
    main()
