"""How far from spherical is the gravity of a galaxy: the add gas fit against LCDM (NFW) halos. For stellar streams.

Two measures:
  q_Phi  axis ratio of the equipotentials: the height z on the axis where the potential equals that at radius r in the disk
         plane, over r. 1 is spherical. Streams feel the potential, so this is the one to compare with stream fits. Some papers
         quote the axis ratio of the density, c/a, instead, which is further from 1 for the same halo. Check before comparing.
  tilt   angle between the acceleration and the direction to the centre, positive toward the disk plane. 0 is spherical.

The densities are the same as in sparc_dm_bruteCGM.py, with the parameters and core densities of the current run_tag. The
field is solved by multipole expansion, on and off the plane, not by summing blobs. The NFW halos are fitted here to the
observed rotation curve, with Lelli's stars and gas and no added gas: spherical, and with a density axis ratio of LCDM_AXIS_RATIO.

What is assumed about the parts the rotation curve does not fix:
  The observed gas disk ends at 1.1 R_max, as in the model, so the rise of q_Phi to 1 past R_max is partly that edge.
  The added gas goes out to R200, from the added gas table.
  Stars: an exponential disk with the SPARC R_d and the gas scale height, and a spherical bulge from Vbul.

  .venv/bin/python sparc/halo_shape.py [galaxy ...]      default NGC5907, which has a well known stellar stream
Writes halo_shape/<galaxy>.png and <galaxy>.txt to the run folder.
"""
import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.special import eval_legendre

from added_gas_table import load_core_densities, read_table
from cgm_integral import dm_density_term
from paper_params import PAPER_PARAMS, core_densities_file, model_args, output_dir, run_dir
from plots import load_run, plt
from sparc_data import (G_KPC, GRAPH_DPI, LELLI_HE_FACTOR, LELLI_UPSILON_BULGE, LELLI_UPSILON_DISK, load_properties,
                        load_rotation_curves)

CASE = "cgm"
DEFAULT_GALAXIES = ("NGC5907",)
LCDM_AXIS_RATIO = 0.8  # c/a of the density at Milky Way mass with baryons, NIHAO (Butsky et al. 2016, arXiv:1503.04814)
TABLE_RADII = (10, 15, 20, 30, 40, 50, 75, 100, 150, 200)  # kpc
TABLE_THETA = np.arange(5, 90, 5)  # degrees from the pole, for the largest tilt
PLOT_RADII = (8, 200)  # kpc

KPC_TO_M = 3.086e19
M_SUN = 1.98847e30
M_P = 1.67262e-27
C_SI = 2.9979e8
PER_CC_TO_M3 = 100.0 ** 3
TO_MSUN_KPC3 = KPC_TO_M ** 3 / M_SUN  # from kg/m^3
GRID_SCALE_FACTOR = 1.1  # the model's grid, and its observed gas, end at this times R_max

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TILT_COLORS = LinearSegmentedColormap.from_list("tilt", ["#ffffff", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])

# ---------------------------------------------------------
# GRAVITY OF AN AXISYMMETRIC DENSITY, symmetric about the plane
# ---------------------------------------------------------

DEGREES = np.arange(0, 241, 2)  # even multipoles. Thin disks need many
R_KPC = np.geomspace(0.05, 1500, 900)
LOG_R = np.log(R_KPC)


def _mu_nodes():
    """Gauss-Legendre nodes and weights in mu = cos(theta) from 0 to 1, packed near the plane. Too few alias the high multipoles."""
    edges = [0, .001, .002, .004, .008, .015, .03, .06, .12, .25, .5, .75, 1]
    x, w = np.polynomial.legendre.leggauss(48)
    nodes = [((b - a) / 2 * x + (a + b) / 2, (b - a) / 2 * w) for a, b in zip(edges, edges[1:])]
    return tuple(np.concatenate(parts) for parts in zip(*nodes))


MU, MU_WEIGHTS = _mu_nodes()
LEGENDRE = np.array([eval_legendre(l, MU) for l in DEGREES])
R_CYL = R_KPC[:, None] * np.sqrt(1 - MU ** 2)
Z_CYL = R_KPC[:, None] * MU


class Field:
    """Potential multipoles [km^2/s^2] and their radial derivatives on R_KPC. Fields add."""

    def __init__(self, phi, dphi_dr):
        self.phi, self.dphi_dr = phi, dphi_dr

    @classmethod
    def from_density(cls, rho):
        """rho in Msun/kpc^3 on (R_CYL, Z_CYL)."""
        source = (rho * MU_WEIGHTS) @ LEGENDRE.T * (2 * DEGREES + 1) * R_KPC[:, None] ** 2
        inner, outer = np.zeros_like(source), np.zeros_like(source)
        inner[0] = source[0] / (DEGREES + 3)
        # step by step in radius, as r^l overflows at high l
        for i in range(1, len(R_KPC)):
            step, ratio = LOG_R[i] - LOG_R[i - 1], (R_KPC[i - 1] / R_KPC[i]) ** (DEGREES + 1)
            inner[i] = ratio * inner[i - 1] + 0.5 * step * (source[i] + ratio * source[i - 1])
        for i in range(len(R_KPC) - 2, -1, -1):
            step, ratio = LOG_R[i + 1] - LOG_R[i], (R_KPC[i] / R_KPC[i + 1]) ** DEGREES
            outer[i] = ratio * outer[i + 1] + 0.5 * step * (source[i] + ratio * source[i + 1])
        factor = -4 * np.pi * G_KPC / (2 * DEGREES + 1)
        return cls(factor * (inner + outer), factor * (DEGREES * outer - (DEGREES + 1) * inner) / R_KPC[:, None])

    @classmethod
    def from_enclosed_mass(cls, mass):
        """A spherical mass, in Msun inside each R_KPC."""
        phi, dphi_dr = np.zeros((2, len(R_KPC), len(DEGREES)))
        dphi_dr[:, 0] = G_KPC * mass / R_KPC ** 2
        gained = cumulative_trapezoid(dphi_dr[:, 0], R_KPC, initial=0)
        phi[:, 0] = gained - gained[-1] - G_KPC * mass[-1] / R_KPC[-1]
        return cls(phi, dphi_dr)

    def __add__(self, other):
        return Field(self.phi + other.phi, self.dphi_dr + other.dphi_dr)

    def potential(self, mu):
        return self.phi @ eval_legendre(DEGREES, mu)

    def inward(self, mu):
        """Acceleration toward the centre, (km/s)^2/kpc."""
        return self.dphi_dr @ eval_legendre(DEGREES, mu)

    def toward_plane(self, mu):
        """Acceleration at right angles to that, toward the disk plane. Not for mu = 1."""
        slope = np.zeros(len(DEGREES))
        high = DEGREES[1:]
        slope[1:] = high * (mu * eval_legendre(high, mu) - eval_legendre(high - 1, mu)) / (mu ** 2 - 1)
        return self.phi @ slope * np.sqrt(1 - mu ** 2) / R_KPC

    def v_squared(self, r_kpc):
        """Circular velocity squared in the plane."""
        return np.interp(r_kpc, R_KPC, self.inward(0.0) * R_KPC)

    def q_phi(self):
        on_axis = self.potential(1.0)  # rises with radius
        return np.interp(self.potential(0.0), on_axis, R_KPC) / R_KPC

    def tilt(self, theta_deg):
        mu = np.cos(np.radians(theta_deg))
        return np.degrees(np.arctan2(self.toward_plane(mu), self.inward(mu)))


def mass_inside(rho, r_kpc):
    return np.interp(r_kpc, R_KPC, 4 * np.pi * cumulative_trapezoid((rho @ MU_WEIGHTS) * R_KPC ** 3, LOG_R, initial=0))


# ---------------------------------------------------------
# THE GALAXY
# ---------------------------------------------------------

class Galaxy:
    def __init__(self, name, n0_core, r200):
        """n0_core in particles per cc, r200 in kpc: how far the added gas goes."""
        self.name = name
        self.properties = load_properties()[name]
        self.curve = load_rotation_curves([name])[name]
        self.r_max = self.curve["R"][-1]
        self.scale_height = 0.196 * self.properties["Rd"] ** 0.633  # as the model

        args = model_args(CASE)
        r_core = 2.0 * ((self.properties["L36"] + self.properties["MHI"]) / 100) ** (1 / 3)
        r_squared = R_KPC[:, None] ** 2
        observed = self._observed_gas()
        added = (n0_core * (1 + r_squared / (r_core * args["r_core_factor_gas"]) ** 2) ** -args["add_core_gas_beta"]
                 + args["add_real_cgm_central_density"]
                 * (1 + r_squared / (r_core * args["r_core_factor_cgm"]) ** 2) ** (-1.5 * args["cgm_beta"])) * PER_CC_TO_M3
        added = np.where(r_squared < r200 ** 2, added, 0.0)

        self.dark_density = (PAPER_PARAMS["power_w"] / C_SI ** 3 * TO_MSUN_KPC3
                             * dm_density_term(observed + added, args["dm_cutoff_density"] * PER_CC_TO_M3))
        gas_density = (observed * LELLI_HE_FACTOR + added * PAPER_PARAMS["added_gas_mass_per_particle"]) * M_P * TO_MSUN_KPC3

        self.dark = Field.from_density(self.dark_density)
        self.stars = self._stars()
        self.observed_gas = Field.from_density(observed * LELLI_HE_FACTOR * M_P * TO_MSUN_KPC3)
        self.total = self.dark + self.stars + Field.from_density(gas_density)

    def _observed_gas(self):
        """Particles per m^3: the Sigma_gas column with the model's exponential layer and its extra point past R_max."""
        sigma = self.curve["Sigma_gas"]
        r_points = np.append(self.curve["R"], self.r_max * (1 + GRID_SCALE_FACTOR) / 2)
        column = np.interp(R_CYL, r_points, np.append(sigma, sigma[-1] / GRID_SCALE_FACTOR)) * 100 ** 2  # per m^2
        density = column / (2 * self.scale_height * KPC_TO_M) * np.exp(-Z_CYL / self.scale_height)
        return np.where(R_KPC[:, None] < GRID_SCALE_FACTOR * self.r_max, density, 0.0)

    def _stars(self):
        radius = np.append(0, self.curve["R"])
        bulge = np.append(0, self.curve["Vbul"] ** 2 * self.curve["R"]) / G_KPC  # luminosity inside each point
        bulge_luminosity = min(bulge[-1], self.properties["L36"] * 1e9)
        disk_mass = LELLI_UPSILON_DISK * (self.properties["L36"] * 1e9 - bulge_luminosity)
        r_d = self.properties["Rd"]
        disk = disk_mass / (4 * np.pi * r_d ** 2 * self.scale_height) * np.exp(-R_CYL / r_d - Z_CYL / self.scale_height)
        return Field.from_density(disk) + Field.from_enclosed_mass(LELLI_UPSILON_BULGE * np.interp(R_KPC, radius, bulge))

    def fit_nfw(self, axis_ratio):
        """(halo field, scale radius kpc, mean |Vobs - V| km/s) of the NFW halo that fits Vobs best, with Lelli's stars and gas."""
        c = self.curve
        v2_baryons = LELLI_UPSILON_DISK * c["Vdisk"] ** 2 + LELLI_UPSILON_BULGE * c["Vbul"] ** 2 + c["Vgas"] * np.abs(c["Vgas"])
        error = np.hypot(c["eVobs"], 5.0)  # km/s, so a few tiny error bars don't decide the fit

        def halo(log_rs, log_rho):
            m = np.sqrt(R_CYL ** 2 + (Z_CYL / axis_ratio) ** 2)
            x = m / 10 ** log_rs
            return Field.from_density(10 ** log_rho / (x * (1 + x) ** 2) * np.exp(-(m / 600) ** 4))  # the cut keeps the mass finite

        def residuals(params):
            v2 = v2_baryons + halo(*params).v_squared(c["R"])
            return (np.sqrt(np.clip(v2, 0, None)) - c["Vobs"]) / error

        fit = least_squares(residuals, [1.3, 7.0], bounds=([0.3, 4.0], [2.3, 10.0]))
        return halo(*fit.x), 10 ** fit.x[0], np.mean(np.abs(residuals(fit.x) * error))


# ---------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------

def check_against_model(galaxy):
    """One line comparing the dark matter here with the blob model's saved run, in the plane where both exist."""
    try:
        saved = load_run(output_dir(f"core_file_{CASE}")).galaxies[galaxy.name]
    except (FileNotFoundError, KeyError):
        return "No saved model run to check against"
    v_here = np.sqrt(galaxy.dark.v_squared(galaxy.curve["R"]))
    v_model = np.interp(galaxy.curve["R"], saved["R_grid_kpc"], saved["V_dm_grid_kms"])
    difference = np.abs(v_here - v_model)
    return (f"Dark matter velocity against the saved model run: mean difference {difference.mean():.1f} km/s, "
            f"largest {difference.max():.1f} km/s at {galaxy.curve['R'][difference.argmax()]:.1f} kpc")


def report(galaxy, totals, halos, notes):
    def at(values, r):
        return np.interp(r, R_KPC, values)

    largest_tilt = {name: np.max([field.tilt(theta) for theta in TABLE_THETA], axis=0) for name, field in totals.items()}
    lines = [f"{galaxy.name}: shape of the gravity. R_max = {galaxy.r_max:.1f} kpc", *notes, "",
             "q_Phi: axis ratio of the equipotentials, 1 is spherical. tilt: largest angle (deg) between the acceleration and the",
             f"direction to the centre, for theta {TABLE_THETA[0]} to {TABLE_THETA[-1]} deg from the pole. 'halo' is the dark matter alone.",
             "Columns: " + ", ".join(f"{i + 1} = {name}" for i, name in enumerate(totals)), ""]
    numbers = "".join(f"{i + 1:>7}" for i in range(len(totals)))
    lines.append(f"{'':>7} |{'q_Phi, total':^21} |{'q_Phi, halo':^21} |{'tilt, total':^21}")
    lines.append(f"{'r (kpc)':>7} |{numbers} |{numbers} |{numbers}")
    for r in TABLE_RADII:
        columns = ["".join(f"{at(field.q_phi(), r):7.2f}" for field in group.values()) for group in (totals, halos)]
        columns.append("".join(f"{at(tilt, r):7.1f}" for tilt in largest_tilt.values()))
        lines.append(f"{r:>7} |" + " |".join(columns))
    return "\n".join(lines) + "\n"


def figure(galaxy, totals):
    fig, (ax_q, *ax_tilts) = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    shown = (R_KPC > PLOT_RADII[0]) & (R_KPC < PLOT_RADII[1])
    ticks = [10, 20, 50, 100, 200]

    for (name, field), (color, dashes) in zip(totals.items(), ((BLUE, "-"), (AQUA, "--"), (ORANGE, "-"))):
        ax_q.plot(R_KPC[shown], field.q_phi()[shown], color=color, linestyle=dashes, linewidth=2, label=name)
    ax_q.set(ylim=(0.5, 1.02), ylabel=r"Potential axis ratio $q_\Phi$", title="Flattening of the total potential")
    ax_q.grid(color="#eeeeee")
    ax_q.legend(frameon=False, loc="lower right", fontsize="small")

    theta = np.linspace(1, 89, 89)
    names = list(totals)
    for ax, name in zip(ax_tilts, (names[0], names[2])):
        tilt = np.array([totals[name].tilt(t)[shown] for t in theta])
        mesh = ax.pcolormesh(R_KPC[shown], theta, tilt, cmap=TILT_COLORS, vmin=0, vmax=20, shading="gouraud", rasterized=True)
        contours = ax.contour(R_KPC[shown], theta, tilt, [2, 4, 8, 12, 16], colors="#191919", linewidths=0.6)
        ax.clabel(contours, fmt="%d°", fontsize=8)
        ax.set(ylim=(89, 1), ylabel=r"$\theta$ from the pole (deg)", title=name)
    fig.colorbar(mesh, ax=ax_tilts, label="Tilt of acceleration toward the disk plane (deg)", extend="max")

    for ax in (ax_q, *ax_tilts):
        ax.set(xscale="log", xlim=PLOT_RADII, xlabel="Radius (kpc)")
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.axvline(galaxy.r_max, color="#666666", linewidth=1, linestyle=":")
    ax_q.annotate(r"$R_\mathrm{max}$", (galaxy.r_max, 1.0), xytext=(-4, 0), textcoords="offset points", ha="right", va="center")
    fig.suptitle(f"{galaxy.name}: how far from spherical is the gravity?", fontweight="bold")
    return fig


def run_galaxy(name):
    table = read_table(f"{output_dir(f'added_gas_{CASE}')}/added_gas_table.txt")
    densities = load_core_densities(core_densities_file(CASE))
    if name not in table["Galaxy"] or name not in densities:
        raise SystemExit(f"{name} is not in run {PAPER_PARAMS['run_tag']}")
    row = {column: values[table["Galaxy"] == name][0] for column, values in table.items()}
    galaxy = Galaxy(name, densities[name], row["R200"])

    v_total = np.sqrt(np.clip(galaxy.total.v_squared(galaxy.curve["R"]), 0, None))
    notes = [check_against_model(galaxy),
             f"Dark mass inside R_max: {mass_inside(galaxy.dark_density, galaxy.r_max) / 1e9:.1f}, added gas table {row['DM_Rmax']:.1f} (1e9 Msun)",
             f"Mean |Vobs - V|: add gas fit {np.mean(np.abs(v_total - galaxy.curve['Vobs'])):.1f} km/s (stars here are a plain exponential disk)"]
    totals, halos = {"Add gas fit": galaxy.total}, {"Add gas fit": galaxy.dark}
    for axis_ratio, label in ((1.0, "ΛCDM, spherical NFW"), (LCDM_AXIS_RATIO, f"ΛCDM, NFW with c/a = {LCDM_AXIS_RATIO}")):
        halo, scale_radius, mean_error = galaxy.fit_nfw(axis_ratio)
        halos[label], totals[label] = halo, halo + galaxy.stars + galaxy.observed_gas
        notes.append(f"{label}: scale radius {scale_radius:.1f} kpc, mean |Vobs - V| {mean_error:.1f} km/s")

    folder = run_dir() / "halo_shape"
    folder.mkdir(exist_ok=True)
    text = report(galaxy, totals, halos, notes)
    print(text)
    (folder / f"{name}.txt").write_text(text)
    fig = figure(galaxy, totals)
    fig.savefig(folder / f"{name}.png", dpi=GRAPH_DPI)
    plt.close(fig)
    print(f"Wrote {folder / name}.png and .txt")


def main():
    for name in sys.argv[1:] or DEFAULT_GALAXIES:
        run_galaxy(name)


if __name__ == "__main__":
    main()
