"""The region of the cosmologies that test the default accuracy.

mcmc_settings.py and plot_mcmc_settings.py import this file. It defines a
Gaussian posterior of the five parameters As_1e9, ns, H0, omegab and omegam:
the forecast of LSST Y1 (fisher_lsst_y1.txt) times priors from Planck, 5
times wider than the errors of Planck, and from big-bang nucleosynthesis
(BBN).

It also draws the cosmologies: from the 95% region of the posterior, and
broad ones from the range of the priors of the LSST Y1 analysis, with
Omega_b h^2 from the prior of BBN. It needs NumPy only. README.md explains
the region (section The cosmologies).
"""

import os

import numpy as np

FOLDER = os.path.dirname(os.path.abspath(__file__))  # tests/settings

NAMES = ("As_1e9", "ns", "H0", "omegab", "omegam")  # the order of every array

# The priors that multiply the forecast, as (center, standard deviation).
#   - Planck 2018 (arXiv:1807.06209, Table 2, TT,TE,EE+lowE+lensing):
#     ln(10^10 A_s) = 3.044 +- 0.014 and n_s = 0.9649 +- 0.0042. Each
#     standard deviation is multiplied by 5, so the priors only remove
#     values that Planck excludes by far.
#   - BBN (arXiv:2401.15054): Omega_b h^2 = 0.02218 +- 0.00055.
# The center of 10^9 A_s is exp(3.044)/10 = 2.10. Its standard deviation is
# 10^9 A_s times that of ln(10^10 A_s), to first order.
PLANCK_WIDENING = 5.0  # factor of the standard deviations of Planck
PRIOR_AS_1E9 = (np.exp(3.044)/10.0, PLANCK_WIDENING*0.014*np.exp(3.044)/10.0)
PRIOR_NS = (0.9649, PLANCK_WIDENING*0.0042)  # n_s
PRIOR_OMBH2 = (0.02218, 0.00055)  # Omega_b h^2, h = H0/(100 km/s/Mpc)

# The 68% and 95% regions of a Gaussian of 5 variables: r^2, the squared
# distance from the center in standard deviations, lies below these
# quantiles of the chi-squared distribution with 5 degrees of freedom. The
# region called 68% holds 68.27%, the probability within one standard
# deviation of one Gaussian variable; plot_mcmc_settings.py draws the
# planes of two parameters at exactly 68% and 95%.
R2_68 = 5.8876   # the 68.27% quantile
R2_95 = 11.0705  # the 95% quantile

SEED = 137        # of the random numbers of the cosmologies
N_INSIDE_68 = 25  # cosmologies inside the 68% region
N_INSIDE_95 = 25  # between the 68% and the 95% region
N_SURFACE = 50    # on the surface of the 95% region
N_BROAD = 25      # from the range of the priors (draw_broad)
N_REGION = N_INSIDE_68 + N_INSIDE_95 + N_SURFACE
SIGMA8_BROAD = (0.6, 1.0)  # the broad cosmologies have sigma_8 in this range


def read_forecast():
    """Read the forecast of LSST Y1 from fisher_lsst_y1.txt.

    One row of the file for each parameter: its name, the center, the
    lower and the upper end of the prior of the analysis, and its row of
    the covariance. usecols skips the column of the names; np.loadtxt skips
    the lines that start with #.

    Returns:
      dictionary with the arrays center [5], lower [5], upper [5] and
      covariance [5, 5], in the order As_1e9, ns, H0, omegab, omegam.
    """
    rows = np.loadtxt(
        os.path.join(FOLDER, "fisher_lsst_y1.txt"),
        usecols=range(1, 9),
    )
    return {
        "center": rows[:, 0],
        "lower": rows[:, 1],
        "upper": rows[:, 2],
        "covariance": rows[:, 3:],
    }


def posterior(forecast):
    """Multiply the forecast by the priors of Planck and BBN.

    The logarithm of the product is -chi2/2 with

        chi2 = (x - x0)^T F (x - x0) + sum_i (g_i(x) - c_i)^2/s_i^2,

    where x are the five parameters, x0 and F the center and the Fisher
    matrix of the forecast, c_i and s_i the centers and the standard
    deviations of the priors, and g = (As_1e9, ns, Omega_b h^2) the
    quantities that the priors measure.

    Omega_b h^2 = omegab (H0/100)^2 is not linear in x. The loop therefore
    repeats a linear step (the method of Gauss and Newton): it replaces g
    by its tangent at x and moves x to the minimum of the chi2 of the
    tangent. With W = diag(1/s_i^2) and T the tangent dg/dx [3, 5], the
    step solves

        (F + T^T W T) dx = F (x0 - x) + T^T W (c - g).

    The loop makes 20 such steps. At the end, the inverse of the matrix
    F + T^T W T of the last step is the covariance.

    Arguments:
      forecast = the dictionary of read_forecast.

    Returns:
      tuple (center [5], covariance [5, 5]) of the Gaussian posterior.
    """
    priors = np.array([PRIOR_AS_1E9, PRIOR_NS, PRIOR_OMBH2])
    weights = np.diag(1.0/priors[:, 1]**2)
    fisher = np.linalg.inv(forecast["covariance"])
    x = forecast["center"].copy()
    for _ in range(20):
        h = x[2]/100.0
        g = np.array([x[0], x[1], x[3]*h**2])
        # The derivatives dg_i/dx_j [3, 5]. Only g_2 = omegab (H0/100)^2
        # depends on two parameters: H0 (column 2) and omegab (column 3).
        tangent = np.zeros((3, 5))
        tangent[0, 0] = 1.0
        tangent[1, 1] = 1.0
        tangent[2, 2] = 2.0*x[3]*h/100.0
        tangent[2, 3] = h**2
        matrix = fisher + tangent.T @ weights @ tangent
        slope = (fisher @ (forecast["center"] - x)
                 + tangent.T @ weights @ (priors[:, 0] - g))
        x = x + np.linalg.solve(matrix, slope)
    return x, np.linalg.inv(matrix)


def draw_region(center, covariance, forecast, rng):
    """Draw the N_REGION cosmologies of the 95% region.

    A vector u of 5 independent normal numbers and the Cholesky factor L of
    the covariance (covariance = L L^T) give the cosmology center + L u, at
    the squared distance r^2 = |u|^2. A draw counts if its r^2 lies in the
    range of its group. For the group on the surface, u is stretched to
    r^2 = R2_95. A draw outside the range of the priors is replaced by the
    next one.

    Arguments:
      center, covariance = the posterior.
      forecast           = the dictionary of read_forecast, for the range.
      rng                = the generator of random numbers.

    Returns:
      tuple (cosmologies [N_REGION, 5], r^2 [N_REGION]).
    """
    factor = np.linalg.cholesky(covariance)
    groups = (
        (N_INSIDE_68, 0.0, R2_68, False),
        (N_INSIDE_95, R2_68, R2_95, False),
        (N_SURFACE, 0.0, R2_95, True),
    )
    cosmologies = []
    distances = []
    for number, smallest, largest, on_surface in groups:
        found = 0
        while found < number:
            u = rng.standard_normal(5)
            r2 = np.sum(u**2)
            if on_surface:
                u *= np.sqrt(R2_95/r2)
                r2 = R2_95
            x = center + factor @ u
            in_group = smallest <= r2 <= largest
            in_range = np.all(forecast["lower"] <= x) and np.all(x <= forecast["upper"])
            if in_group and in_range:
                cosmologies.append(x)
                distances.append(r2)
                found += 1
    return np.array(cosmologies), np.array(distances)


def draw_broad(forecast, rng):
    """Draw one cosmology from the whole range of the priors.

    As_1e9, ns, H0 and omegam are uniform between lower and upper, and
    Omega_b h^2 follows the prior of BBN, a Gaussian. omegab is then
    Omega_b h^2/h^2, with h = H0/100 of the draw. A draw whose omegab lies
    outside its range is replaced by the next one. mcmc_settings.py keeps
    only broad cosmologies with sigma_8 in SIGMA8_BROAD.

    Arguments:
      forecast = the dictionary of read_forecast, for the range.
      rng      = the generator of random numbers.

    Returns:
      one cosmology [5], in the order of NAMES.
    """
    lower = forecast["lower"]
    upper = forecast["upper"]
    while True:
        x = lower + (upper - lower)*rng.random(5)
        ombh2 = PRIOR_OMBH2[0] + PRIOR_OMBH2[1]*rng.standard_normal()
        x[3] = ombh2/(x[2]/100.0)**2
        if lower[3] <= x[3] <= upper[3]:
            return x
