"""Draw the three figures of the choice of the default settings.

mcmc_settings.py chooses the settings and writes candidates.txt and
points.txt into the folder where it starts. This program reads the two files
in its own folder, tests/settings (region.FOLDER), and draws, in that
folder,

  mcmc_region.png    the planes of the five parameters: the 68% and 95%
                     contours of LSST Y1 alone and with the priors of
                     Planck and BBN, and the 100 cosmologies;
  mcmc_choice.png    the largest error and the time of each candidate of
                     p_mm;
  mcmc_accuracy.png  the largest error of p_mm with the chosen settings at
                     each cosmology.

README.md shows the three figures (section How the default accuracy was
chosen). The program reads the files of its own folder wherever it starts,
so it draws the results of mcmc_settings.py only if that program ran in
tests/settings. It needs NumPy and matplotlib only, no GPU and no CAMB:

    python plot_mcmc_settings.py
"""

import os

import matplotlib

# The backend Agg draws into files, without a window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# region.py lies next to this file, in the folder that Python puts first in
# sys.path when it runs the program.
import region

# The style of every figure: STIX fonts for the text and the mathematics.
# The three lines mathtext.rm, .it and .bf act only with mathtext.fontset
# 'custom', so here they change nothing. Ticks stand on the bottom and the
# left only. The grid lines have the width 0, so none shows.
#
# savefig.format applies to a file name without an extension only; the
# names below end in .png.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'

# Colors that readers with color blindness can tell apart. The markers and
# the line styles repeat the meaning of the colors.
BLUE = "#0072B2"    # the posterior with the priors; the 95% region
ORANGE = "#E69F00"  # the cosmologies in mcmc_region.png; the broad ones
LABEL = 24   # size of the axis labels
TICKS = 19   # size of the numbers of the axes
LEGEND = 22  # size of the legends
DPI = 180    # dots per inch of the PNG files

TOLERANCE = 0.1  # the limit of the error [%], as in mcmc_settings.py

# r^2 of the 68% and 95% contours in a plane of two parameters: quantiles of
# the chi-squared distribution with 2 degrees of freedom, -2 ln(1 - level).
PLANE_68 = -2.0*np.log(1.0 - 0.68)
PLANE_95 = -2.0*np.log(1.0 - 0.95)

AXES = ("omegam", "As_1e9", "ns", "H0", "omegab")  # the order of the panels
LABELS = {
    "omegam": r"$\Omega_\mathrm{m}$",
    "As_1e9": r"$10^9 A_\mathrm{s}$",
    "ns": r"$n_\mathrm{s}$",
    "H0": r"$H_0$",
    "omegab": r"$\Omega_\mathrm{b}$",
}
# The numbers on the axes of mcmc_region.png, away from the corners, where
# those of two panels would touch.
AXIS_TICKS = {
    "omegam": (0.28, 0.30),
    "As_1e9": (1.5, 2.0, 2.5),
    "ns": (0.92, 0.96, 1.00),
    "H0": (60, 70, 80),
    "omegab": (0.03, 0.04, 0.05),
}


def read_points():
    """Read points.txt of region.FOLDER, the folder of this file.

    np.savetxt wrote the header with "# " in front of each line, so the
    names are the fields of the last line that starts with #. zip with
    strict=True refuses a header whose number of names differs from the
    number of columns.

    Returns:
      dictionary: name of a column -> array [cosmologies]. The names stand
      in the last line of the header.
    """
    path = os.path.join(region.FOLDER, "points.txt")
    with open(path) as file:
        header = [line for line in file if line.startswith("#")]
    names = header[-1][1:].split()
    columns = np.loadtxt(path).T
    return dict(zip(names, columns, strict=True))


def read_candidates(test):
    """Read the rows of one test from candidates.txt of region.FOLDER.

    A row keeps the columns after the name of the test, as text: setting1
    to setting3, region_max_error, region_median_error, region_missed,
    broad_max_error, broad_missed, median_time, max_time and chosen (the
    header of the file). So row[1] is epsabs, row[2] n_calls, row[5] the
    number of cosmologies of the 95% region with a missed integral, and
    row[-1] is 1 for the chosen candidate.

    Arguments:
      test = "camb", "p_mm" or "b_mmm".

    Returns:
      list of the rows, each a list of strings without the name of the test.
    """
    rows = []
    with open(os.path.join(region.FOLDER, "candidates.txt")) as file:
        for line in file:
            fields = line.split()
            if test == fields[0]:
                rows.append(fields[1:])
    return rows


def ellipse(center, covariance, r2):
    """The contour of a Gaussian of two parameters.

    The Cholesky factor L of the covariance, covariance = L L^T, turns the
    unit circle into the ellipse of one standard deviation: a point
    x = center + L u with |u| = 1 has the squared distance
    (x - center)^T covariance^-1 (x - center) = |u|^2 = 1. sqrt(r2)
    stretches it to the contour of the squared distance r2.

    Arguments:
      center     = the center [2].
      covariance = the covariance of the two parameters [2, 2].
      r2         = the squared distance of the contour, such as PLANE_95.

    Returns:
      array [2, 257]: the horizontal and the vertical coordinates. The
      angle runs from 0 to 2 pi, so the last point equals the first, and
      the line closes.
    """
    angle = np.linspace(0.0, 2.0*np.pi, 257)
    circle = np.array([np.cos(angle), np.sin(angle)])
    root = np.linalg.cholesky(covariance)
    return center[:, None] + np.sqrt(r2)*root @ circle


def plain_numbers(axis):
    """Label a logarithmic axis with 1, 2 and 5 times powers of ten, as 0.05.

    LogLocator(subs=(1, 2, 5)) puts the major ticks at 1, 2 and 5 times
    the powers of ten. FuncFormatter writes each with the format g, which
    gives 0.05 and not 5e-02. NullFormatter leaves the minor ticks without
    numbers.

    Arguments:
      axis = an axis of matplotlib, such as ax.yaxis or the axis of a
             colorbar.
    """
    axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


def draw_region(points):
    """mcmc_region.png: the planes of every pair of the five parameters.

    A grid of 4 x 4 panels, of which the 10 on and below the diagonal show
    a pair: the panel (row, column) has AXES[column] on the horizontal axis
    and AXES[row + 1] on the vertical one. The other panels are hidden.

    Each panel shows the 68% and 95% contours of the plane (PLANE_68 and
    PLANE_95) of the forecast alone as gray areas, those of the posterior
    with the priors as blue lines, and the cosmologies of the 95% region as
    orange triangles. The broad cosmologies are not drawn.

    Arguments:
      points = the dictionary of read_points.
    """
    forecast = region.read_forecast()
    center, covariance = region.posterior(forecast)
    inside = 0 == points["broad"]

    fig, axes = plt.subplots(4, 4, figsize=(15, 14))
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    for row in range(4):
        for column in range(4):
            ax = axes[row, column]
            if column > row:
                ax.set_visible(False)
                continue
            x = AXES[column]
            y = AXES[row + 1]
            pair = [region.NAMES.index(x), region.NAMES.index(y)]
            block = np.ix_(pair, pair)
            # The forecast alone, as gray areas.
            for r2, color in ((PLANE_95, "0.87"), (PLANE_68, "0.70")):
                line = ellipse(forecast["center"][pair], forecast["covariance"][block], r2)
                ax.fill(*line, color=color, linewidth=0)
            # With the priors, as blue lines.
            for r2, style, width in ((PLANE_95, "--", 2.0), (PLANE_68, "-", 2.8)):
                line = ellipse(center[pair], covariance[block], r2)
                ax.plot(*line, color=BLUE, linestyle=style, linewidth=width)
            ax.plot(points[x][inside], points[y][inside], linestyle="none", marker="^",
                    color=ORANGE, markeredgecolor="black", markeredgewidth=0.6,
                    markersize=7)
            # Each axis shows the 95% contour of the forecast alone in the
            # plane, 5% wider and cut to the range of the priors, and every
            # cosmology of the 95% region, with a margin of 5% of their
            # spread. One iteration sets one axis: limits is the method
            # ax.set_xlim or ax.set_ylim.
            for name, i, limits in ((x, pair[0], ax.set_xlim), (y, pair[1], ax.set_ylim)):
                half = 1.05*np.sqrt(PLANE_95*forecast["covariance"][i, i])
                values = points[name][inside]
                margin = 0.05*(np.max(values) - np.min(values))
                low = max(forecast["center"][i] - half, forecast["lower"][i])
                high = min(forecast["center"][i] + half, forecast["upper"][i])
                limits(min(low, np.min(values) - margin), max(high, np.max(values) + margin))
            ax.set_xticks(AXIS_TICKS[x])
            ax.set_yticks(AXIS_TICKS[y])
            ax.tick_params(labelsize=TICKS - 2)
            if 3 == row:
                ax.set_xlabel(LABELS[x], fontsize=LABEL)
            else:
                ax.set_xticklabels([])
            if 0 == column:
                ax.set_ylabel(LABELS[y], fontsize=LABEL)
            else:
                ax.set_yticklabels([])
    fig.align_ylabels(axes[:, 0])
    # The symbols of the legend, without data: Patch for an area, Line2D for
    # a line or a marker.
    handles = [
        (Patch(color="0.70"), "LSST Y1, 68% and 95%"),
        (Line2D([], [], color=BLUE, linewidth=2.8), "with Planck and BBN priors, 68%"),
        (Line2D([], [], color=BLUE, linewidth=2.0, linestyle="--"),
         "with Planck and BBN priors, 95%"),
        (Line2D([], [], color=ORANGE, marker="^", linestyle="none", markersize=11,
                markeredgecolor="black", markeredgewidth=0.6), "100 test cosmologies"),
    ]
    fig.legend([h for h, _ in handles], [text for _, text in handles], frameon=False,
               fontsize=LEGEND, loc="upper right", bbox_to_anchor=(0.90, 0.88))
    fig.savefig(os.path.join(region.FOLDER, "mcmc_region.png"), dpi=DPI)
    plt.close(fig)


def draw_choice(points):
    """mcmc_choice.png: error and time of each candidate of p_mm.

    One tick for each candidate, in the order of candidates.txt, and a gray
    band at the chosen one.

    Top: the largest error of each cosmology (error<i> of points.txt),
    triangles for the 95% region and circles for the broad cosmologies,
    with the limit TOLERANCE (dashed); above each candidate, the number of
    cosmologies of the 95% region with a missed integral.

    Bottom: the time of the three terms of p_mm for one cosmology of the 95%
    region (ms<i>), the median as a square and the range as a line.

    Arguments:
      points = the dictionary of read_points.
    """
    rows = read_candidates("p_mm")
    inside = 0 == points["broad"]
    chosen = [row[-1] for row in rows].index("1")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 11), sharex=True,
                                      height_ratios=(1.7, 1.0))
    fig.subplots_adjust(hspace=0.06)
    # The points of one candidate stand side by side, so that none hides
    # another: the region on the left of the tick, the broad ones on its
    # right.
    left = np.linspace(-0.32, -0.02, np.count_nonzero(inside))
    right = np.linspace(0.10, 0.34, np.count_nonzero(~inside))
    highest = max(np.max(points[f"error{i}"]) for i in range(len(rows)))
    for ax in (top, bottom):
        ax.axvspan(chosen - 0.45, chosen + 0.45, color="0.92", linewidth=0, zorder=0)
    # One iteration draws candidate i at the tick i: its errors, its count
    # of cosmologies with a missed integral (row[5]), and its times.
    for i, row in enumerate(rows):
        errors = points[f"error{i}"]
        top.plot(i + left, errors[inside], linestyle="none", marker="^", color=BLUE,
                 markersize=6)
        top.plot(i + right, errors[~inside], linestyle="none", marker="o",
                 markerfacecolor="none", color=ORANGE, markersize=7, markeredgewidth=1.6)
        top.text(i, 1.7*highest, row[5], ha="center", va="center", fontsize=TICKS)
        times = points[f"ms{i}"][inside]
        bottom.vlines(i, np.min(times), np.max(times), color=BLUE, linewidth=2.4)
        bottom.plot(i, np.median(times), marker="s", color=BLUE, markersize=10)
    top.axhline(TOLERANCE, color="0.35", linestyle="--", linewidth=1.6)
    top.text(0.5, 0.955, "cosmologies of the 95% region at the largest number of samples:",
             transform=top.transAxes, ha="center", va="center", fontsize=TICKS)
    top.set_yscale("log")
    top.set_ylim(top=4.0*highest)
    plain_numbers(top.yaxis)
    top.set_ylabel("largest error of $P(k)$ [%]", fontsize=LABEL)
    top.tick_params(labelsize=TICKS)
    bottom.set_ylim(bottom=0.0)
    bottom.set_ylabel("time [ms]", fontsize=LABEL)
    bottom.tick_params(labelsize=TICKS)
    bottom.set_xlim(-0.55, len(rows) - 0.45)
    bottom.set_xticks(range(len(rows)))
    # The label of a tick: epsabs as digit x 10^power, and n_calls in
    # millions; 0.0005 and 20000000 give 5 x 10^-4 and 20M. The 1e-9 keeps
    # the floor of an exact power of ten at its power, should its logarithm
    # round just below the whole number.
    ticks = []
    for row in rows:
        power = int(np.floor(np.log10(float(row[1])) + 1.0e-9))
        digit = round(float(row[1])/10.0**power)
        ticks.append(rf"${digit}\times 10^{{{power}}}$" + f"\n{int(row[2])//1000000}M")
    bottom.set_xticklabels(ticks)
    bottom.set_xlabel("candidate: epsabs, and n_calls in millions", fontsize=LABEL)
    fig.align_ylabels((top, bottom))
    handles = [
        Line2D([], [], color=BLUE, marker="^", linestyle="none", markersize=11),
        Line2D([], [], color=ORANGE, marker="o", linestyle="none", markersize=11,
               markerfacecolor="none", markeredgewidth=1.6),
    ]
    fig.legend(handles, ["95% region", "broad cosmologies"], frameon=False, ncols=2,
               fontsize=LEGEND, loc="lower center", bbox_to_anchor=(0.5, 0.885))
    fig.savefig(os.path.join(region.FOLDER, "mcmc_choice.png"), dpi=DPI)
    plt.close(fig)


def draw_accuracy(points):
    """mcmc_accuracy.png: the chosen settings at each cosmology.

    The largest error of p_mm with the chosen settings (p_error of
    points.txt), also shown by the color: triangles for the 95% region and
    circles for the broad cosmologies. Left: against Omega_m, with the
    limit TOLERANCE (dashed). Right: in the plane of Omega_m and 10^9 A_s,
    with the 68% and 95% contours of the posterior in the plane.

    Arguments:
      points = the dictionary of read_points.
    """
    center, covariance = region.posterior(region.read_forecast())
    inside = 0 == points["broad"]
    errors = points["p_error"]
    # One range for the axis and for the colors. LogNorm maps the errors
    # onto the colors on a logarithmic scale.
    norm = LogNorm(0.8*np.min(errors), 1.25*max(TOLERANCE, np.max(errors)))

    fig, (left, right) = plt.subplots(1, 2, figsize=(19, 7.5))
    fig.subplots_adjust(wspace=0.22)
    for ax, y in ((left, errors), (right, points["As_1e9"])):
        ax.scatter(points["omegam"][~inside], y[~inside], c=errors[~inside], norm=norm,
                   cmap="viridis", marker="o", s=110, edgecolors="black", linewidths=0.8)
        drawn = ax.scatter(points["omegam"][inside], y[inside], c=errors[inside], norm=norm,
                           cmap="viridis", marker="^", s=110, edgecolors="black",
                           linewidths=0.8)
        ax.set_xlabel(LABELS["omegam"], fontsize=LABEL)
        ax.tick_params(labelsize=TICKS)
    left.axhline(TOLERANCE, color="0.35", linestyle="--", linewidth=1.6)
    left.set_yscale("log")
    left.set_ylim(norm.vmin, norm.vmax)
    plain_numbers(left.yaxis)
    left.set_ylabel("largest error of $P(k)$ [%]", fontsize=LABEL)
    pair = [region.NAMES.index("omegam"), region.NAMES.index("As_1e9")]
    for r2, style, width in ((PLANE_95, "--", 2.0), (PLANE_68, "-", 2.8)):
        line = ellipse(center[pair], covariance[np.ix_(pair, pair)], r2)
        right.plot(*line, color="black", linestyle=style, linewidth=width, zorder=5)
    right.set_ylabel(LABELS["As_1e9"], fontsize=LABEL)
    bar = fig.colorbar(drawn, ax=(left, right), pad=0.015)
    plain_numbers(bar.ax.yaxis)
    bar.set_label("largest error of $P(k)$ [%]", fontsize=LABEL)
    bar.ax.tick_params(labelsize=TICKS)
    marker = dict(linestyle="none", markersize=12, color="0.6", markeredgecolor="black")
    handles = [
        Line2D([], [], marker="^", **marker),
        Line2D([], [], marker="o", **marker),
        Line2D([], [], color="black", linewidth=2.8),
        Line2D([], [], color="black", linewidth=2.0, linestyle="--"),
    ]
    fig.legend(handles, ["95% region", "broad cosmologies", "68%", "95%"], frameon=False,
               ncols=4, fontsize=LEGEND, loc="lower center", bbox_to_anchor=(0.45, 0.89))
    fig.savefig(os.path.join(region.FOLDER, "mcmc_accuracy.png"), dpi=DPI)
    plt.close(fig)


# Read points.txt once, and draw the three figures into region.FOLDER.
if __name__ == "__main__":
    points = read_points()
    draw_region(points)
    draw_choice(points)
    draw_accuracy(points)
    print("The figures are in", region.FOLDER)
