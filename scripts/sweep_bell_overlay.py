"""Plot the linear and cubic sweeps on a single panel, in two alternative forms.

The Bell-state population P_Psi+(t) = |<Psi+|Psi(t)>|^2 of the two detuning
sweeps (from ``sweep_bell_fidelity.py``) is drawn on one set of axes, with the
colour marking the sweep:

endpoints figure
    four curves only, V = 0 (dashed) and V = V_max (solid) for each sweep.
    Shows the main result at a glance: only the cubic sweep with blockade
    reaches P close to 1.
families figure
    every ``v_stride``-th V for both sweeps, opacity increasing with V, and
    V = 0 dashed. Keeps the V dependence of ``sweep_bell_fidelity.py`` in one
    panel.

No new numerics are done: the data are read from the output of
``sweep_bell_fidelity.py``.

Usage
-----
Run ``sweep_bell_fidelity.py`` first, then

    uv run python scripts/sweep_bell_overlay.py --config configs/sweep_bell_overlay.toml
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import NDArray

from rydberg.config import load_config
from rydberg.io import load_results
from rydberg.plotting import math_tick_labels, save_figure, use_style
from rydberg.units import angular_to_mhz

DEFAULT_CONFIG = Path("configs/sweep_bell_overlay.toml")

RealArray = NDArray[np.float64]


def load_populations(
    input_cfg: dict[str, Any],
) -> tuple[RealArray, RealArray, dict[str, RealArray]]:
    """Read times (us), V values (rad/us) and P_Psi+ (n_v, n_times) per sweep profile."""
    arrays, _ = load_results(input_cfg["data"])
    pops = {p: np.asarray(arrays[f"fidelity_{p}"], dtype=np.float64) for p in input_cfg["profiles"]}
    return (np.asarray(arrays["times_us"], dtype=np.float64),
            np.asarray(arrays["v"], dtype=np.float64), pops)


def _mix(colour: str, target: str, amount: float) -> tuple[float, float, float]:
    """Return ``colour`` mixed with ``target``; ``amount`` = 0 keeps it, 1 gives ``target``.

    Mixing with "white" gives a lighter tint, with "black" a darker shade.
    """
    rgb, to = np.array(to_rgb(colour)), np.array(to_rgb(target))
    r, g, b = (rgb + amount * (to - rgb)).tolist()
    return (r, g, b)


def _linestyle(style: str | list[Any]) -> str | tuple[float, tuple[float, ...]]:
    """Return a Matplotlib line style from a config entry: a name, or [offset, [on, off, ...]]."""
    if isinstance(style, str):
        return style
    offset, dashes = style
    return (float(offset), tuple(float(d) for d in dashes))


def _finish(
    ax: Axes, times: RealArray, handles: list[Line2D], plot_cfg: dict[str, Any], show_legend: bool
) -> None:
    """Set limits, labels and (if ``show_legend``) the legend shared by both figures."""
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.set_ylim(0.0, 1.0)
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.set_xlabel(plot_cfg["xlabel"])
    ax.set_ylabel(plot_cfg["ylabel"])
    if not show_legend:
        return
    # A figure legend above the panel takes height, not width, from the axes.
    ax.figure.legend(handles=handles, loc="outside upper center", ncol=int(plot_cfg["legend_ncol"]))


def plot_endpoints(
    times: RealArray, v_values: RealArray, pops: dict[str, RealArray], plot_cfg: dict[str, Any]
) -> Figure:
    """Plot P_Psi+(t) at V = 0 and V = V_max for each sweep on one panel.

    Parameters
    ----------
    times : numpy.ndarray
        Times, in us.
    v_values : numpy.ndarray
        Van der Waals shifts V, in rad/us; must include 0.
    pops : dict of str to numpy.ndarray
        P_Psi+ (dimensionless) of shape (n_v, n_times) per sweep profile.
    plot_cfg : dict
        The ``[plot]`` table of the config.

    Returns
    -------
    matplotlib.figure.Figure
        One panel: colour marks the sweep. Each curve's colour is the sweep
        colour mixed with white (lighter) or black (darker) as set by
        ``vmax_mix`` and ``v0_mix``: V_max is a thick, light band and V = 0 a
        thin, dark line drawn on top of it (if ``v0_on_top``), so the two stay
        distinct where they overlap.
    """
    cfg = plot_cfg["endpoints"]
    i0, imax = int(np.argmin(np.abs(v_values))), int(np.argmax(v_values))
    vmax_mhz = angular_to_mhz(float(v_values[imax]))
    fig, ax = plt.subplots(figsize=tuple(plot_cfg["figsize"]))
    handles: list[Line2D] = []
    for profile, pop in pops.items():
        colour, name = plot_cfg["colours"][profile], plot_cfg["profile_labels"][profile]
        z_v0, z_vmax = (3, 2) if cfg["v0_on_top"] else (2, 3)
        curves = (
            (imax, _mix(colour, cfg["vmax_mix"][0], float(cfg["vmax_mix"][1])), cfg["linestyle_vmax"],
             cfg["linewidth_vmax"], z_vmax,
             cfg["vmax_label"].format(v=vmax_mhz)),
            (i0, _mix(colour, cfg["v0_mix"][0], float(cfg["v0_mix"][1])), cfg["linestyle_v0"],
             cfg["linewidth_v0"], z_v0, cfg["v0_label"]),
        )
        for i, c, style, width, z, v_label in curves:
            (line,) = ax.plot(times, pop[i], color=c, linestyle=_linestyle(style), linewidth=width,
                              zorder=z, label=f"{name}, {v_label}")
            handles.append(line)
    # Last-drawn (cubic) first in the legend.
    _finish(ax, times, handles[::-1], plot_cfg, bool(cfg["show_legend"]))
    return fig


def plot_families(
    times: RealArray, v_values: RealArray, pops: dict[str, RealArray], plot_cfg: dict[str, Any]
) -> Figure:
    """Plot P_Psi+(t) for a range of V, both sweeps on one panel.

    Parameters
    ----------
    times : numpy.ndarray
        Times, in us.
    v_values : numpy.ndarray
        Van der Waals shifts V, in rad/us, ascending from 0.
    pops : dict of str to numpy.ndarray
        P_Psi+ (dimensionless) of shape (n_v, n_times) per sweep profile.
    plot_cfg : dict
        The ``[plot]`` table of the config. Only every ``families.v_stride``-th
        V is drawn; choose it so that V_max is still included.

    Returns
    -------
    matplotlib.figure.Figure
        One panel: colour marks the sweep, opacity increases with V and the
        V = 0 curve of each sweep is dashed. The legend uses proxy entries.
    """
    cfg = plot_cfg["families"]
    v_max = float(np.max(v_values))
    alpha_min = float(cfg["alpha_min"])
    stride = int(cfg["v_stride"])  # thin the curves for legibility; data are unchanged
    fig, ax = plt.subplots(figsize=tuple(plot_cfg["figsize"]))
    handles: list[Line2D] = []
    for profile, pop in pops.items():
        colour = plot_cfg["colours"][profile]
        for v, curve in zip(v_values[::stride], pop[::stride], strict=True):
            if v == 0.0:
                ax.plot(times, curve, color=colour, linestyle=cfg["linestyle_v0"],
                        linewidth=cfg["linewidth_v0"], zorder=3)
            else:
                alpha = alpha_min + (1.0 - alpha_min) * v / v_max
                ax.plot(times, curve, color=colour, alpha=alpha,
                        linewidth=cfg["linewidth_v"], zorder=2)
        handles.append(Line2D([], [], color=colour, linewidth=1.4,
                              label=plot_cfg["profile_labels"][profile]))
    handles = handles[::-1]   # cubic first, as in the endpoints figure
    handles.append(Line2D([], [], color="black", linestyle=cfg["linestyle_v0"],
                          linewidth=cfg["linewidth_v0"], label=cfg["v0_label"]))
    handles.append(Line2D([], [], color="black", alpha=0.4, linewidth=1.4,
                          label=cfg["opacity_label"].format(v=angular_to_mhz(v_max))))
    _finish(ax, times, handles, plot_cfg, bool(cfg["show_legend"]))
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Read the stored populations and write both figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    np.random.seed(int(cfg["seed"]))  # fixed seed (nothing here is random yet)

    times, v_values, pops = load_populations(cfg["input"])
    use_style()
    use_style(cfg["plot"]["style"])  # poster overrides on top of the publication style
    for name, plotter in (("figure_endpoints", plot_endpoints), ("figure_families", plot_families)):
        fig = plotter(times, v_values, pops, cfg["plot"])
        if cfg["plot"]["math_tick_labels"]:
            math_tick_labels(fig)   # tick numbers in the poster's maths font
        pdf_path, _ = save_figure(fig, cfg["output"][name])
        print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
