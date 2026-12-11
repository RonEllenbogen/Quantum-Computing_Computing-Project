"""Plot the Bell-state population error against time step for both sweeps.

For the linear and the cubic detuning sweeps (V/2pi = 100 MHz) the Trotter-Suzuki
propagator of handbook Eq. (5.7) is evaluated with left-point and midpoint
sampling of H(t). The error is one of the two measures of ``timestep_convergence.py``,
chosen by ``[input] metric`` in the config, against a midpoint run with a much
smaller step:

trajectory
    max over the time grid and over {P_00, P_Psi+} of |P(t; dt) - P_ref(t)|,
    with 4 significant-figure tolerance 0.5e-4. Every plotted point is checked.
bell_trajectory
    max over the time grid of |P_Psi+(t; dt) - P_ref(t)|, the Bell population
    alone, with tolerance 0.5e-4.
final
    |P_Psi+(t_max; dt) - P_ref| with P = |<Psi+|Psi>|^2 and tolerance
    0.5e-4 * P_ref, which differs per sweep (see
    :func:`rydberg.convergence.sig_fig_tolerance`). A weak test when P_ref is
    close to 1.

The largest time step meeting the tolerance, for each sweep and sampling rule,
is highlighted.

No new numerics are done: the errors were computed by ``timestep_convergence.py``
and are read from its output. See that script for the references, the
cross-check against an adaptive integrator and why the final-value error is a
weak accuracy test when P is close to 1.

Usage
-----
Run ``timestep_convergence.py`` first, then

    uv run python scripts/timestep_convergence_bell.py --config configs/timestep_convergence_bell.toml
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from rydberg.config import load_config
from rydberg.io import load_results
from rydberg.plotting import save_figure, thin_points, use_style

DEFAULT_CONFIG = Path("configs/timestep_convergence_bell.toml")

RealArray = NDArray[np.float64]


def load_errors(
    input_cfg: dict[str, Any],
) -> tuple[
    dict[str, RealArray],
    dict[str, dict[str, RealArray]],
    dict[str, float],
    dict[str, dict[str, tuple[float, float] | None]],
]:
    """Read the step sizes, errors and 4 s.f. limits of the chosen cases.

    Parameters
    ----------
    input_cfg : dict
        The ``[input]`` table of the config.

    Returns
    -------
    dts : dict of str to numpy.ndarray
        Time steps dt, in us, per sweep profile.
    errors : dict of str to dict of str to numpy.ndarray
        ``errors[profile][method]``: population error (dimensionless).
    thresholds : dict of str to float
        4 s.f. tolerance (dimensionless) per sweep profile.
    limits : dict of str to dict of str to tuple or None
        ``limits[profile][method]``: (dt in us, error) at the largest time
        step that meets the 4 s.f. tolerance, as found by
        ``timestep_convergence.py``; None if no scanned step passes.

    Raises
    ------
    ValueError
        If a requested case label is not in the stored data.
    """
    arrays, meta = load_results(input_cfg["data"])
    labels = [case["label"] for case in meta["cases"]]
    dts: dict[str, RealArray] = {}
    errors: dict[str, dict[str, RealArray]] = {}
    thresholds: dict[str, float] = {}
    limits: dict[str, dict[str, tuple[float, float] | None]] = {}
    for profile in input_cfg["profiles"]:
        label = input_cfg["labels"][profile]
        if label not in labels:
            raise ValueError(f"Case {label!r} not found in {input_cfg['data']}; have {labels}.")
        i = labels.index(label)
        dts[profile] = arrays[f"case{i}_dt_us"]
        errors[profile] = {
            m: arrays[f"case{i}_{m}_{input_cfg['metric']}_error"] for m in input_cfg["methods"]
        }
        thresholds[profile] = float(meta["cases"][i]["tolerances"][input_cfg["metric"]])
        limits[profile] = {}
        for m in input_cfg["methods"]:
            best = meta["cases"][i]["largest_dt"][m][input_cfg["metric"]]
            limits[profile][m] = (
                None if best["dt_us"] is None
                else (float(best["dt_us"]), float(best["error_at_result"]))
            )
    return dts, errors, thresholds, limits


def plot_convergence(
    dts: dict[str, RealArray],
    errors: dict[str, dict[str, RealArray]],
    limits: dict[str, dict[str, tuple[float, float] | None]],
    methods: Sequence[str],
    metric: str,
    plot_cfg: dict[str, Any],
    ax: Axes | None = None,
) -> Figure:
    """Plot the population error against dt, highlighting the 4 s.f. limit of each series.

    Parameters
    ----------
    dts : dict of str to numpy.ndarray
        Time steps dt, in us, per sweep profile.
    errors : dict of str to dict of str to numpy.ndarray
        ``errors[profile][method]``: population error (dimensionless).
    limits : dict of str to dict of str to tuple or None
        ``limits[profile][method]``: (dt in us, error) at the largest time
        step meeting the 4 s.f. tolerance, or None.
    methods : sequence of str
        Sampling rules to plot.
    metric : str
        Error measure, ``"trajectory"``, ``"bell_trajectory"`` or ``"final"``;
        selects the y label.
    plot_cfg : dict
        The ``[plot]`` table of the config.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into, e.g. a panel of a combined figure. By default a new
        figure of size ``plot_cfg["figsize"]`` is made.

    Returns
    -------
    matplotlib.figure.Figure
        One log-log panel: colour marks the sweep profile and marker shape the
        sampling rule. All points have a light edge, so overlapping markers
        stay distinct; each series' 4 s.f. limit is a larger marker with a
        dark edge. If ``plot_cfg`` sets ``marker_every`` = k, only every k-th
        time step is plotted; if it sets ``line_width`` > 0 (points), the
        plotted points are joined by a thin line.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=tuple(plot_cfg["figsize"]))
    else:
        fig = cast(Figure, ax.get_figure())
    # Optional thinning: plot only every marker_every-th dt, joined by a thin line of
    # line_width points (defaults: every point, no line). The 4 s.f. limits below come
    # from the full data whatever is plotted.
    line_width = float(plot_cfg.get("line_width", 0.0))
    every = int(plot_cfg.get("marker_every", 1))
    for profile in dts:
        for method in methods:
            colour = plot_cfg["colours"][profile]
            label = f"{plot_cfg['method_labels'][method]}, {plot_cfg['profile_labels'][profile]}"
            ax.loglog(
                *thin_points(dts[profile], errors[profile][method], every),
                linestyle="-" if line_width > 0 else "none", linewidth=line_width, color=colour,
                marker=plot_cfg["markers"][method], markersize=plot_cfg["markersize"],
                markerfacecolor=colour, markeredgecolor=tuple(plot_cfg["edge_colour"]),
                markeredgewidth=plot_cfg["edge_width"], label=label,
            )
            limit = limits[profile][method]
            if limit is not None:
                ax.plot(
                    *limit, linestyle="none", marker=plot_cfg["markers"][method],
                    markersize=plot_cfg["highlight_markersize"], markerfacecolor=colour,
                    markeredgecolor=plot_cfg["highlight_edge_colour"],
                    markeredgewidth=plot_cfg["highlight_edge_width"], zorder=3,
                )
    # Legend entry for the highlighted points (the shape is that of each series).
    ax.plot(
        [], [], linestyle="none", marker="o", markersize=plot_cfg["highlight_markersize"],
        markerfacecolor="white", markeredgecolor=plot_cfg["highlight_edge_colour"],
        markeredgewidth=plot_cfg["highlight_edge_width"], label=plot_cfg["limit_label"],
    )
    ax.set_xlabel(r"$\delta t$ ($\mu$s)")
    ax.set_ylabel(plot_cfg["ylabel"][metric])
    handles, labels = ax.get_legend_handles_labels()
    order = plot_cfg["legend_order"]   # indices into the order the entries were plotted
    ax.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc=plot_cfg["legend_loc"], bbox_to_anchor=tuple(plot_cfg["legend_anchor"]),
        ncol=int(plot_cfg["legend_ncol"]),
    )
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Read the stored errors and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    np.random.seed(int(cfg["seed"]))  # fixed seed (nothing here is random yet)

    dts, errors, thresholds, limits = load_errors(cfg["input"])
    for profile, threshold in thresholds.items():
        print(f"{profile}: 4 s.f. tolerance = {threshold:.3e}")
        for method, limit in limits[profile].items():
            print(f"  {method}: " + (f"largest dt = {limit[0]:.4g} us (error {limit[1]:.3e})"
                                     if limit else "no scanned dt passes"))

    use_style()
    fig = plot_convergence(dts, errors, limits, cfg["input"]["methods"],
                           cfg["input"]["metric"], cfg["plot"])
    pdf_path, _ = save_figure(fig, cfg["output"]["figure"])
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
