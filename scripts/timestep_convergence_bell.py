"""Plot the Bell-state population error against time step for both sweeps.

For the chosen cases of ``timestep_convergence.py`` (linear and cubic detuning
sweeps, at one or more V) the Trotter-Suzuki propagator of handbook Eq. (5.7)
is evaluated with left-point and/or midpoint sampling of H(t). Colour marks the
sweep and marker shape the sampling rule; V = 0 cases can be given their own
line style. The error is one of the two measures of ``timestep_convergence.py``,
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

The largest time step meeting the tolerance, for each case and sampling rule,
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
from rydberg.plotting import save_figure, thin_log, thin_points, use_style

DEFAULT_CONFIG = Path("configs/timestep_convergence_bell.toml")

RealArray = NDArray[np.float64]


def case_labels(input_cfg: dict[str, Any]) -> list[str]:
    """Return the labels of the stored cases to plot, in drawing order.

    Parameters
    ----------
    input_cfg : dict
        The ``[input]`` table of the config: either ``cases``, a list of case
        labels, or ``profiles`` with a ``labels`` table giving one case per
        sweep profile.

    Returns
    -------
    list of str
        Case labels as stored by ``timestep_convergence.py``.
    """
    if "cases" in input_cfg:
        return [str(label) for label in input_cfg["cases"]]
    return [str(input_cfg["labels"][profile]) for profile in input_cfg["profiles"]]


def load_errors(
    input_cfg: dict[str, Any],
) -> tuple[
    dict[str, RealArray],
    dict[str, dict[str, RealArray]],
    dict[str, float],
    dict[str, dict[str, tuple[float, float] | None]],
    dict[str, dict[str, Any]],
]:
    """Read the step sizes, errors and 4 s.f. limits of the chosen cases.

    Parameters
    ----------
    input_cfg : dict
        The ``[input]`` table of the config (see :func:`case_labels`).

    Returns
    -------
    dts : dict of str to numpy.ndarray
        Time steps dt, in us, per case label.
    errors : dict of str to dict of str to numpy.ndarray
        ``errors[case][method]``: population error (dimensionless).
    thresholds : dict of str to float
        4 s.f. tolerance (dimensionless) per case.
    limits : dict of str to dict of str to tuple or None
        ``limits[case][method]``: (dt in us, error) at the largest time
        step that meets the 4 s.f. tolerance, as found by
        ``timestep_convergence.py``; None if no scanned step passes.
    cases : dict of str to dict
        ``cases[case]``: the stored ``profile`` (sweep profile name) and
        ``v_mhz`` (V / 2pi, in MHz) of each case.

    Raises
    ------
    ValueError
        If a requested case label is not in the stored data.
    """
    arrays, meta = load_results(input_cfg["data"])
    labels = [case["label"] for case in meta["cases"]]
    stored = {case["label"]: case for case in meta["config"]["cases"]}
    dts: dict[str, RealArray] = {}
    errors: dict[str, dict[str, RealArray]] = {}
    thresholds: dict[str, float] = {}
    limits: dict[str, dict[str, tuple[float, float] | None]] = {}
    cases: dict[str, dict[str, Any]] = {}
    for label in case_labels(input_cfg):
        if label not in labels:
            raise ValueError(f"Case {label!r} not found in {input_cfg['data']}; have {labels}.")
        i = labels.index(label)
        cases[label] = {"profile": str(stored[label]["profile"]),
                        "v_mhz": float(stored[label]["v_mhz"])}
        dts[label] = arrays[f"case{i}_dt_us"]
        errors[label] = {
            m: arrays[f"case{i}_{m}_{input_cfg['metric']}_error"] for m in input_cfg["methods"]
        }
        thresholds[label] = float(meta["cases"][i]["tolerances"][input_cfg["metric"]])
        limits[label] = {}
        for m in input_cfg["methods"]:
            best = meta["cases"][i]["largest_dt"][m][input_cfg["metric"]]
            limits[label][m] = (
                None if best["dt_us"] is None
                else (float(best["dt_us"]), float(best["error_at_result"]))
            )
    return dts, errors, thresholds, limits, cases


def series_label(method: str, case: dict[str, Any], plot_cfg: dict[str, Any]) -> str:
    """Return the legend text of one (method, case) series.

    The V of the case is added only if ``plot_cfg`` has ``v0_label`` and
    ``v_label`` (a format string with ``{v}``, V / 2pi in MHz).
    """
    label = f"{plot_cfg['method_labels'][method]}, {plot_cfg['profile_labels'][case['profile']]}"
    if "v0_label" in plot_cfg and "v_label" in plot_cfg:
        v = case["v_mhz"]
        label += ", " + (plot_cfg["v0_label"] if v == 0.0 else plot_cfg["v_label"].format(v=v))
    return label


def v_marker(is_v0: bool, plot_cfg: dict[str, Any], default: str) -> str:
    """Return the marker of a series with V = 0 (``is_v0``) or V != 0.

    ``plot_cfg["marker_v0"]`` and ``plot_cfg["marker_v"]`` are used if both are
    set; otherwise ``default`` (the marker of the sampling rule or method).
    """
    if "marker_v0" in plot_cfg and "marker_v" in plot_cfg:
        return str(plot_cfg["marker_v0"] if is_v0 else plot_cfg["marker_v"])
    return default


def plot_convergence(
    dts: dict[str, RealArray],
    errors: dict[str, dict[str, RealArray]],
    limits: dict[str, dict[str, tuple[float, float] | None]],
    cases: dict[str, dict[str, Any]],
    methods: Sequence[str],
    metric: str,
    plot_cfg: dict[str, Any],
    ax: Axes | None = None,
) -> Figure:
    """Plot the population error against dt, highlighting the 4 s.f. limit of each series.

    Parameters
    ----------
    dts : dict of str to numpy.ndarray
        Time steps dt, in us, per case.
    errors : dict of str to dict of str to numpy.ndarray
        ``errors[case][method]``: population error (dimensionless).
    limits : dict of str to dict of str to tuple or None
        ``limits[case][method]``: (dt in us, error) at the largest time
        step meeting the 4 s.f. tolerance, or None.
    cases : dict of str to dict
        ``profile`` and ``v_mhz`` (V / 2pi, in MHz) of each case.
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
        sampling rule, unless ``plot_cfg`` sets ``marker_v0`` and ``marker_v``,
        in which case marker shape marks V = 0 or V != 0 instead; cases with
        V = 0 use the line style ``linestyle_v0`` (default solid). All points have a light edge, so overlapping markers
        stay distinct; each series' 4 s.f. limit is a larger marker with a
        dark edge, unless ``plot_cfg`` sets ``show_limits = false``. If ``plot_cfg`` sets ``marker_every`` = k, only every k-th
        time step is plotted; if it sets ``points_per_decade`` = m instead,
        about m time steps per decade, evenly spaced in log dt; if it sets ``line_width`` > 0 (points), the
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
    per_decade = plot_cfg.get("points_per_decade")   # if set, replaces marker_every
    show_limits = bool(plot_cfg.get("show_limits", True))   # enlarged 4 s.f. limit markers

    def thinned(x: RealArray, y: RealArray) -> tuple[RealArray, RealArray]:
        if per_decade is not None:
            return thin_log(x, y, float(per_decade))
        return thin_points(x, y, every)

    for label, case in cases.items():
        colour = plot_cfg["colours"][case["profile"]]
        is_v0 = case["v_mhz"] == 0.0
        linestyle = plot_cfg.get("linestyle_v0", "-") if is_v0 else "-"
        for method in methods:
            marker = v_marker(is_v0, plot_cfg, plot_cfg["markers"][method])
            ax.loglog(
                *thinned(dts[label], errors[label][method]),
                linestyle=linestyle if line_width > 0 else "none", linewidth=line_width,
                color=colour, marker=marker,
                markersize=plot_cfg["markersize"], markerfacecolor=colour,
                markeredgecolor=tuple(plot_cfg["edge_colour"]),
                markeredgewidth=plot_cfg["edge_width"],
                label=series_label(method, case, plot_cfg),
            )
            limit = limits[label][method]
            if limit is not None and show_limits:
                ax.plot(
                    *limit, linestyle="none", marker=marker,
                    markersize=plot_cfg["highlight_markersize"], markerfacecolor=colour,
                    markeredgecolor=plot_cfg["highlight_edge_colour"],
                    markeredgewidth=plot_cfg["highlight_edge_width"], zorder=3,
                )
    # Legend entry for the highlighted points (the shape is that of each series). Kept even
    # when they are hidden, so the legend indices of the config stay valid.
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

    dts, errors, thresholds, limits, cases = load_errors(cfg["input"])
    for label, threshold in thresholds.items():
        print(f"{label}: 4 s.f. tolerance = {threshold:.3e}")
        for method, limit in limits[label].items():
            print(f"  {method}: " + (f"largest dt = {limit[0]:.4g} us (error {limit[1]:.3e})"
                                     if limit else "no scanned dt passes"))

    use_style()
    fig = plot_convergence(dts, errors, limits, cases, cfg["input"]["methods"],
                           cfg["input"]["metric"], cfg["plot"])
    pdf_path, _ = save_figure(fig, cfg["output"]["figure"])
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
