"""Plot the Trotter-Suzuki and Runge-Kutta convergence studies side by side.

Panel (a) is the figure of ``timestep_convergence_bell.py``: the population
error of the Trotter-Suzuki propagator against time step, for the linear and
cubic sweeps with left-point and midpoint sampling. Panel (b) is the figure of
``rk_tolerance_convergence.py``: the error of the adaptive DOP853 solver
against its tolerance. Both measure the same error against the same fine-step
midpoint reference, so they share a y axis, and the 4 s.f. threshold is drawn
across both. The panel legends are removed; with ``show_legend`` they are
merged into one figure legend above the panels instead.

No new numerics are done: both panels are read from the saved outputs of
those scripts and drawn by their own plotting functions.

Usage
-----
Run ``timestep_convergence.py`` and ``rk_tolerance_convergence.py`` first, then

    uv run python scripts/convergence_panels.py --config configs/convergence_panels.toml
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from rk_tolerance_convergence import load_case_scans, plot_scan
from timestep_convergence_bell import load_errors, plot_convergence

from rydberg.config import load_config
from rydberg.io import load_results
from rydberg.plotting import math_tick_labels, save_figure, scale_fonts, use_style

DEFAULT_CONFIG = Path("configs/convergence_panels.toml")

RealArray = NDArray[np.float64]


def load_rk_scan(
    rk_cfg: dict[str, Any],
) -> tuple[dict[str, RealArray], dict[str, dict[str, RealArray]], str, float, tuple[float, float]]:
    """Read the saved tolerance scan of ``rk_tolerance_convergence.py``.

    Parameters
    ----------
    rk_cfg : dict
        The config of ``rk_tolerance_convergence.py``.

    Returns
    -------
    tolerances : dict of str to numpy.ndarray
        rtol = atol values per method (dimensionless).
    scans : dict of str to dict of str to numpy.ndarray
        Saved errors per method, keyed as in ``tolerance_scan``.
    metric : str
        The error measure the data were plotted with when saved.
    threshold : float
        Its 4 s.f. threshold (dimensionless).
    reference_error : tuple of float
        Estimated truncation and round-off errors of the reference for that
        measure (dimensionless).
    """
    arrays, meta = load_results(rk_cfg["output"]["data"])
    metric = str(meta["config"]["criterion"]["metric"])
    if "cases" in meta:
        raise ValueError("Multi-case Runge-Kutta data: read it with load_case_scans.")
    tolerances: dict[str, RealArray] = {}
    scans: dict[str, dict[str, RealArray]] = {}
    for method in meta["config"]["integrators"]["methods"]:
        tolerances[method] = arrays[f"{method}_tol"]
        scans[method] = {
            key[len(method) + 1:]: values for key, values in arrays.items()
            if key.startswith(f"{method}_") and key != f"{method}_tol"
        }
    trunc, roundoff = meta["reference_error_estimates"][metric]
    return tolerances, scans, metric, float(meta["thresholds"][metric]), (float(trunc), float(roundoff))


def trotter_reference_band(
    rk_cfg: dict[str, Any], trotter_cfg: dict[str, Any], cases: dict[str, dict[str, Any]],
    metric: str,
) -> tuple[float, float]:
    """Return the error band of the references that panel (a) compares against.

    The references of ``timestep_convergence.py`` are the same midpoint runs as
    that of ``rk_tolerance_convergence.py`` (same step count, drive, sweep and
    V, which this checks), so the latter's saved error estimates apply.

    Parameters
    ----------
    rk_cfg, trotter_cfg : dict
        Configs of ``rk_tolerance_convergence.py`` and ``timestep_convergence_bell.py``.
    cases : dict of str to dict
        ``profile`` and ``v_mhz`` (V / 2pi, in MHz) of each case plotted in
        panel (a), as returned by ``load_errors``.
    metric : str
        Error measure of panel (a).

    Returns
    -------
    tuple of float
        (lower, upper) edges of the band (dimensionless): the smallest truncation
        estimate and the largest truncation + round-off estimate over ``profiles``.

    Raises
    ------
    ValueError
        If the references differ or a profile's estimate was not saved.
    """
    if "cases" in rk_cfg:
        raise ValueError("The panel (a) reference band needs single-case Runge-Kutta data; "
                         "set trotter_reference_band = false.")
    _, rk_meta = load_results(rk_cfg["output"]["data"])
    _, trotter_meta = load_results(trotter_cfg["input"]["data"])
    rk_run, tr_run = rk_meta["config"], trotter_meta["config"]
    mismatches = [
        name for name, a, b in [
            ("reference steps", rk_run["reference"]["steps"], tr_run["numerics"]["reference_steps"]),
            ("drive", rk_run["drive"], tr_run["drive"]),
            ("delta_max_mhz", rk_run["sweep"]["delta_max_mhz"], tr_run["sweep"]["delta_max_mhz"]),
            ("t_max_us", rk_run["sweep"]["t_max_us"], tr_run["sweep"]["t_max_us"]),
        ] if a != b
    ]
    profiles = sorted({case["profile"] for case in cases.values()})
    if any(case["v_mhz"] != rk_run["sweep"]["v_mhz"] for case in cases.values()):
        mismatches.append("v_mhz")
    if mismatches:
        raise ValueError(f"Panel (a) and (b) references differ in: {', '.join(mismatches)}.")
    by_profile = rk_meta.get("reference_error_estimates_by_profile", {})
    missing = [p for p in profiles if p not in by_profile]
    if missing:
        raise ValueError(f"No reference error estimate for {missing}: add them to error_profiles "
                         "in rk_tolerance_convergence.toml and rerun it.")
    bands = [by_profile[p][metric] for p in profiles]
    return min(t for t, _ in bands), max(t + r for t, r in bands)


def plot_panels(trotter_cfg: dict[str, Any], rk_cfg: dict[str, Any], plot_cfg: dict[str, Any]) -> Figure:
    """Draw the two convergence panels side by side.

    Parameters
    ----------
    trotter_cfg : dict
        Config of ``timestep_convergence_bell.py``.
    rk_cfg : dict
        Config of ``rk_tolerance_convergence.py``.
    plot_cfg : dict
        The ``[plot]`` table of this script's config.

    Returns
    -------
    matplotlib.figure.Figure
        Two log-log panels, (a) Trotter-Suzuki error against dt and (b)
        Runge-Kutta error against tolerance, sharing the y axis if
        ``share_y``, with one legend above both if ``show_legend``.

    Raises
    ------
    ValueError
        If the y axis is shared but the panels plot different error measures.
    """
    series: dict[str, dict[str, Any]] | None = None
    if "cases" in rk_cfg:
        tolerances, scans, series, threshold, ref_error = load_case_scans(rk_cfg["output"]["data"])
        rk_metric = str(rk_cfg["criterion"]["metric"])
    else:
        tolerances, scans, rk_metric, threshold, ref_error = load_rk_scan(rk_cfg)
    trotter_metric = trotter_cfg["input"]["metric"]
    if plot_cfg["share_y"] and rk_metric != trotter_metric:
        raise ValueError(
            f"Cannot share the y axis: panel (a) plots {trotter_metric!r} errors and "
            f"panel (b) {rk_metric!r} errors. Rerun rk_tolerance_convergence.py with "
            f"metric = {trotter_metric!r}."
        )
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=tuple(plot_cfg["figsize"]), sharey=bool(plot_cfg["share_y"]),
        gridspec_kw={"width_ratios": plot_cfg["width_ratios"]},
    )
    dts, errors, trotter_thresholds, limits, cases = load_errors(trotter_cfg["input"])
    rk_plot = {**rk_cfg["plot"], **plot_cfg["rk"]}
    plot_convergence(dts, errors, limits, cases, trotter_cfg["input"]["methods"], trotter_metric,
                     {**trotter_cfg["plot"], **plot_cfg["trotter"]}, ax=ax_a)
    plot_scan(tolerances, scans, rk_metric, threshold, ref_error, rk_plot, ax=ax_b, series=series)
    for tol in sorted(set(trotter_thresholds.values())):
        ax_a.axhline(tol, color=rk_plot["colour_threshold"], linestyle="--", linewidth=0.8)
    if plot_cfg["trotter_reference_band"]:
        # Same style as the band plot_scan draws in (b).
        ax_a.axhspan(*trotter_reference_band(rk_cfg, trotter_cfg, cases, trotter_metric),
                     color=rk_plot["colour_reference"], alpha=0.3, linewidth=0)

    # The panel legends are replaced by (at most) one figure legend, in the configured order.
    handles, labels = [], []
    for ax in (ax_a, ax_b):
        legend = ax.get_legend()
        handles += list(legend.legend_handles)
        labels += [text.get_text() for text in legend.get_texts()]
        legend.remove()
    order = plot_cfg["legend_order"]
    if plot_cfg["show_legend"]:
        fig.legend([handles[i] for i in order], [labels[i] for i in order],
                   loc="outside upper center", ncol=int(plot_cfg["legend_ncol"]),
                   fontsize=plot_cfg["legend_fontsize"])
    if plot_cfg["share_y"]:
        ax_b.set_ylabel("")
        ax_b.tick_params(labelleft=False)
    for ax, title in zip((ax_a, ax_b), plot_cfg["titles"], strict=True):
        ax.set_title(title, loc="left")
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Read both saved studies and write the combined figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    np.random.seed(int(cfg["seed"]))  # fixed seed (nothing here is random yet)

    trotter_cfg = load_config(Path(cfg["input"]["trotter_config"]))
    rk_cfg = load_config(Path(cfg["input"]["rk_config"]))
    use_style()
    use_style(cfg["plot"]["style"])  # poster overrides on top of the publication style
    scale_fonts(float(cfg["plot"]["font_scale"]))  # match text size of narrower poster figures
    fig = plot_panels(trotter_cfg, rk_cfg, cfg["plot"])
    if cfg["plot"]["math_tick_labels"]:
        math_tick_labels(fig)   # tick numbers in the poster's maths font
    pdf_path, _ = save_figure(fig, cfg["output"]["figure"])
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
