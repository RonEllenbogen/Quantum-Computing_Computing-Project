"""Show that the adaptive Runge-Kutta cross-check converges as its tolerance is tightened.

scipy's ``solve_ivp`` chooses its own step sizes, keeping an estimate of the
local error per step below atol + rtol |y|. Its convergence is therefore shown
against the tolerance tol (with rtol = atol = tol), not against a step size.
The tolerance bounds only the local error, so the global error has to be
measured.

For the cubic detuning sweep, each run is compared with a fine-step midpoint
Trotter reference, an independent method (``[reference] method`` in the config
can select left-point sampling instead). The quantities computed for each
integrator and tolerance are:

final error
    |P_Psi+(t_max; tol) - P_ref|, the final Bell-state population error. This
    is the quantity of the poster's Trotter convergence figure
    (``timestep_convergence_bell.py``), so the two figures measure the same
    thing. Its 4 s.f. threshold is 0.5e-4 * P_ref.
trajectory error
    max over the comparison times and over {P_00, P_Psi+} of
    |P(t; tol) - P_ref(t)|, the stricter headline criterion of
    ``timestep_convergence.py``, with threshold 0.5e-4.
bell trajectory error
    max over the comparison times of |P_Psi+(t; tol) - P_ref(t)|, the Bell
    population alone (poster), with threshold 0.5e-4.
norm drift
    max over the comparison times of | <Psi|Psi> - 1 |. Runge-Kutta methods
    are not unitary, so this is a reference-free measure of their error.

The error of the midpoint reference itself has two parts. Its truncation
error is estimated by Richardson extrapolation from the run with half as many
steps (midpoint sampling has global error O(dt^2)). Its accumulated round-off
is estimated from its norm drift: every Trotter step is unitary to round-off,
so any drift of the norm is round-off, and it grows with the number of steps.
At 10^6 steps the round-off dominates. Where the Runge-Kutta error levels off
at about the sum of the two, the two independent methods agree to within the
accuracy of the reference.

Which error is plotted is set by ``[criterion] metric`` in the config; all are
saved.

If the config has a ``[[cases]]`` list (each with ``label``, ``profile`` and
``v_mhz``), the study is repeated for every case, each against its own
reference, and all cases are drawn on one panel, coloured by sweep profile
with a separate line style for V = 0. Otherwise the single case of the
``[sweep]`` table is studied.

Usage
-----
    uv run python scripts/rk_tolerance_convergence.py --config configs/rk_tolerance_convergence.toml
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
from scipy.integrate import solve_ivp

from rydberg.config import load_config
from rydberg.convergence import max_abs_error, sig_fig_tolerance, subsample_to_grid
from rydberg.evolution.trotter import evolve_trotter
from rydberg.io import load_results, save_results
from rydberg.plotting import save_figure, thin_points, use_style
from rydberg.protocols import SWEEP_PROFILES, TimeDependentHamiltonian, detuning_sweep_hamiltonian
from rydberg.states import KET_00, PSI_PLUS, norm, overlap_mod_squared
from rydberg.units import mhz_to_angular

DEFAULT_CONFIG = Path("configs/rk_tolerance_convergence.toml")

RealArray = NDArray[np.float64]
TROTTER_ORDER = {"left": 1, "midpoint": 2}   # global order of each sampled Trotter propagator


def populations(states: NDArray[np.complex128]) -> RealArray:
    """Return [P(|00>), P(|Psi+>)] along a trajectory, shape (n_times, 2)."""
    return np.stack(
        [overlap_mod_squared(states, KET_00), overlap_mod_squared(states, PSI_PLUS)],
        axis=-1,
    ).astype(np.float64)


def build_hamiltonian(
    cfg: dict[str, Any], case: dict[str, Any] | None = None
) -> tuple[TimeDependentHamiltonian, float]:
    """Return the vectorised sweep Hamiltonian H(t) (rad/us) and t_max (us).

    The sweep profile and V / 2pi (MHz) are taken from ``case`` (an entry of
    ``[[cases]]``) if given, otherwise from the ``[sweep]`` table.
    """
    sweep = cfg["sweep"]
    source = sweep if case is None else case
    omega = mhz_to_angular(float(cfg["drive"]["omega_mhz"]))
    delta_max = mhz_to_angular(float(sweep["delta_max_mhz"]))
    t_max = float(sweep["t_max_us"])
    v = mhz_to_angular(float(source["v_mhz"]))
    shape = SWEEP_PROFILES[source["profile"]]
    h = detuning_sweep_hamiltonian(
        omega, lambda t: shape(t, delta_max, t_max), float(cfg["drive"]["phi"]), v
    )
    return h, t_max


def midpoint_reference(
    h: TimeDependentHamiltonian, t_max: float, n_steps: int, sample: str = "midpoint"
) -> tuple[RealArray, RealArray, dict[str, tuple[float, float]]]:
    """Run the Trotter reference (midpoint unless ``sample`` says otherwise) and estimate its error.

    Parameters
    ----------
    h : callable
        Vectorised H(t), in rad/us.
    t_max : float
        Sweep duration, in us.
    n_steps : int
        Number of reference steps; must be even.
    sample : str, optional
        Sampling rule of the reference, a key of :data:`TROTTER_ORDER`
        (default ``"midpoint"``).

    Returns
    -------
    times : numpy.ndarray
        Reference times, in us.
    pops : numpy.ndarray, shape (n_steps + 1, 2)
        [P(|00>), P(|Psi+>)] at those times (dimensionless).
    error_estimates : dict of str to tuple of float
        Per metric (``"trajectory"``, ``"bell_trajectory"``, ``"final"``): (truncation, round-off)
        estimates of the reference's error (dimensionless). Truncation is the
        Richardson estimate |P(n) - P(n/2)| / (2^p - 1) with p the order of
        ``sample`` (2 for midpoint), maximised
        over times and populations for ``"trajectory"`` and taken for
        P_Psi+(t_max) for ``"final"``. Round-off is 2 | ||Psi|| - 1 |, maximised
        over times or taken at t_max: a population changes by about twice a
        relative change of the state.
    """
    if n_steps % 2:
        raise ValueError(f"reference steps must be even, got {n_steps}.")
    times, states = evolve_trotter(
        h, KET_00, t_max, t_max / n_steps, sample=sample, vectorised=True  # type: ignore[arg-type]
    )
    pops = populations(states)
    half_times, half_states = evolve_trotter(
        h, KET_00, t_max, 2 * t_max / n_steps, sample=sample, vectorised=True  # type: ignore[arg-type]
    )
    half_pops = populations(half_states)
    richardson = 2 ** TROTTER_ORDER[sample] - 1
    drift = np.abs(norm(states) - 1.0)
    estimates = {
        "trajectory": (
            max_abs_error(half_pops, subsample_to_grid(times, pops, half_times)) / richardson,
            2.0 * float(np.max(drift)),
        ),
        "bell_trajectory": (
            max_abs_error(half_pops[:, 1], subsample_to_grid(times, pops, half_times)[:, 1])
            / richardson,
            2.0 * float(np.max(drift)),
        ),
        "final": (
            abs(float(half_pops[-1, 1] - pops[-1, 1])) / richardson,
            2.0 * float(drift[-1]),
        ),
    }
    return times, pops, estimates


def tolerance_scan(
    h: TimeDependentHamiltonian,
    t_max: float,
    method: str,
    tolerances: RealArray,
    ref_times: RealArray,
    ref_pops: RealArray,
    n_eval: int,
) -> dict[str, RealArray]:
    """Run ``solve_ivp`` at each tolerance and measure its error.

    Parameters
    ----------
    h : callable
        Vectorised H(t), in rad/us.
    t_max : float
        Sweep duration, in us.
    method : str
        A ``solve_ivp`` method name, e.g. ``"DOP853"``.
    tolerances : numpy.ndarray
        Values of rtol = atol (dimensionless).
    ref_times, ref_pops : numpy.ndarray
        Reference times (us) and populations.
    n_eval : int
        Number of comparison times; each must lie on the reference grid.

    Returns
    -------
    dict of str to numpy.ndarray
        ``trajectory_error``, ``bell_trajectory_error``, ``final_error`` and ``norm_drift``
        (dimensionless) and
        ``n_function_evaluations``, one entry per tolerance.
    """
    n_ref = ref_times.size - 1
    if n_ref % (n_eval - 1):
        raise ValueError(f"n_eval - 1 = {n_eval - 1} must divide the {n_ref} reference steps.")
    t_eval = ref_times[:: n_ref // (n_eval - 1)]
    ref_on_eval = subsample_to_grid(ref_times, ref_pops, t_eval)
    traj, bell, final, drift, nfev = [], [], [], [], []
    for tol in tolerances:
        sol = solve_ivp(
            lambda t, y: -1j * (h(t) @ y),
            (0.0, t_max),
            KET_00.astype(np.complex128),
            method=method,
            t_eval=t_eval,
            rtol=float(tol),
            atol=float(tol),
        )
        if not sol.success:
            raise RuntimeError(f"solve_ivp ({method}, tol={tol:.1e}) failed: {sol.message}")
        states = sol.y.T
        pops = populations(states)
        traj.append(max_abs_error(pops, ref_on_eval))
        bell.append(max_abs_error(pops[:, 1], ref_on_eval[:, 1]))
        final.append(abs(float(pops[-1, 1] - ref_pops[-1, 1])))
        drift.append(float(np.max(np.abs(norm(states) - 1.0))))
        nfev.append(sol.nfev)
    return {
        "trajectory_error": np.array(traj),
        "bell_trajectory_error": np.array(bell),
        "final_error": np.array(final),
        "norm_drift": np.array(drift),
        "n_function_evaluations": np.array(nfev, dtype=np.float64),
    }


def plot_scan(
    tolerances: dict[str, RealArray],
    scans: dict[str, dict[str, RealArray]],
    metric: str,
    threshold: float,
    reference_error: tuple[float, float],
    plot_cfg: dict[str, Any],
    ax: Axes | None = None,
    series: dict[str, dict[str, Any]] | None = None,
) -> Figure:
    """Plot the error (and optionally norm drift) against tolerance.

    Parameters
    ----------
    tolerances : dict of str to numpy.ndarray
        rtol = atol values per series (dimensionless).
    scans : dict of str to dict
        Output of :func:`tolerance_scan` per series. Without ``series`` the
        keys are method names, and only the methods in ``plot_cfg["methods"]``
        are drawn, coloured by ``plot_cfg["colours"]``.
    metric : str
        Error plotted: ``"trajectory"``, ``"bell_trajectory"`` or ``"final"``.
    threshold : float
        4 s.f. threshold of that error (dimensionless).
    reference_error : tuple of float
        Estimated truncation and round-off errors of the midpoint reference
        (dimensionless).
    plot_cfg : dict
        The ``[plot]`` table of the config.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into, e.g. a panel of a combined figure. By default a new
        figure of size ``plot_cfg["figsize"]`` is made.
    series : dict of str to dict, optional
        For multi-case data (see :func:`load_case_scans`): per key of
        ``scans``, its ``method``, ``profile``, ``v_mhz`` (V / 2pi, in MHz)
        and ``label``. Series whose method is in ``plot_cfg["methods"]`` are
        drawn, coloured by sweep profile (``plot_cfg["profile_colours"]``),
        with line style ``plot_cfg["linestyle_v0"]`` (default solid) at V = 0
        and, if ``plot_cfg`` sets ``marker_v0`` and ``marker_v``, those markers
        for V = 0 and V != 0 in place of the method's marker.

    Returns
    -------
    matplotlib.figure.Figure
        One log-log panel. Solid lines: the chosen error against the midpoint
        reference; dashed lines with open markers: norm drift (if
        ``show_norm_drift``). The dotted line is error = tol (if
        ``show_tol_guide``), the dashed line the 4 s.f. threshold and the grey
        band (if ``show_reference_band``) the range from the reference's
        truncation estimate alone to truncation plus round-off.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=tuple(plot_cfg["figsize"]))
    else:
        fig = cast(Figure, ax.get_figure())
    methods = list(plot_cfg["methods"])
    # (key, marker, colour, line style, label) of each drawn series.
    drawn: list[tuple[str, str, str, str, str]] = []
    if series is None:
        drawn = [(m, plot_cfg["markers"][m], plot_cfg["colours"][m], "-",
                  plot_cfg["error_label"].format(method=m)) for m in methods]
    else:
        for key, info in series.items():
            if info["method"] in methods:
                is_v0 = info["v_mhz"] == 0.0
                style = plot_cfg.get("linestyle_v0", "-") if is_v0 else "-"
                marker = plot_cfg["markers"][info["method"]]
                if "marker_v0" in plot_cfg and "marker_v" in plot_cfg:
                    marker = plot_cfg["marker_v0"] if is_v0 else plot_cfg["marker_v"]
                drawn.append((key, marker, plot_cfg["profile_colours"][info["profile"]],
                              style, info["label"]))
    if plot_cfg["show_tol_guide"]:
        all_tols = np.concatenate([tolerances[key] for key, *_ in drawn])
        span = np.array([all_tols.min(), all_tols.max()])
        ax.loglog(span, span, color="black", linestyle=":", linewidth=0.8,
                  label=plot_cfg["guide_label"])
    # Optional styling (defaults reproduce the standalone figure): plot only every
    # marker_every-th tolerance, and give markers an edge of edge_width points in edge_colour.
    every = int(plot_cfg.get("marker_every", 1))
    edge: dict[str, Any] = {}
    if "edge_width" in plot_cfg:
        edge = {"markeredgecolor": tuple(plot_cfg["edge_colour"]),
                "markeredgewidth": float(plot_cfg["edge_width"])}
    for key, m, c, style, label in drawn:
        scan = scans[key]
        ms = plot_cfg["markersize"]
        ax.loglog(*thin_points(tolerances[key], scan[f"{metric}_error"], every), color=c, marker=m,
                  markersize=ms, linewidth=1.0, linestyle=style, **edge, label=label)
        if plot_cfg["show_norm_drift"]:
            ax.loglog(tolerances[key], scan["norm_drift"], color=c, marker=m, markersize=ms,
                      markerfacecolor="white", linestyle="--", linewidth=0.7,
                      label=f"{label} norm drift")
    ax.axhline(threshold, color=plot_cfg["colour_threshold"], linestyle="--", linewidth=0.8,
               label=plot_cfg["threshold_label"])
    if plot_cfg["show_reference_band"]:
        truncation, roundoff = reference_error
        ax.axhspan(truncation, truncation + roundoff, color=plot_cfg["colour_reference"],
                   alpha=0.3, linewidth=0, label=plot_cfg["reference_label"])
    ax.set_xlabel(plot_cfg["xlabel"])
    ax.set_ylabel(plot_cfg["ylabel"][metric])
    if plot_cfg["invert_x"]:
        ax.invert_xaxis()   # tighter tolerance to the right
    ax.legend(loc=plot_cfg["legend_loc"], fontsize=plot_cfg["legend_fontsize"])
    return fig


def tolerance_grid(integ: dict[str, Any], method: str) -> RealArray:
    """Return the scanned rtol = atol values of one method (dimensionless)."""
    lo, hi = integ["log10_tol"][method]
    n = int(round(abs(hi - lo) * int(integ["points_per_decade"]))) + 1
    return np.logspace(lo, hi, n)


def run_cases(cfg: dict[str, Any], config_path: Path) -> None:
    """Run the reference and tolerance scans for every entry of ``[[cases]]``.

    Each case (sweep profile and V) gets its own fine-step Trotter reference,
    with the sampling rule ``[reference] method``, and its own tolerance scans.
    The arrays are saved as ``case{i}_{method}_{key}`` and the per-case
    reference error estimates and thresholds as the ``cases`` metadata, which
    :func:`load_case_scans` reads back.

    Parameters
    ----------
    cfg : dict
        The full config, with a ``[[cases]]`` list of tables with ``label``,
        ``profile`` and ``v_mhz`` (V / 2pi, in MHz).
    config_path : pathlib.Path
        Path of the config, stored with the data.
    """
    ref_sample = str(cfg["reference"].get("method", "midpoint"))
    metric = cfg["criterion"]["metric"]
    n_sig = int(cfg["criterion"]["n_sig"])
    integ = cfg["integrators"]
    arrays: dict[str, Any] = {}
    meta_cases: list[dict[str, Any]] = []
    for i, case in enumerate(cfg["cases"]):
        h, t_max = build_hamiltonian(cfg, case)
        ref_times, ref_pops, ref_errors = midpoint_reference(
            h, t_max, int(cfg["reference"]["steps"]), ref_sample
        )
        p_ref_final = float(ref_pops[-1, 1])
        thresholds = {"trajectory": 0.5 * 10.0**-n_sig, "bell_trajectory": 0.5 * 10.0**-n_sig,
                      "final": sig_fig_tolerance(p_ref_final, n_sig)}
        if metric not in thresholds:
            raise ValueError(f"metric must be one of {sorted(thresholds)}, got {metric!r}.")
        trunc, rnd = ref_errors[metric]
        print(f"=== {case['label']} === {ref_sample} reference ({metric}): "
              f"truncation ~{trunc:.2e}, round-off ~{rnd:.2e}")
        for method in integ["methods"]:
            tols = tolerance_grid(integ, method)
            scan = tolerance_scan(h, t_max, method, tols, ref_times, ref_pops, int(integ["n_eval"]))
            arrays[f"case{i}_{method}_tol"] = tols
            for key, values in scan.items():
                arrays[f"case{i}_{method}_{key}"] = values
            errs = scan[f"{metric}_error"]
            passing = tols[errs <= thresholds[metric]]
            print(f"  {method}: {metric} error {errs.max():.2e} (tol {tols[0]:.0e}) to "
                  f"{errs.min():.2e}; loosest passing tol "
                  + (f"{passing.max():.1e}" if passing.size else "none"))
        meta_cases.append({"label": case["label"], "profile": case["profile"],
                           "v_mhz": float(case["v_mhz"]), "p_ref_final": p_ref_final,
                           "reference_error_estimates": ref_errors, "thresholds": thresholds})

    save_results(
        cfg["output"]["data"], arrays,
        metadata={"config_path": str(config_path), "config": cfg, "cases": meta_cases},
    )
    tolerances, scans, series, threshold, ref_band = load_case_scans(cfg["output"]["data"])
    use_style()
    fig = plot_scan(tolerances, scans, metric, threshold, ref_band, cfg["plot"], series=series)
    pdf_path, _ = save_figure(fig, cfg["output"]["figure"])
    print(f"Wrote {pdf_path} and {cfg['output']['data']}.npz")


def load_case_scans(
    path: str,
) -> tuple[dict[str, RealArray], dict[str, dict[str, RealArray]], dict[str, dict[str, Any]],
           float, tuple[float, float]]:
    """Read multi-case output of :func:`run_cases` in the form :func:`plot_scan` takes.

    Parameters
    ----------
    path : str
        Path (stem) of the saved data.

    Returns
    -------
    tolerances : dict of str to numpy.ndarray
        rtol = atol values per series (dimensionless); a series is one
        (case, method) pair, keyed ``"{label} | {method}"``.
    scans : dict of str to dict of str to numpy.ndarray
        Saved errors per series, keyed as in :func:`tolerance_scan`.
    series : dict of str to dict
        ``method``, ``profile``, ``v_mhz`` (MHz) and ``label`` per series.
    threshold : float
        4 s.f. threshold of the saved metric (dimensionless); the largest
        over cases (they differ only for the ``final`` metric).
    reference_band : tuple of float
        (truncation, round-off) such that the band from the smallest
        truncation estimate to the largest truncation + round-off over the
        cases' references is (truncation, truncation + round-off).

    Raises
    ------
    ValueError
        If the data were not written by :func:`run_cases`.
    """
    arrays, meta = load_results(path)
    if "cases" not in meta:
        raise ValueError(f"{path} holds single-case data; it has no 'cases' metadata.")
    metric = str(meta["config"]["criterion"]["metric"])
    tolerances: dict[str, RealArray] = {}
    scans: dict[str, dict[str, RealArray]] = {}
    series: dict[str, dict[str, Any]] = {}
    for i, case in enumerate(meta["cases"]):
        for method in meta["config"]["integrators"]["methods"]:
            key = f"{case['label']} | {method}"
            prefix = f"case{i}_{method}_"
            tolerances[key] = arrays[f"{prefix}tol"]
            scans[key] = {k[len(prefix):]: v for k, v in arrays.items()
                          if k.startswith(prefix) and k != f"{prefix}tol"}
            series[key] = {"method": method, "profile": case["profile"],
                           "v_mhz": float(case["v_mhz"]), "label": f"{method}, {case['label']}"}
    bands = [case["reference_error_estimates"][metric] for case in meta["cases"]]
    lower = min(float(t) for t, _ in bands)
    upper = max(float(t) + float(r) for t, r in bands)
    threshold = max(float(case["thresholds"][metric]) for case in meta["cases"])
    return tolerances, scans, series, threshold, (lower, upper - lower)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the reference and the tolerance scans, save the data and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    np.random.seed(int(cfg["seed"]))  # fixed seed (nothing here is random yet)
    if "cases" in cfg:
        run_cases(cfg, args.config)
        return

    h, t_max = build_hamiltonian(cfg)
    ref_sample = str(cfg["reference"].get("method", "midpoint"))   # sampling rule of the reference
    ref_times, ref_pops, ref_errors = midpoint_reference(
        h, t_max, int(cfg["reference"]["steps"]), ref_sample
    )
    metric = cfg["criterion"]["metric"]
    n_sig = int(cfg["criterion"]["n_sig"])
    thresholds = {"trajectory": 0.5 * 10.0**-n_sig, "bell_trajectory": 0.5 * 10.0**-n_sig,
                  "final": sig_fig_tolerance(float(ref_pops[-1, 1]), n_sig)}
    if metric not in thresholds:
        raise ValueError(f"metric must be one of {sorted(thresholds)}, got {metric!r}.")
    for name, (trunc, rnd) in ref_errors.items():
        print(f"{ref_sample} reference ({name}): truncation ~{trunc:.2e}, round-off ~{rnd:.2e}")
    # The same reference's error for other sweep profiles (same drive, V and steps), for
    # figures that compare against those references, e.g. panel (a) of convergence_panels.
    errors_by_profile: dict[str, dict[str, tuple[float, float]]] = {}
    for profile in cfg["reference"]["error_profiles"]:
        if profile == cfg["sweep"]["profile"]:
            errors_by_profile[profile] = ref_errors
            continue
        other = {**cfg, "sweep": {**cfg["sweep"], "profile": profile}}
        h_other, _ = build_hamiltonian(other)
        _, _, errors_by_profile[profile] = midpoint_reference(
            h_other, t_max, int(cfg["reference"]["steps"]), ref_sample
        )
        trunc, rnd = errors_by_profile[profile][metric]
        print(f"{ref_sample} reference, {profile} sweep ({metric}): truncation ~{trunc:.2e}, "
              f"round-off ~{rnd:.2e}")

    integ = cfg["integrators"]
    tolerances: dict[str, RealArray] = {}
    scans: dict[str, dict[str, RealArray]] = {}
    arrays: dict[str, Any] = {}
    for method in integ["methods"]:
        tolerances[method] = tolerance_grid(integ, method)
        scans[method] = tolerance_scan(h, t_max, method, tolerances[method], ref_times,
                                       ref_pops, int(integ["n_eval"]))
        arrays[f"{method}_tol"] = tolerances[method]
        for key, values in scans[method].items():
            arrays[f"{method}_{key}"] = values
        print(f"=== {method} ===")
        sc = scans[method]
        for i, tol in enumerate(tolerances[method]):
            print(f"  tol {tol:.1e}: trajectory {sc['trajectory_error'][i]:.2e}, "
                  f"bell {sc['bell_trajectory_error'][i]:.2e}, "
                  f"final {sc['final_error'][i]:.2e}, norm drift {sc['norm_drift'][i]:.2e}, "
                  f"nfev {int(sc['n_function_evaluations'][i])}")

    save_results(
        cfg["output"]["data"], arrays,
        metadata={"config_path": str(args.config), "config": cfg,
                  "p_ref_final": float(ref_pops[-1, 1]),
                  "reference_error_estimates": ref_errors,
                  "reference_error_estimates_by_profile": errors_by_profile,
                  "thresholds": thresholds},
    )
    use_style()
    fig = plot_scan(tolerances, scans, metric, thresholds[metric], ref_errors[metric], cfg["plot"])
    pdf_path, _ = save_figure(fig, cfg["output"]["figure"])
    print(f"Wrote {pdf_path} and {cfg['output']['data']}.npz")


if __name__ == "__main__":
    main()
