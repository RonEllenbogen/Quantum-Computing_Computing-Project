"""Plot the Bell-state fidelity against time for linear and cubic detuning sweeps.

Two atoms start in |00> and are driven with constant Rabi frequency Omega while
the detuning is swept from -Delta_max to +Delta_max in t_max, either linearly or
with the cubic profile of handbook Fig. 5.2. For each van der Waals shift V from
0 to V_max the time-dependent Hamiltonian of handbook Eq. (5.4) is propagated
with Eq. (5.7), and the fidelity of the Bell state |Psi+> = (|0r> + |r0>) / sqrt(2),
F(t) = |<Psi+|Psi(t)>|^2, is recorded.

The figure has the linear sweep on the left and the cubic sweep on the right
(sharing the fidelity axis), with V = 0 in blue and V > 0 in red (opacity
increasing with V), in the style of the P(|Psi+>) panel of ``detuning_sweep.py``.
Profiles listed in the optional ``[reuse]`` table of the config are not
recomputed: their data are loaded from the output of the script that produced
them, after checking that the stored parameters match this config. The other
profiles are computed here, and their time-step error is estimated by step
doubling.

At t_max = 1 us neither sweep is adiabatic (see ``sweep_profiles.py``), so the
final fidelity depends on the pulse area as well as on adiabatic following.

Usage
-----
If the config reuses data (``[reuse]``), run the producing script first; then

    uv run python scripts/sweep_bell_fidelity.py --config configs/sweep_bell_fidelity.toml
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from rydberg.config import load_config
from rydberg.evolution.trotter import evolve_trotter
from rydberg.io import load_results, save_results
from rydberg.plotting import math_tick_labels, save_figure, use_style
from rydberg.protocols import SWEEP_PROFILES, DetuningProfile, detuning_sweep_hamiltonian
from rydberg.states import KET_00, PSI_PLUS, overlap_mod_squared
from rydberg.units import mhz_to_angular

DEFAULT_CONFIG = Path("configs/sweep_bell_fidelity.toml")

RealArray = NDArray[np.float64]


def bell_fidelity(
    omega: float,
    detuning: DetuningProfile,
    phi: float,
    v: float,
    t_max: float,
    n_steps: int,
    sample: str,
) -> tuple[RealArray, RealArray]:
    """Evolve |00> through one sweep and return the Bell-state fidelity.

    Parameters
    ----------
    omega : float
        Rabi frequency Omega, in rad/us.
    detuning : callable
        Detuning profile Delta(t), us -> rad/us.
    phi : float
        Laser phase, in rad.
    v : float
        Van der Waals shift V, in rad/us.
    t_max : float
        Sweep duration, in us.
    n_steps : int
        Number of Trotter steps (dt = t_max / n_steps).
    sample : str
        Sampling rule passed to :func:`evolve_trotter`.

    Returns
    -------
    times : numpy.ndarray, shape (n_steps + 1,)
        Times, in us.
    fidelity : numpy.ndarray, shape (n_steps + 1,)
        |<Psi+|Psi(t)>|^2 (dimensionless).
    """
    h = detuning_sweep_hamiltonian(omega, detuning, phi, v)
    times, states = evolve_trotter(
        h, KET_00, t_max, t_max / n_steps, sample=sample, vectorised=True  # type: ignore[arg-type]
    )
    return times, np.asarray(overlap_mod_squared(states, PSI_PLUS), dtype=np.float64)


def compute_fidelity(
    omega: float,
    detuning: DetuningProfile,
    phi: float,
    v_values: RealArray,
    t_max: float,
    numerics: dict[str, Any],
    n_saved_times: int,
) -> tuple[RealArray, RealArray, float]:
    """Return F(t) for each V and a step-doubling error estimate.

    Parameters
    ----------
    omega : float
        Rabi frequency Omega, in rad/us.
    detuning : callable
        Detuning profile Delta(t), us -> rad/us.
    phi : float
        Laser phase, in rad.
    v_values : numpy.ndarray, shape (n_v,)
        Van der Waals shifts V, in rad/us.
    t_max : float
        Sweep duration, in us.
    numerics : dict
        The ``[numerics]`` table: ``n_steps``, ``sample``, ``check_factor``.
    n_saved_times : int
        Number of evenly spaced output times; (n_saved_times - 1) must divide
        ``n_steps / check_factor``.

    Returns
    -------
    times : numpy.ndarray, shape (n_saved_times,)
        Output times, in us.
    fidelity : numpy.ndarray, shape (n_v, n_saved_times)
        Bell-state fidelity (dimensionless).
    max_step_change : float
        max over V and output times of |F(dt) - F(check_factor dt)|
        (dimensionless). With check_factor = 2 the error at dt is about this
        change for the O(dt) left-point rule, and about a third of it for
        the O(dt^2) midpoint rule.

    Raises
    ------
    ValueError
        If the output grid does not fit the coarse step grid.
    """
    n_steps = int(numerics["n_steps"])
    factor = int(numerics["check_factor"])
    if n_steps % factor or (n_steps // factor) % (n_saved_times - 1):
        raise ValueError("n_saved_times - 1 must divide n_steps / check_factor.")
    stride = n_steps // (n_saved_times - 1)
    coarse_stride = stride // factor

    fidelity = np.empty((v_values.size, n_saved_times))
    max_change = 0.0
    for i, v in enumerate(v_values):
        times, fine = bell_fidelity(
            omega, detuning, phi, float(v), t_max, n_steps, numerics["sample"]
        )
        _, coarse = bell_fidelity(
            omega, detuning, phi, float(v), t_max, n_steps // factor, numerics["sample"]
        )
        fidelity[i] = fine[::stride]
        max_change = max(max_change, float(np.max(np.abs(fidelity[i] - coarse[::coarse_stride]))))
    return times[::stride], fidelity, max_change


def load_reusable(
    profile: str, path: str, cfg: dict[str, Any], v_values: RealArray
) -> tuple[RealArray, RealArray, float]:
    """Load the fidelity of a sweep from ``detuning_sweep.py`` output.

    Parameters
    ----------
    profile : str
        Sweep profile the data must have been computed with.
    path : str
        Path (stem) of the ``save_results`` output to reuse.
    cfg : dict
        This script's config; the stored parameters must agree with it.
    v_values : numpy.ndarray, shape (n_v,)
        Van der Waals shifts V expected, in rad/us.

    Returns
    -------
    times : numpy.ndarray, shape (n_times,)
        Times, in us.
    fidelity : numpy.ndarray, shape (n_v, n_times)
        Bell-state fidelity (dimensionless).
    max_step_change : float
        The stored step-doubling estimate (dimensionless).

    Raises
    ------
    ValueError
        If the stored data were computed with different parameters.
    """
    arrays, meta = load_results(path)
    stored = meta["config"]
    # Every parameter that changes the curves must agree; otherwise the data
    # are not those this config describes.
    expected = {
        ("sweep", "profile"): profile,
        ("sweep", "delta_max_mhz"): cfg["sweep"]["delta_max_mhz"],
        ("sweep", "t_max_us"): cfg["sweep"]["t_max_us"],
        ("drive", "omega_mhz"): cfg["drive"]["omega_mhz"],
        ("drive", "phi"): cfg["drive"]["phi"],
        ("numerics", "sample"): cfg["numerics"]["sample"],
        ("numerics", "n_steps"): cfg["numerics"]["n_steps"],
        ("output", "n_saved_times"): cfg["output"]["n_saved_times"],
    }
    mismatches = [
        f"{table}.{key}: stored {stored[table][key]!r}, expected {value!r}"
        for (table, key), value in expected.items()
        if stored[table][key] != value
    ]
    if mismatches or not np.allclose(arrays["v"], v_values):
        raise ValueError(
            f"Cannot reuse {path}: " + "; ".join(mismatches or ["V grid differs"])
        )
    return (
        arrays["times_us"],
        arrays["p_psi_plus"],
        float(meta["summary"]["max_step_doubling_change"]),
    )


def plot_fidelity(
    times: RealArray,
    v_values: RealArray,
    fidelities: dict[str, RealArray],
    plot_cfg: dict[str, Any],
) -> Figure:
    """Plot P(|Psi+>)(t) for each V, one panel per sweep profile, side by side.

    The panels share the P(|Psi+>) axis. They carry panel labels
    (``plot_cfg["panel_labels"]``) but no titles or legend: opacity encodes V
    (blue is V = 0), and the sweep of each panel is stated in the figure
    caption.

    Parameters
    ----------
    times : numpy.ndarray, shape (n_times,)
        Times, in us.
    v_values : numpy.ndarray, shape (n_v,)
        Van der Waals shifts V, in rad/us.
    fidelities : dict of str to numpy.ndarray
        Fidelity (dimensionless) of shape (n_v, n_times) per profile, in the
        order the panels are drawn (left to right).
    plot_cfg : dict
        The ``[plot]`` table of the config. Only every ``v_stride``-th V is
        drawn; choose it so that the largest V is still included.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, with one panel per profile.
    """
    fig, axes = plt.subplots(
        1, len(fidelities), sharey=True, figsize=tuple(plot_cfg["figsize"])
    )
    v_max = float(np.max(v_values))
    alpha_min = float(plot_cfg["alpha_min"])
    stride = int(plot_cfg["v_stride"])  # thin the curves for legibility; data are unchanged
    for ax, (profile, fidelity), panel_label in zip(
        axes, fidelities.items(), plot_cfg["panel_labels"], strict=True
    ):
        ax.text(*plot_cfg["panel_label_xy"], panel_label, transform=ax.transAxes,
                ha="left", va="top")
        for v, curve in zip(v_values[::stride], fidelity[::stride], strict=True):
            if v == 0.0:
                ax.plot(times, curve, color=plot_cfg["colour_v0"],
                        linewidth=plot_cfg["linewidth_v0"], zorder=3)
            else:
                alpha = alpha_min + (1.0 - alpha_min) * v / v_max
                ax.plot(times, curve, color=plot_cfg["colour_v"], alpha=alpha,
                        linewidth=plot_cfg["linewidth_v"], zorder=2)
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.set_xlabel(r"$t$ ($\mu$s)")
        # "0", "0.5", "1" rather than "0.0", "1.0": keeps the gap between panels clear.
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter("{x:g}")

    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel(r"$P_{|\Psi^+\rangle}$")
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Compute (or reuse) the fidelities, save the data and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    np.random.seed(int(cfg["seed"]))  # fixed seed (nothing here is random yet)

    omega = mhz_to_angular(float(cfg["drive"]["omega_mhz"]))
    phi = float(cfg["drive"]["phi"])
    delta_max = mhz_to_angular(float(cfg["sweep"]["delta_max_mhz"]))
    t_max = float(cfg["sweep"]["t_max_us"])
    v_values = np.asarray(
        mhz_to_angular(
            np.linspace(
                cfg["interaction"]["v_min_mhz"],
                cfg["interaction"]["v_max_mhz"],
                cfg["interaction"]["n_v"],
            )
        ),
        dtype=np.float64,
    )

    fidelities: dict[str, RealArray] = {}
    max_changes: dict[str, float] = {}
    reused: dict[str, str] = {}
    times = np.empty(0)
    for profile in cfg["sweep"]["profiles"]:
        if profile in cfg.get("reuse", {}):
            reused[profile] = cfg["reuse"][profile]
            times, fidelities[profile], max_changes[profile] = load_reusable(
                profile, reused[profile], cfg, v_values
            )
        else:
            shape = SWEEP_PROFILES[profile]
            times, fidelities[profile], max_changes[profile] = compute_fidelity(
                omega, lambda t, shape=shape: shape(t, delta_max, t_max), phi, v_values,
                t_max, cfg["numerics"], int(cfg["output"]["n_saved_times"]),
            )

    i_vmax = int(np.argmax(v_values))
    summary = {
        "reused": reused,
        "max_step_doubling_change": max_changes,
        "final_fidelity_v_min": {p: float(f[0, -1]) for p, f in fidelities.items()},
        "final_fidelity_v_max": {p: float(f[i_vmax, -1]) for p, f in fidelities.items()},
    }
    save_results(
        cfg["output"]["data"],
        {"times_us": times, "v": v_values, **{f"fidelity_{p}": f for p, f in fidelities.items()}},
        metadata={"config_path": str(args.config), "config": cfg, "summary": summary},
    )

    for profile in fidelities:
        source = f"reused from {reused[profile]}" if profile in reused else "computed here"
        print(f"{profile} ({source}): max step-doubling change {max_changes[profile]:.2e}; "
              f"final F at V = {cfg['interaction']['v_min_mhz']} MHz: "
              f"{summary['final_fidelity_v_min'][profile]:.6f}, "
              f"at V/2pi = {cfg['interaction']['v_max_mhz']} MHz: "
              f"{summary['final_fidelity_v_max'][profile]:.6f}")

    use_style()
    use_style(cfg["plot"]["style"])  # poster overrides on top of the publication style
    fig = plot_fidelity(times, v_values, fidelities, cfg["plot"])
    if cfg["plot"]["math_tick_labels"]:
        math_tick_labels(fig)   # tick numbers in the poster's maths font
    pdf_path, _ = save_figure(fig, cfg["output"]["figure"])
    print(f"Wrote {pdf_path} and {cfg['output']['data']}.npz")


if __name__ == "__main__":
    main()
