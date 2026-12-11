"""Show the Bell-state population trajectory converging as the Trotter time step shrinks.

The cubic detuning sweep of handbook Fig. 5.2 is propagated with Eq. (5.7) for
several step sizes dt = t_max / n. The top panel shows
P_Psi+(t) = |<Psi+|Psi(t)>|^2 for each dt with a fine midpoint reference; on a
linear scale the finer runs cannot be told apart from the reference. The bottom
panel shows |P_Psi+(t; dt) - P_ref(t)| on a log scale, which shows how far each
run is from the reference over the whole sweep and when it meets the
4 significant-figure threshold.

Errors are compared at the coarse-grid times, each of which is a point of the
reference grid, so no interpolation enters. The reference and the scan of
dt are those of ``timestep_convergence.py``, which validates the reference
against an adaptive Runge-Kutta solver (see also ``rk_tolerance_convergence.py``).

Usage
-----
    uv run python scripts/trajectory_convergence.py --config configs/trajectory_convergence.toml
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
from rydberg.convergence import subsample_to_grid
from rydberg.evolution.trotter import evolve_trotter
from rydberg.io import save_results
from rydberg.plotting import save_figure, use_style
from rydberg.protocols import SWEEP_PROFILES, TimeDependentHamiltonian, detuning_sweep_hamiltonian
from rydberg.states import KET_00, PSI_PLUS, overlap_mod_squared
from rydberg.units import mhz_to_angular

DEFAULT_CONFIG = Path("configs/trajectory_convergence.toml")

RealArray = NDArray[np.float64]


def build_hamiltonian(cfg: dict[str, Any]) -> tuple[TimeDependentHamiltonian, float]:
    """Return the vectorised sweep Hamiltonian H(t) (rad/us) and t_max (us)."""
    sweep = cfg["sweep"]
    omega = mhz_to_angular(float(cfg["drive"]["omega_mhz"]))
    delta_max = mhz_to_angular(float(sweep["delta_max_mhz"]))
    t_max = float(sweep["t_max_us"])
    v = mhz_to_angular(float(sweep["v_mhz"]))
    shape = SWEEP_PROFILES[sweep["profile"]]
    h = detuning_sweep_hamiltonian(
        omega, lambda t: shape(t, delta_max, t_max), float(cfg["drive"]["phi"]), v
    )
    return h, t_max


def bell_population(
    h: TimeDependentHamiltonian, t_max: float, n_steps: int, sample: str
) -> tuple[RealArray, RealArray]:
    """Return times (us) and P_Psi+(t) (dimensionless) for ``n_steps`` Trotter steps from |00>."""
    times, states = evolve_trotter(
        h, KET_00, t_max, t_max / n_steps, sample=sample, vectorised=True  # type: ignore[arg-type]
    )
    return times, np.asarray(overlap_mod_squared(states, PSI_PLUS), dtype=np.float64)


def dt_label(dt: float) -> str:
    """Return a mathtext label for a step size dt in us, e.g. 10^-3 us."""
    exponent = int(np.floor(np.log10(dt) + 1e-9))
    mantissa = dt / 10.0**exponent
    if np.isclose(mantissa, 1.0):
        return rf"$\delta t = 10^{{{exponent}}}$ $\mu$s"
    return rf"$\delta t = {mantissa:.2g}\times10^{{{exponent}}}$ $\mu$s"


def plot_trajectories(
    runs: list[tuple[float, RealArray, RealArray, RealArray]],
    reference: tuple[RealArray, RealArray],
    threshold: float,
    plot_cfg: dict[str, Any],
) -> Figure:
    """Plot P_Psi+(t) and its error against time for each step size.

    Parameters
    ----------
    runs : list of tuple
        (dt in us, times in us, P_Psi+, |P_Psi+ - P_ref|) per step size.
    reference : tuple of numpy.ndarray
        Reference times (us) and P_Psi+.
    threshold : float
        4 s.f. population threshold (dimensionless).
    plot_cfg : dict
        The ``[plot]`` table of the config.

    Returns
    -------
    matplotlib.figure.Figure
        Two panels sharing the time axis: (a) populations, (b) errors on a log
        scale with the 4 s.f. threshold. Zero errors (at t = 0) are not drawn.
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=tuple(plot_cfg["figsize"]), sharex=True,
        gridspec_kw={"height_ratios": plot_cfg["height_ratios"]},
    )
    lw = plot_cfg["linewidth"]
    for (dt, times, pop, err), colour in zip(runs, plot_cfg["colours"], strict=True):
        top.plot(times, pop, color=colour, linewidth=lw, label=dt_label(dt))
        keep = err > 0
        bottom.semilogy(times[keep], err[keep], color=colour, linewidth=lw)
    top.plot(*reference, color=plot_cfg["colour_reference"], linestyle="--",
             linewidth=plot_cfg["reference_linewidth"], label=plot_cfg["reference_label"])
    bottom.axhline(threshold, color=plot_cfg["colour_threshold"], linestyle="--", linewidth=0.8,
                   label=plot_cfg["threshold_label"])
    bottom.set_ylim(bottom=float(plot_cfg["error_floor"]))
    top.set_ylabel(r"$P_{|\Psi^+\rangle}(t)$")
    bottom.set_ylabel(r"$|P_{|\Psi^+\rangle}(t) - P_{\rm ref}(t)|$")
    bottom.set_xlabel(r"Time $t$ ($\mu$s)")
    top.set_title("(a)", loc="left")
    bottom.set_title("(b)", loc="left")
    top.legend(loc="upper left", fontsize=plot_cfg["legend_fontsize"])
    bottom.legend(loc="upper right", fontsize=plot_cfg["legend_fontsize"])
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Run the reference and the coarse runs, save the data and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    np.random.seed(int(cfg["seed"]))  # fixed seed (nothing here is random yet)

    num = cfg["numerics"]
    h, t_max = build_hamiltonian(cfg)
    n_ref = int(num["reference_steps"])
    ref_times, ref_pop = bell_population(h, t_max, n_ref, "midpoint")
    threshold = 0.5 * 10.0 ** -int(num["n_sig"])

    runs: list[tuple[float, RealArray, RealArray, RealArray]] = []
    arrays: dict[str, Any] = {}
    summary = []
    for n in (int(s) for s in num["steps"]):
        if n_ref % n:
            raise ValueError(f"step count {n} must divide reference_steps = {n_ref}.")
        times, pop = bell_population(h, t_max, n, num["sample"])
        err = np.abs(pop - np.asarray(subsample_to_grid(ref_times, ref_pop, times), dtype=np.float64))
        dt = t_max / n
        runs.append((dt, times, pop, err))
        arrays[f"n{n}_times_us"], arrays[f"n{n}_p_psi_plus"], arrays[f"n{n}_error"] = times, pop, err
        summary.append({"n_steps": n, "dt_us": dt, "max_error": float(err.max()),
                        "final_error": float(err[-1]), "passes": bool(err.max() <= threshold)})
        print(f"n = {n:7d} (dt = {dt:.0e} us): max |dP| = {err.max():.2e}, "
              f"final |dP| = {err[-1]:.2e}, 4 s.f. {'pass' if err.max() <= threshold else 'fail'}")

    save_results(
        cfg["output"]["data"], arrays,
        metadata={"config_path": str(args.config), "config": cfg, "threshold": threshold,
                  "runs": summary},
    )
    use_style()
    stride = n_ref // max(int(s) for s in num["steps"])   # thin the reference for plotting
    fig = plot_trajectories(runs, (ref_times[::stride], ref_pop[::stride]), threshold, cfg["plot"])
    pdf_path, _ = save_figure(fig, cfg["output"]["figure"])
    print(f"Wrote {pdf_path} and {cfg['output']['data']}.npz")


if __name__ == "__main__":
    main()
