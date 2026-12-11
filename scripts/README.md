# Scripts

Every result presented in the report, poster or slides is produced by a script
in this folder. Each script reads its parameters from the matching TOML file in
`configs/`, writes raw data to `results/data/` (via `rydberg.io`) and figures to
`results/figures/` (via `rydberg.plotting`).

Run a single script with

```bash
uv run python scripts/<name>.py --config configs/<name>.toml
```

or all of them with `make figures`.

| Script | Config | Output | Used in |
|---|---|---|---|
| `blockade_dynamics.py` | `configs/blockade_dynamics.toml` | `results/figures/blockade_dynamics.{pdf,png}` | Report Fig. TBD, poster |
| `analytic_residuals.py` | `configs/analytic_residuals.toml` | `results/figures/analytic_residuals.{pdf,png}` | Report Fig. TBD (validation) |
| `detuning_sweep.py` | `configs/detuning_sweep.toml` | `results/figures/detuning_sweep.{pdf,png}` | Report Fig. TBD, poster |
| `sweep_profiles.py` | `configs/sweep_profiles.toml` | `results/figures/sweep_profiles.{pdf,png}` | Report Fig. TBD |
| `timestep_convergence.py` | `configs/timestep_convergence.toml` | `results/figures/timestep_convergence.{pdf,png}` | Report Fig. TBD (validation) |
| `sweep_bell_fidelity.py` | `configs/sweep_bell_fidelity.toml` | `results/figures/sweep_bell_fidelity.{pdf,png}` | Poster (left-point stepping, dt = 1e-5 us; computes both sweeps) |
| `timestep_convergence_bell.py` | `configs/timestep_convergence_bell.toml` | `results/figures/timestep_convergence_bell.{pdf,png}` | Poster (reads `timestep_convergence` data; run it first) |
| `rk_tolerance_convergence.py` | `configs/rk_tolerance_convergence.toml` | `results/figures/rk_tolerance_convergence.{pdf,png}` | Poster (validation of the Runge-Kutta cross-check) |
| `trajectory_convergence.py` | `configs/trajectory_convergence.toml` | `results/figures/trajectory_convergence.{pdf,png}` | Poster (validation) |
| `convergence_panels.py` | `configs/convergence_panels.toml` | `results/figures/convergence_panels.{pdf,png}` | Poster (reads `timestep_convergence` and `rk_tolerance_convergence` data; run them first) |
| `convergence_panels.py` | `configs/convergence_panels_leftref.toml` | `results/figures/convergence_panels_leftref.{pdf,png}` | Poster: left-point runs against a left-point reference, for the four Fig. 1 cases (linear and cubic, V = 0 and 100 MHz); run `timestep_convergence.py` and `rk_tolerance_convergence.py` with their `*_leftref.toml` configs first |
| `sweep_bell_overlay.py` | `configs/sweep_bell_overlay.toml` | `results/figures/sweep_bell_endpoints.{pdf,png}`, `results/figures/sweep_bell_families.{pdf,png}` | Poster candidates (reads `sweep_bell_fidelity` data; run it first) |

Every script that produces data sets a fixed random seed from the `seed` key of
its config. Nothing is random at present, so the seed only guards future changes.

Extension scripts live in `scripts/extension/` with configs in `configs/extension/`.
