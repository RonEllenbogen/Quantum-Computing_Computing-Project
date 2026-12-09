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
| `sweep_bell_fidelity.py` | `configs/sweep_bell_fidelity.toml` | `results/figures/sweep_bell_fidelity.{pdf,png}` | Poster (reuses `detuning_sweep` data; run it first) |
| `timestep_convergence_bell.py` | `configs/timestep_convergence_bell.toml` | `results/figures/timestep_convergence_bell.{pdf,png}` | Poster (reads `timestep_convergence` data; run it first) |

Every script that produces data sets a fixed random seed from the `seed` key of
its config. Nothing is random at present, so the seed only guards future changes.

Extension scripts live in `scripts/extension/` with configs in `configs/extension/`.
