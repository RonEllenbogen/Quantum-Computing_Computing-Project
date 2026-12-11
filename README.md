# Quantum dynamics and quantum computing with Rydberg atoms

[![CI](https://github.com/RonEllenbogen/Quantum-Computing_Computing-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/RonEllenbogen/Quantum-Computing_Computing-Project/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains my numerical simulation of two driven, interacting
Rydberg-atom qubits. Each atom is modelled as a two-level system with a ground
state $|0\rangle$ and a Rydberg state $|r\rangle$, coupled by a laser. When both
atoms are excited, the strong van der Waals interaction shifts the doubly
excited state out of resonance. This is the *Rydberg blockade*, the mechanism
behind entangling gates in neutral-atom quantum computers. I solve the
time-dependent Schrödinger equation for this system, validate the solvers
against analytic limits and convergence tests, and use them to study blockade
dynamics and adiabatic state preparation.

## Physics background

Under the rotating-wave approximation, a laser with Rabi frequency $\Omega$,
detuning $\Delta$ and phase $\phi$ drives each atom. Two atoms separated by $R$
experience a van der Waals shift $\hbar V = C_6/R^6$ when both are in
$|r\rangle$. In the basis $\{|00\rangle, |0r\rangle, |r0\rangle, |rr\rangle\}$:

$$
\frac{H}{\hbar} = \frac{1}{2}
\begin{pmatrix}
2\Delta & \Omega e^{-i\phi} & \Omega e^{-i\phi} & 0 \\
\Omega e^{i\phi} & 0 & 0 & \Omega e^{-i\phi} \\
\Omega e^{i\phi} & 0 & 0 & \Omega e^{-i\phi} \\
0 & \Omega e^{i\phi} & \Omega e^{i\phi} & -2\Delta + 2V
\end{pmatrix}
$$

For $|V| \gg |\Omega|$ the state $|rr\rangle$ is never populated. Starting from
$|00\rangle$, the system then oscillates between $|00\rangle$ and the entangled
Bell state $|\Psi^+\rangle = (|0r\rangle + |r0\rangle)/\sqrt{2}$, with the Rabi
frequency enhanced by $\sqrt{2}$.

## Numerical methods

- **Time-independent Hamiltonians: eigendecomposition.** Diagonalising
  $H = R^\dagger E R$ gives the exact propagator
  $|\Psi(t)\rangle = R^\dagger D(t) R\, |\Psi(0)\rangle$ with
  $D(t) = \mathrm{diag}(e^{-iE_n t})$. I use it for blockade dynamics as a
  function of the interaction strength $V$.
- **Time-dependent Hamiltonians: Trotter–Suzuki stepping.** The state is
  advanced as $|\Psi(t+\delta t)\rangle = e^{-iH(t)\,\delta t}|\Psi(t)\rangle$.
  I use it for adiabatic detuning sweeps such as
  $\Delta(t) = 8\Delta_\text{max}\left[(t - t_\text{max}/2)/t_\text{max}\right]^3$,
  and I determine the step size $\delta t$ needed for a target accuracy
  through a convergence study.

## Repository layout

```
.
├── src/rydberg/        # library code: states, Hamiltonians, propagators, analysis
│   ├── evolution/      # eigendecomposition and Trotter–Suzuki propagators
│   ├── extension/      # extension work
│   └── styles/         # shared Matplotlib style sheet
├── scripts/            # one script per presented result
├── configs/            # one TOML parameter file per script
├── tests/              # unit tests, analytic limits, convergence checks
├── notebooks/          # exploration only
├── results/
│   ├── data/           # raw outputs (.npz + .json metadata, not tracked)
│   └── figures/        # final figures (PDF for LaTeX, PNG for this README)
└── reports/            # LaTeX sources for the report, poster and slides
```

Library code lives in `src/rydberg/`. Every presented result is produced by a
script in `scripts/` that reads a config in `configs/`. Notebooks are for
exploration only.

## Installation and quickstart

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
git clone https://github.com/RonEllenbogen/Quantum-Computing_Computing-Project.git
cd Quantum-Computing_Computing-Project
make setup        # uv sync + pre-commit and nbstripout hooks
make figures      # run every script in scripts/
```

Run a single result with

```bash
uv run python scripts/blockade_dynamics.py --config configs/blockade_dynamics.toml
```

Run `make help` to list all tasks (`test`, `typecheck`, `figures`, `poster`, ...).

## Reproducing results

`make figures` runs every script in dependency order (scripts that only plot
saved data run after the scripts that produce it). The table lists the main
results; [`scripts/README.md`](scripts/README.md) lists every script, config and
output.

| Figure | Script | Config |
|---|---|---|
| Rydberg-blockade dynamics vs $V$ | `scripts/blockade_dynamics.py` | `configs/blockade_dynamics.toml` |
| Residuals against analytic limits | `scripts/analytic_residuals.py` | `configs/analytic_residuals.toml` |
| Adiabatic cubic detuning sweep | `scripts/detuning_sweep.py` | `configs/detuning_sweep.toml` |
| Linear vs cubic sweep profiles | `scripts/sweep_profiles.py` | `configs/sweep_profiles.toml` |
| Time-step convergence | `scripts/timestep_convergence.py` | `configs/timestep_convergence.toml` |
| Bell-state fidelity of the sweeps | `scripts/sweep_bell_fidelity.py`, `scripts/sweep_bell_overlay.py` | `configs/sweep_bell_fidelity.toml`, `configs/sweep_bell_overlay.toml` |
| Trotter–Suzuki vs Runge–Kutta convergence | `scripts/timestep_convergence_bell.py`, `scripts/rk_tolerance_convergence.py`, `scripts/convergence_panels.py` | `configs/*convergence*.toml` |
| Trajectory convergence | `scripts/trajectory_convergence.py` | `configs/trajectory_convergence.toml` |

Each script saves its raw data to `results/data/` with metadata (config, git
commit, timestamp, package version) and its figures to `results/figures/`.

## Testing and validation

A simulation is only useful if it can be trusted, so validation is treated as
a result in its own right:

- **Analytic limits.** Numerical evolution is compared against closed-form
  solutions for non-interacting atoms ($V = 0$) and for perfect blockade
  ($|V| \gg |\Omega|$), and the residuals are reported.
- **Convergence.** The Trotter–Suzuki error is measured as a function of
  $\delta t$ to find the largest step that gives four significant figures.
- **Conservation laws.** Norm conservation, unitarity of the propagators and
  hermiticity of the Hamiltonians are checked in the test suite.

```bash
make test         # full suite with coverage
make test-fast    # skip tests marked slow
```

## Unit conventions

Throughout the code: $\hbar = 1$, **time in μs**, and **frequencies as angular
frequencies in rad/μs**. A Rabi frequency quoted as $\Omega/2\pi = 1$ MHz is
therefore `Omega = 2 * np.pi * 1.0` in the code.

## Status

- [x] Part 1: time-independent Hamiltonian (eigendecomposition propagator,
      blockade dynamics, residuals against both analytic limits).
- [x] Part 2: time-dependent Hamiltonian (Trotter–Suzuki stepping, linear and
      cubic sweeps, time-step convergence, Runge–Kutta cross-check).
- [x] Formative poster.
- [ ] Summative poster (in progress).
- [ ] Extension (to be decided).
- [ ] Report and presentation.

## Results

All figures are produced by the scripts above; PDF versions for LaTeX sit next
to the PNGs in [`results/figures/`](results/figures/).

### Time-independent Hamiltonian

**Rydberg blockade.** Starting from $|00\rangle$ with $\Omega/2\pi = 1$ MHz:
$V = 0$ in blue, $V/2\pi$ up to 100 MHz in red (opacity increasing with $V$).
As $V$ grows, $|rr\rangle$ is suppressed and the atoms oscillate between
$|00\rangle$ and $|\Psi^+\rangle$ at the enhanced frequency $\sqrt{2}\,\Omega$.

<p align="center"><img src="results/figures/blockade_dynamics.png" width="480" alt="Blockade dynamics"></p>

**Validation against analytic limits.** (a) Maximum residual against the
$V = 0$ and perfect-blockade solutions as a function of $V/\Omega$, with fitted
log-log slopes. (b) Residual time traces: the $V = 0$ case agrees to round-off,
while the blockade case shows the expected model error of the blockade
approximation at finite $V$.

<p align="center"><img src="results/figures/analytic_residuals.png" width="480" alt="Analytic residuals"></p>

### Time-dependent Hamiltonian

All runs start in $|00\rangle$ with $\Omega/2\pi = 1$ MHz and sweep the detuning
from $-\Delta_\text{max}$ to $+\Delta_\text{max}$, with
$\Delta_\text{max}/2\pi = 50$ MHz, over $t_\text{max} = 1$ μs.

**Bell-state preparation: linear vs cubic sweep.** Population of
$|\Psi^+\rangle$ for $V = 0$ and $V/2\pi = 100$ MHz, with $\phi = 0$ and
left-point Trotter–Suzuki stepping at $\delta t = 10^{-5}$ μs. Orange curves
are linear sweeps and blue curves are cubic sweeps; dashed curves use $V = 0$
and solid curves use $V/2\pi = 100$ MHz.

<p align="center"><img src="results/figures/sweep_bell_endpoints.png" width="560" alt="Bell-state population for linear and cubic sweeps"></p>

**Numerical accuracy.** Maximum error $\epsilon_\text{max}$ in
$P_{|\Psi^+\rangle}$ relative to a Trotter–Suzuki reference with
$\delta t = 10^{-6}$ μs, against (a) the Trotter–Suzuki time step and (b) the
Runge–Kutta (DOP853) tolerance. Orange data are linear sweeps and blue data are
cubic sweeps; triangles mark $V = 0$ and circles $V/2\pi = 100$ MHz. The dashed
line marks the four-significant-figure boundary.

<p align="center"><img src="results/figures/convergence_panels_leftref.png" width="720" alt="Trotter-Suzuki and Runge-Kutta convergence"></p>

## Extension

To be decided.

## References

1. S. Jandura and G. Pupillo, "Time-Optimal Two- and Three-Qubit Gates for
   Rydberg Atoms", *Quantum* **6**, 712 (2022).
   [doi:10.22331/q-2022-05-13-712](https://doi.org/10.22331/q-2022-05-13-712)
2. S. J. Evered *et al.*, "High-fidelity parallel entangling gates on a
   neutral-atom quantum computer", *Nature* **622**, 268 (2023).
   [doi:10.1038/s41586-023-06481-y](https://doi.org/10.1038/s41586-023-06481-y)
3. H. Bernien *et al.*, "Probing many-body dynamics on a 51-atom quantum
   simulator", *Nature* **551**, 579 (2017).
   [doi:10.1038/nature24622](https://doi.org/10.1038/nature24622)

## License

Released under the [MIT License](LICENSE).

## Context

Developed for the PHYS3561 Computing Project, Department of Physics, Durham
University.
