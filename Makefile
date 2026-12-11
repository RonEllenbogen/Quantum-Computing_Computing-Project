# Development tasks for the rydberg-dynamics project.
# On Windows, run these via Git Bash or WSL.

.DEFAULT_GOAL := help
.PHONY: help setup typecheck test test-fast figures report poster slides clean

UV ?= uv
LATEXMK ?= latexmk -pdf -interaction=nonstopmode -halt-on-error

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup: ## Create the environment and install git hooks
	$(UV) sync
	$(UV) run pre-commit install
	$(UV) run nbstripout --install

typecheck: ## Type-check the package with mypy
	$(UV) run mypy src

test: ## Run the full test suite with coverage
	$(UV) run pytest --cov

test-fast: ## Run tests, skipping those marked slow
	$(UV) run pytest -m "not slow"

# Each entry is <script>:<config>. Order matters: scripts that only plot saved
# data (timestep_convergence_bell, convergence_panels, sweep_bell_overlay) run
# after the scripts whose results they read.
FIGURES := \
	blockade_dynamics:blockade_dynamics \
	analytic_residuals:analytic_residuals \
	detuning_sweep:detuning_sweep \
	sweep_profiles:sweep_profiles \
	timestep_convergence:timestep_convergence \
	timestep_convergence:timestep_convergence_leftref \
	rk_tolerance_convergence:rk_tolerance_convergence \
	rk_tolerance_convergence:rk_tolerance_convergence_leftref \
	trajectory_convergence:trajectory_convergence \
	timestep_convergence_bell:timestep_convergence_bell \
	timestep_convergence_bell:timestep_convergence_bell_leftref \
	convergence_panels:convergence_panels \
	convergence_panels:convergence_panels_leftref \
	sweep_bell_fidelity:sweep_bell_fidelity \
	sweep_bell_overlay:sweep_bell_overlay

figures: ## Run every script in scripts/ (in dependency order) to regenerate results
	@set -e; for entry in $(FIGURES); do \
		script=$${entry%%:*}; config=$${entry#*:}; \
		echo ">>> scripts/$$script.py --config configs/$$config.toml"; \
		$(UV) run python "scripts/$$script.py" --config "configs/$$config.toml"; \
	done

report: ## Build the report PDF
	cd reports/report && $(LATEXMK) main.tex

poster: ## Build the summative poster PDF (LuaLaTeX, see reports/poster/.latexmkrc)
	cd reports/poster && $(LATEXMK) s_poster.tex

slides: ## Build the slides PDF
	cd reports/slides && $(LATEXMK) main.tex

clean: ## Remove caches and LaTeX build artefacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
	for d in reports/report reports/poster reports/slides; do \
		(cd $$d && latexmk -C >/dev/null 2>&1 || true); \
	done
