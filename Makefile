PYTHON ?= python3
BIN := .venv/bin

.PHONY: setup test lint train evaluate report reproduce smoke

setup:            ## Create the virtual environment with pinned dependencies
	$(PYTHON) -m venv .venv
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install --no-deps -e .

test:             ## Run the unit tests
	$(BIN)/pytest -q

lint:             ## Check formatting and style
	$(BIN)/ruff format --check .
	$(BIN)/ruff check .

train:            ## Pilot every decoder, then train the best ones (resumes if interrupted)
	$(BIN)/python -m kuramoto_neural_ode.train --stage pilot
	$(BIN)/python -m kuramoto_neural_ode.train --stage semifinal
	$(BIN)/python -m kuramoto_neural_ode.train --stage final

evaluate:         ## Score the final models
	$(BIN)/python -m kuramoto_neural_ode.evaluate
	$(BIN)/python -m kuramoto_neural_ode.integration

report:           ## Rebuild the figures and the README tables
	$(BIN)/python -m kuramoto_neural_ode.report

reproduce: train evaluate report  ## Everything, end to end

SMOKE := checkpoints/smoke
smoke:            ## Exercise the whole pipeline briefly, without touching results/
	mkdir -p $(SMOKE) && cp README.md $(SMOKE)/README.md
	$(BIN)/python -m kuramoto_neural_ode.train --stage pilot --steps 10 --checkpoints $(SMOKE)/weights --results $(SMOKE)/results
	$(BIN)/python -m kuramoto_neural_ode.train --stage semifinal --steps 10 --checkpoints $(SMOKE)/weights --results $(SMOKE)/results
	$(BIN)/python -m kuramoto_neural_ode.train --stage final --steps 10 --checkpoints $(SMOKE)/weights --results $(SMOKE)/results
	$(BIN)/python -m kuramoto_neural_ode.evaluate --num-samples 500 --checkpoints $(SMOKE)/weights --results $(SMOKE)/results
	$(BIN)/python -m kuramoto_neural_ode.integration --checkpoints $(SMOKE)/weights --results $(SMOKE)/results
	$(BIN)/python -m kuramoto_neural_ode.report --results $(SMOKE)/results --readme $(SMOKE)/README.md
