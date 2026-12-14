# Evaluation targets. Add one line to the main Makefile:  -include eval.mk
RESULTS ?= results
FIGDIR  ?= figures
.PHONY: grid-tuning tune grid-test figures test-eval
grid-tuning:
	PYTHONPATH=src uv run python experiments/run_grid.py --plugin $(PLUGIN) --out $(RESULTS) --only-split tuning
tune:
	PYTHONPATH=src uv run python experiments/tune.py --results $(RESULTS) --out frozen.json
grid-test:
	PYTHONPATH=src uv run python experiments/run_grid.py --plugin $(PLUGIN) --out $(RESULTS) --frozen frozen.json --only-split test
figures:
	PYTHONPATH=src uv run python experiments/make_figures.py --results $(RESULTS) --out $(FIGDIR) $(if $(wildcard frozen.json),--frozen frozen.json,)
test-eval:
	uv run pytest -q tests/test_eval_*.py
