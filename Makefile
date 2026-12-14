.PHONY: test lint scenarios smoke monitor-demo
test:
	uv run pytest -q
lint:
	uv run ruff check .
scenarios:
	PYTHONPATH=src uv run python experiments/scenario_table.py --n 100 --workers 4
smoke:
	PYTHONPATH=src uv run python experiments/smoke_pipeline.py --workers 4
monitor-demo:
	python3 cluster/monitor.py --demo --window 5
