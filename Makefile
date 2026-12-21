.PHONY: install report test lint

install:
	uv venv && uv pip install -e ".[models,dev]"

report:
	uv run --no-sync decision-rag report

test:
	uv run --no-sync pytest

lint:
	uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
