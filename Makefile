.PHONY: install test lint fmt data eval

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff check --fix . && uv run ruff format .

data:
	@echo "data pipeline: not implemented yet (M1)"; exit 1

eval:
	@echo "eval harness: not implemented yet (M1)"; exit 1
