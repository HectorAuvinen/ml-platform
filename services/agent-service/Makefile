.PHONY: sync dev test lint format-check typecheck check build

sync:
	uv sync --frozen

dev:
	uv run alembic upgrade head
	uv run server

test:
	uv run pytest

lint:
	uv run ruff check .

format-check:
	uv run ruff format --check .

typecheck:
	uv run ty check

check: lint format-check typecheck test

build:
	docker build -t agent-service:local .
