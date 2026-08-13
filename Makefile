.PHONY: setup ingest serve web test lint typecheck fmt eval up down clean

setup:
	uv venv
	uv pip install -e ".[dev]"
	cd apps/web && npm install

up:
	docker compose up -d qdrant

down:
	docker compose down

ingest:
	uv run tgpp ingest

serve:
	uv run tgpp serve --reload

web:
	cd apps/web && npm run dev

test:
	uv run pytest -m "not integration"

test-integration:
	uv run pytest -m integration

lint:
	uv run ruff check src tests
	cd apps/web && npm run lint

typecheck:
	uv run mypy src
	cd apps/web && npm run typecheck

fmt:
	uv run ruff check --fix src tests
	uv run ruff format src tests

eval:
	uv run tgpp eval

clean:
	rm -rf .venv apps/web/node_modules apps/web/dist .pytest_cache .mypy_cache .ruff_cache
