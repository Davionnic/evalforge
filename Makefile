.PHONY: install dev-backend dev-frontend test lint ci-eval docker-up docker-down

install:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[dev]"
	cd frontend && npm install

dev-backend:
	.venv/bin/evalforge serve --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check backend

ci-eval:
	.venv/bin/evalforge run-config examples/evalforge.yaml --fail-on-regression

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v
