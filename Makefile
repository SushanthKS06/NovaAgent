.PHONY: install lint test docker-up docker-down

install:
	pip install --upgrade pip
	pip install -e ".[dev]"

lint:
	ruff check .
	mypy .

test:
	pytest -v --cov=backend --cov-report=term-missing

docker-up:
	docker compose -f infra/docker-compose.yml up -d --build

docker-down:
	docker compose -f infra/docker-compose.yml down -v

docker-logs:
	docker compose -f infra/docker-compose.yml logs -f

dev:
	uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000