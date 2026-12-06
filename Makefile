.PHONY: run test lint build-frontend bench down

run:
	docker compose up --build

down:
	docker compose down -v

test:
	pytest -q -rs

lint:
	ruff check src tests

build-frontend:
	cd frontend && npm install && npm run build

bench:
	python -m src.cli evaluate-sample --no-persist
