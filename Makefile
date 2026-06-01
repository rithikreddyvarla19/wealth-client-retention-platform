.PHONY: install test lint train api dashboard docker-up

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

train:
	python scripts/run_training.py --data-dir data/sample --output-dir outputs

api:
	uvicorn api.main:app --reload --port 8000

dashboard:
	streamlit run advisor_dashboard/app.py

docker-up:
	docker compose up --build

