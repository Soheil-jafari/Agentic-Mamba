.PHONY: setup train run demo test docker-up docker-down lint format

setup:
	pip install -r requirements.txt
	cp -n .env.example .env || true
	python scripts/setup_data.py

train:
	python scripts/train_model.py

run:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000 &
	streamlit run dashboard/streamlit_app.py --server.port 8501

demo:
	python scripts/run_agent_demo.py

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	flake8 src/ scripts/ dashboard/ tests/
	mypy src/ --ignore-missing-imports

format:
	black src/ scripts/ dashboard/ tests/
	isort src/ scripts/ dashboard/ tests/

docker-up:
	docker-compose up --build

docker-down:
	docker-compose down -v
