.PHONY: setup infra-up infra-down download-data train test replay live dashboard

setup:
	pip install -r requirements.txt

infra-up:
	docker compose up -d postgres redpanda minio prometheus grafana

infra-down:
	docker compose down

download-data:
	python -m src.data.fetch_binance_klines --days 180

train:
	python -m src.ml.train_volatility_spike

test:
	python -m pytest -v --cov=src --cov-report=term-missing

replay:
	python -m src.streaming.run_pipeline --mode replay --speed 10 --consumers 1

live:
	python -m src.streaming.run_pipeline --mode live --consumers 1

dashboard:
	python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
