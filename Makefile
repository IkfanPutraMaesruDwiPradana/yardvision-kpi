# YardVision KPI - Linux/macOS/WSL. Di Windows PowerShell gunakan run_pipeline.ps1.
PY ?= python

.PHONY: install sample-check test download audit infer kpi forecast dashboard docker-build docker-up clean

install:
	$(PY) -m pip install -r requirements.txt

sample-check:
	$(PY) -m src.pipeline --sample-check

test:
	$(PY) -m pytest

download:
	$(PY) -m src.data.download_opensource --vision --timeseries --inspect

audit:
	$(PY) -m src.data.audit_dataset --data data/raw/container_damage/data.yaml

infer:
	$(PY) -m src.vision.infer --source $(SOURCE) --out outputs/inference

kpi:
	$(PY) -m src.pipeline --stages kpi

forecast:
	$(PY) -m src.pipeline --stages forecast --forecast-source $(or $(FORECAST_SOURCE),detections)

dashboard:
	$(PY) -m streamlit run app/dashboard.py

docker-build:
	docker compose build

docker-up:
	docker compose up dashboard

clean:
	rm -rf runs mlruns outputs reports/sample_check data/sample_synthetic .pytest_cache
