UV := uv
UV_RUN := $(UV) run --locked

.PHONY: setup lint typecheck test audit smoke live jev-check jev-plan jev-record experiments fullbrain public-data jev-calibration-plan jev-calibrate

setup:
	$(UV) sync --locked
	$(UV_RUN) python scripts/verify_manifest.py
	$(UV_RUN) sentinel smoke

lint:
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --check .

typecheck:
	$(UV_RUN) mypy src

test:
	$(UV_RUN) pytest -m "not slow and not fullbrain and not live_jev" --disable-socket --allow-unix-socket --cov --cov-report=term-missing

smoke:
	$(UV_RUN) sentinel smoke

live:
	$(UV_RUN) python scripts/run_live_simulation.py

jev-check:
	$(UV_RUN) sentinel jev-check --confirm-live

jev-plan:
	$(UV_RUN) python scripts/estimate_jev_calls.py

jev-record:
	$(UV_RUN) python scripts/run_experiments.py --mode record

experiments:
	$(UV_RUN) python scripts/run_experiments.py --mode replay

fullbrain:
	$(UV_RUN) python scripts/run_fullbrain.py

public-data:
	$(UV_RUN) python scripts/prepare_unsw.py
	$(UV_RUN) python scripts/run_public_evaluation.py

jev-calibration-plan:
	$(UV_RUN) python scripts/run_jev_calibration.py --mode plan

jev-calibrate:
	$(UV_RUN) python scripts/run_jev_calibration.py --mode record --confirm-live

audit: lint typecheck test
	$(UV_RUN) bandit -c pyproject.toml -r src
	$(UV_RUN) detect-secrets scan --baseline .secrets.baseline
