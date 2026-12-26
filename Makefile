PYTHON ?= .venv/bin/python
TEST_ENV = OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

.PHONY: help setup doctor dashboard stop test test-all test-backend test-modeling test-modeling-assets test-maintenance test-research frontend-check catalog check public-check
help:
	@echo "setup | doctor | dashboard | stop | test | test-all | frontend-check | catalog | check | public-check"
setup:
	$(PYTHON) -m pip install -r requirements-dev.txt
	cd code/frontend && npm ci
doctor:
	$(PYTHON) tools/doctor.py
dashboard:
	$(PYTHON) -B code/run_dashboard.py
stop:
	$(PYTHON) -B code/run_dashboard.py --stop
test: test-backend test-modeling test-maintenance
test-all: test test-research
test-backend:
	$(TEST_ENV) $(PYTHON) -m pytest -c pyproject.toml code/backend/tests
test-modeling:
	$(TEST_ENV) $(PYTHON) -m pytest -c pyproject.toml code/modeling/tests --ignore=code/modeling/tests/test_store.py
test-modeling-assets:
	$(TEST_ENV) $(PYTHON) -m pytest -c pyproject.toml code/modeling/tests/test_store.py
test-maintenance:
	$(PYTHON) -m pytest -c pyproject.toml tools/tests
test-research:
	$(TEST_ENV) $(PYTHON) -m pytest -c pyproject.toml code/research/tests
frontend-check:
	cd code/frontend && npm run typecheck && npm run lint && npm test && npm run build
catalog:
	$(PYTHON) tools/build_experiment_catalog.py
check:
	$(PYTHON) tools/check_repository.py
public-check:
	$(PYTHON) tools/check_repository.py --public
