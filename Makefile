.PHONY: install lint format type test ci

install:
	pip install --upgrade pip
	pip install -r requirements-dev.txt
	pip install -e .

format:
	ruff check --fix src tests notebooks
	black src tests notebooks
	nbqa black notebooks

lint:
	ruff check src tests notebooks
	black --check src tests notebooks
	nbqa ruff notebooks

type:
	mypy

test:
	pytest -q

ci: lint type test
