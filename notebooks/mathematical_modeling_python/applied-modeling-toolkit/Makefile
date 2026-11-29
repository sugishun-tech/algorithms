.PHONY: install test coverage examples doctor notebook docs clean

install:
	python -m pip install -e '.[dev,notebook,docs]'

test:
	python -m pytest -q

coverage:
	python -m pytest --cov=applied_modeling --cov-report=term-missing

examples:
	python scripts/run_examples.py

doctor:
	python -m applied_modeling doctor

notebook:
	python scripts/execute_notebook.py

docs:
	mkdocs build --strict

clean:
	rm -rf build dist .pytest_cache .coverage htmlcov site
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
