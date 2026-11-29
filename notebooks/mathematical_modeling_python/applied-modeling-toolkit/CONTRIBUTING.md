# Contributing

1. Create a virtual environment and install the development extras:

   ```bash
   python -m pip install -e '.[dev,notebook,docs]'
   ```

2. Add tests for every behavioral change. Numerical tests should use deterministic seeds and tolerances justified by the method.

3. Run:

   ```bash
   python -m pytest -q
   python scripts/run_examples.py
   python scripts/execute_notebook.py
   ```

4. Keep public functions typed and documented. Return result objects or arrays with explicit shape conventions. Do not hide random-number generation in global state.

5. Do not copy textbook prose, figures, exercise text, proprietary datasets, or solution-manual material into the repository. New examples should be independently written and small enough to audit.
