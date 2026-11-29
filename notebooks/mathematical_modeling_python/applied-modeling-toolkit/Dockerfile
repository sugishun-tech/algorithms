FROM python:3.12-slim

WORKDIR /workspace
COPY pyproject.toml README.md LICENSE NOTICE.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir .
COPY examples ./examples
COPY scripts ./scripts
CMD ["python", "-m", "applied_modeling", "doctor"]
