FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip==26.1.2 \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

RUN pip install --no-cache-dir --no-deps -e .

CMD ["sh", "-c", "pytest -q && python -m voiceguard.cli --calls 100000 --seed 42"]
