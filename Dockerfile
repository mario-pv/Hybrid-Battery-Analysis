FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-linux-py312.lock.txt ./
RUN pip install --only-binary=:all: --require-hashes -r requirements-linux-py312.lock.txt
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app
COPY --chown=app:app config ./config
COPY --chown=app:app src ./src
RUN mkdir -p data/raw_csv data/processed_parquet data/models data/synthetic_faults && chown -R app:app /app
# The public image trains from synthetic drives; never copy private model caches.
USER app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS test
USER root
COPY --chown=app:app tests ./tests
COPY --chown=app:app pyproject.toml ./
USER app
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
