# Web service for the per-person flow detector (src/flowml/service.py) as a Docker image.
#
#   docker build -t flowml-service .
#   docker run --rm -p 127.0.0.1:8000:8000 -v <registry folder>:/registry flowml-service
#
# The registry folder (mlflow.db + mlruns/) is mounted at /registry; detectors calibrated through the
# service are saved there. The image contains no data and no detectors.
FROM python:3.11-slim

WORKDIR /app

# packages first (this layer is reused while only the code changes); exact versions from the lock file
COPY requirements-service.txt requirements-lock.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt -c requirements-lock.txt

COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    FLOWML_REGISTRY=/registry

# run as an ordinary user, not root
RUN useradd --create-home flowml && mkdir /registry && chown flowml /registry
USER flowml

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# 0.0.0.0 inside the container is needed for Docker's port mapping; `-p 127.0.0.1:8000:8000`
# keeps it reachable from this computer only
CMD ["uvicorn", "flowml.service:app", "--host", "0.0.0.0", "--port", "8000"]
