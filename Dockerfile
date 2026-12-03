# Small official Python image, same Python version as local development
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime, which the slim image does not include
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is cached and rebuilt only when requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code and the artifacts produced by the training pipeline
COPY app.py .
COPY models/ models/
COPY data/koi.db data/koi.db

# Do not run the server as root inside the container
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
# 0.0.0.0: listen on all network interfaces so the server is reachable from outside the container
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]