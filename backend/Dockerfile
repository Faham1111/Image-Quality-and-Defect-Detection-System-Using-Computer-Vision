FROM python:3.11-slim

WORKDIR /app

# System deps for OpenCV (headless build still needs a couple of shared libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Model artifacts are pre-trained and committed under app/ml/artifacts/.
# To retrain from scratch instead, uncomment the next line:
# RUN python -m app.ml.train

RUN mkdir -p /app/data /app/uploads

ENV UPLOAD_DIR=/app/uploads
ENV DATABASE_URL=sqlite:////app/data/imagequality.db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
