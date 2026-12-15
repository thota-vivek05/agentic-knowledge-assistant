
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# System dependencies for OCR and PDF processing
RUN apt-get update && apt-get install -y \
    --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    poppler-utils \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m pip install --upgrade pip setuptools wheel

# Install the pinned CPU-only PyTorch version
RUN python -m pip install torch==2.14.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining application dependencies
RUN python -m pip install -r requirements.txt \
    && python -m pip check

COPY app/ ./app/

RUN mkdir -p \
    /app/vectorstore/chroma \
    /app/.cache/huggingface \
    /app/data/raw \
    /app/data/processed

EXPOSE 8000

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=180s \
    --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=5)"

CMD ["python", "-m", "uvicorn", "app.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1"]
