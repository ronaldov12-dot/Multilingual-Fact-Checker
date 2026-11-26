FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    EMBEDDING_MODEL=intfloat/multilingual-e5-small \
    PORT=8000

WORKDIR /app

# Install CPU-only PyTorch first to avoid multi-GB CUDA packages, then project dependencies.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Pre-cache the multilingual embedding model so container startup is fast.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY data/verified_facts.json ./data/verified_facts.json
COPY data/sample_rumors.json ./data/sample_rumors.json
COPY telegram_bot.py ./telegram_bot.py

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
