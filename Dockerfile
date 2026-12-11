FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PROJECT_ROOT=/project PROJECT_ROOT_LOCKED=1 DATA_DIR=/data \
    FASTEMBED_CACHE_PATH=/opt/embeddings
WORKDIR /opt/code-rag
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/__init__.py app/semantic.py ./app/
RUN python -m app.semantic warmup
ENV HF_HUB_OFFLINE=1
COPY app ./app
RUN mkdir -p /project /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
