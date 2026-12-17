# AgriScan AI - Cloud deployment (Hugging Face Spaces / any Docker host)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=7860 \
    DATA_DIR=/app/data

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN sed 's/^tensorflow>=/tensorflow-cpu>=/' requirements.txt > req-cloud.txt && \
    pip install -r req-cloud.txt

COPY --chown=user . .
RUN mkdir -p /app/data/captures && chown -R user:user /app/data

USER user
EXPOSE 7860
CMD ["python", "app.py"]
