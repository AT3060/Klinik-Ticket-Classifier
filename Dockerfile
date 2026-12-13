# Inference service: CPU only, int8 ONNX model, no PyTorch in the image.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY ktc/ ktc/
COPY models/ models/
RUN useradd --uid 10001 --no-create-home appuser && mkdir -p /app/feedback && chown appuser /app/feedback
USER appuser
ENV KTC_REGISTRY=/app/models/registry.json KTC_FEEDBACK_FILE=/app/feedback/feedback.jsonl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready')"
# KTC_API_KEYS must be provided at runtime (secret), e.g. docker run -e KTC_API_KEYS=...
CMD ["uvicorn", "ktc.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
