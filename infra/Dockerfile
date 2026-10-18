FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml README.md requirements.txt ./
COPY services ./services
COPY ml ./ml
COPY configs ./configs
COPY packages/extension ./packages/extension
COPY scripts ./scripts

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps -e .

# Non-root: this process fetches attacker-controlled URLs by design.
RUN useradd -m -u 10001 app && mkdir /data && chown -R app:app /app /data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import httpx;httpx.get('http://localhost:8000/healthz',timeout=4).raise_for_status()"

CMD ["uvicorn","services.api.main:app","--host","0.0.0.0","--port","8000"]
