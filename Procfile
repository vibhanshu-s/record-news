release: python -m services.manage migrate
web: python -m uvicorn services.api.main:app --host 0.0.0.0 --port $PORT --workers 1 --proxy-headers --forwarded-allow-ips='*'
