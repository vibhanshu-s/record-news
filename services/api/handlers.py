"""Shared production API: extension and future adapters use identical routes."""

from __future__ import annotations

import hmac
import json
import logging
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from services.i18n import LANGUAGES, resolve_language
from services.ingest.safety import redact_pii
from services.pipeline.orchestrator import analyze
from services.pipeline.stance.classify import LexicalStance
from services.rag.answer import answer
from services.rag.runtime import IndexedRetriever
from services.rag.web import LiveRetriever, canonical_url
from services.runtime_settings import runtime_settings
from services.store.application import ApplicationStore

log = logging.getLogger("record.api")


class AppRuntime:
    def __init__(self):
        self.config = runtime_settings()
        self.store = ApplicationStore(self.config.database_path)
        self.store.recover_jobs()
        self.store.prune(self.config.record_history_days)
        self.last_prune = time.monotonic()
        self.pool = ThreadPoolExecutor(
            max_workers=self.config.record_max_concurrent_jobs, thread_name_prefix="record"
        )
        self.live = LiveRetriever(self.config)
        self.work_slots = threading.BoundedSemaphore(self.config.record_max_concurrent_jobs)

    def prune(self):
        if time.monotonic() - self.last_prune > 60:
            self.store.prune(self.config.record_history_days)
            self.last_prune = time.monotonic()


_LOCK = threading.Lock()


def runtime(app) -> AppRuntime:
    with _LOCK:
        if not hasattr(app.state, "record"):
            app.state.record = AppRuntime()
    return app.state.record


def owner(request: Request) -> str:
    return request.state.record_owner


def require_admin(request: Request):
    if not getattr(request.state, "record_admin", False):
        raise HTTPException(403, "administrator credential required")


def retrieve(
    query: str,
    language: str,
    index,
    app_runtime: AppRuntime,
    *,
    use_web: bool,
    url: str | None = None,
):
    local = index.search(query, language=language)
    web, trace = (
        app_runtime.live.retrieve(query, language, url)
        if use_web
        else (
            [],
            {
                "status": "not_requested",
                "provider": app_runtime.config.record_search_provider,
                "warnings": [],
                "fetched": 0,
            },
        )
    )
    # Search rankings are not calibrated across providers; keep provenance and
    # interleave rather than pretending their scores share a probability scale.
    passages, seen = [], set()
    for position in range(max(len(local), len(web))):
        for group in (web, local):
            if position < len(group):
                passage = group[position]
                key = (canonical_url(passage.url), passage.text)
                if canonical_url(passage.url) != canonical_url(url or "") and key not in seen:
                    passages.append(passage)
                    seen.add(key)
    return passages[:8], trace


def process_analysis(req, app_runtime: AppRuntime):
    from services.api import main

    redaction = redact_pii(req.text)
    if len(redaction.text.strip()) < 3:
        raise ValueError("provide at least three non-whitespace characters")
    language = resolve_language(redaction.text, req.language)
    index = main.get_index()
    passages, trace = retrieve(
        redaction.text, language, index, app_runtime, use_web=req.use_web, url=req.url
    )
    deps = main._DEPS
    if deps.retriever is None and index.stats()["documents"]:
        deps = replace(
            deps,
            retriever=IndexedRetriever(index),
            stance=LexicalStance() if language == "en" else None,
        )
    analysis = analyze(
        text=redaction.text,
        input_kind=req.input_kind,
        deps=deps,
        config=main._CONFIG,
        language=language,
    )
    response = main._serialize(analysis, redaction.found)
    response.language = language
    response.rag = answer(redaction.text, language, index, main.get_selector(), passages=passages)
    response.rag["web"] = trace
    response.rag["warnings"].extend(trace["warnings"])
    payload = response.model_dump(mode="json")
    payload["source_url"] = canonical_url(req.url or "") or None
    evidence = {
        "analysis_id": analysis.id,
        "retrieved_at": analysis.created_at.isoformat(),
        "evidence": [
            {
                "id": item.id,
                "url": item.url,
                "domain": item.domain,
                "passage": item.passage,
                "stance": item.stance.value,
                "asserted_date": item.asserted_date.isoformat() if item.asserted_date else None,
                "attested_first_seen": item.attested_first_seen.isoformat()
                if item.attested_first_seen
                else None,
                "admissible": item.admissible,
            }
            for item in analysis.evidence
        ],
        "derivation_edges": [
            {
                "src": edge.src,
                "dst": edge.dst,
                "relation": edge.relation.value,
                "confidence": edge.confidence,
            }
            for edge in analysis.edges
        ],
        "rag_sources": response.rag["citations"],
    }
    return payload, evidence


def run_job(app_runtime: AppRuntime, job_owner: str, job_id: str, data: dict):
    from services.api.main import AnalyzeRequest

    try:
        if app_runtime.store.job(job_owner, job_id) is None:
            return
        app_runtime.store.update_job(job_owner, job_id, "running")
        question = data.get("kind") == "followup"
        with app_runtime.work_slots:
            if question:
                payload = process_followup(FollowupRequest(**data), app_runtime, job_owner)
                evidence = None
            else:
                payload, evidence = process_analysis(AnalyzeRequest(**data), app_runtime)
        # Erasure while a request is running must not resurrect deleted history.
        with app_runtime.store.lock:
            if app_runtime.store.job(job_owner, job_id) is None:
                return
            if not question:
                app_runtime.store.save_result(job_owner, payload, evidence)
            else:
                app_runtime.store.add_message(
                    job_owner, data["analysis_id"], data["question"], payload
                )
            app_runtime.store.complete_job(
                job_owner, job_id, payload, data.get("analysis_id") if question else payload["id"]
            )
    except Exception:
        log.error("analysis_job_failed", extra={"job_id": job_id})
        app_runtime.store.update_job(job_owner, job_id, "failed", error="analysis_failed_retry")


class FollowupRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    context: str = Field(default="", max_length=12000)
    language: str = "auto"
    analysis_id: str | None = None
    use_web: bool = True


class SourceRequest(BaseModel):
    url: str = Field(max_length=4000)
    title: str = Field(default="", max_length=500)
    text: str = Field(default="", max_length=180000)
    language: str = "auto"


class KeyRequest(BaseModel):
    label: str = Field(min_length=1, max_length=100)


def process_followup(req: FollowupRequest, current: AppRuntime, identity: str):
    question, context = redact_pii(req.question).text, redact_pii(req.context).text
    if req.analysis_id:
        previous = current.store.result(identity, req.analysis_id)
        if previous is None:
            raise ValueError("analysis not found")
        context = " ".join(claim["text"] for claim in previous["claims"])[:12000]
    language = resolve_language(question + " " + context, req.language)
    index = main.get_index()
    passages, trace = retrieve(
        question + " " + context[:1200], language, index, current, use_web=req.use_web
    )
    result = answer(question, language, index, main.get_selector(), passages=passages)
    result["web"] = trace
    result["warnings"].extend(trace["warnings"])
    return result


def install(app):
    from services.api import main as api_module

    global main
    main = api_module

    @app.middleware("http")
    async def access_boundary(request: Request, call_next):
        request_id = secrets.token_hex(8)
        started = time.monotonic()
        config = runtime_settings()
        origin = request.headers.get("origin")
        if origin and origin not in config.origins and origin != main.EXTENSION_ORIGIN:
            return JSONResponse(status_code=403, content={"detail": "browser origin not allowed"})
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            chunks, size = [], 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > config.record_body_limit:
                    return JSONResponse(
                        status_code=413, content={"detail": "request body exceeds limit"}
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)
        protected = request.url.path.startswith("/v1/") and request.url.path != "/v1/languages"
        if protected and request.method != "OPTIONS":
            current = runtime(app)
            current.prune()
            token = request.headers.get("x-api-key", "")
            authorization = request.headers.get("authorization", "")
            if authorization.lower().startswith("bearer "):
                token = authorization[7:].strip()
            admin_secret = config.record_admin_key.get_secret_value()
            admin = bool(admin_secret and token and hmac.compare_digest(token, admin_secret))
            identity = "admin" if admin else current.store.authenticate(token)
            if not identity and config.record_env == "development" and not token:
                identity = "local"
            if not identity:
                return JSONResponse(
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                    content={"detail": "valid access key required"},
                )
            request.state.record_owner, request.state.record_admin = identity, admin
            if request.method == "POST" and not current.store.allow(
                identity, config.record_requests_per_minute
            ):
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": "60"},
                    content={"detail": "request limit reached; retry in a minute"},
                )
        try:
            response = await call_next(request)
        except Exception:
            log.error(
                json.dumps(
                    {"event": "request_failed", "request_id": request_id, "path": request.url.path}
                )
            )
            response = JSONResponse(
                status_code=503,
                content={"detail": "service temporarily unavailable", "request_id": request_id},
            )
        response.headers.update(
            {
                "X-Request-ID": request_id,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
                "X-Frame-Options": "DENY",
            }
        )
        if request.url.path.startswith("/app/"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self' https: http://localhost:* http://127.0.0.1:*; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
            )
        log.info(
            json.dumps(
                {
                    "event": "request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.monotonic() - started) * 1000),
                }
            )
        )
        return response

    @app.get("/healthz")
    def health():
        index, config = main.get_index(), runtime_settings()
        return {
            "status": "ok",
            "version": "1.0.0",
            "pipeline_version": main.PIPELINE_VERSION,
            "surface": "browser_extension",
            "auth_required": config.record_env == "production",
            "backends": {
                "retriever": main._DEPS.retriever is not None,
                "stance": main._DEPS.stance is not None,
                "ocr": False,
                "reverse_image": False,
            },
            "safety_enforced": False,
            "rag": index.stats(),
            "search": config.record_search_provider,
            "generation": config.record_llm_provider
            if config.record_llm_provider != "none"
            else ("ollama" if config.ollama_model else "extractive"),
            "retention_days": config.record_history_days,
        }

    @app.get("/readyz")
    def ready():
        current = runtime(app)
        current.store.db.execute("SELECT 1")
        main.get_index().stats()
        return {"status": "ready", "database": current.store.db.dialect}

    @app.get("/v1/me")
    def whoami(request: Request):
        return {"id": owner(request), "administrator": request.state.record_admin}

    @app.get("/v1/languages")
    def languages():
        return {
            "languages": list(LANGUAGES.values()),
            "detection": "script_hint_user_override",
            "cross_language_retrieval": main.get_index().encoder is not None,
        }

    @app.post("/v1/analyze")
    def analyze_sync(req: main.AnalyzeRequest, request: Request):
        current = runtime(app)
        if not current.work_slots.acquire(blocking=False):
            raise HTTPException(503, "analysis capacity is busy; submit a job or retry")
        try:
            payload, evidence = process_analysis(req, current)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            current.work_slots.release()
        current.store.save_result(owner(request), payload, evidence)
        return payload

    @app.post("/v1/jobs", status_code=202)
    def create_job(req: main.AnalyzeRequest, request: Request):
        current = runtime(app)
        data = req.model_dump(mode="json")
        data["text"] = redact_pii(data["text"]).text
        try:
            if len(data["text"].strip()) < 3:
                raise ValueError("provide at least three non-whitespace characters")
            resolve_language(data["text"], data["language"])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        job_id = current.store.create_job(
            owner(request), data, current.config.record_max_pending_jobs
        )
        if job_id is None:
            raise HTTPException(
                503, "analysis queue is full; retry shortly", headers={"Retry-After": "10"}
            )
        current.pool.submit(run_job, current, owner(request), job_id, data)
        return {"id": job_id, "state": "queued"}

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, request: Request):
        current = runtime(app)
        job = current.store.job(owner(request), job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        if job["state"] == "completed" and "result" not in job:
            job["result"] = current.store.result(owner(request), job["result_id"])
        return job

    @app.get("/v1/history")
    def history(request: Request, before: float | None = None):
        return {"analyses": runtime(app).store.history(owner(request), before=before)}

    @app.delete("/v1/jobs/{job_id}", status_code=204)
    def discard_job(job_id: str, request: Request):
        if not runtime(app).store.delete_job(owner(request), job_id):
            raise HTTPException(404, "job not found")

    @app.get("/v1/analysis/{analysis_id}")
    def get_analysis(analysis_id: str, request: Request):
        result = runtime(app).store.result(owner(request), analysis_id)
        if result is None:
            raise HTTPException(404, "analysis not found")
        return result

    @app.get("/v1/evidence/{analysis_id}")
    def evidence(analysis_id: str, request: Request):
        result = runtime(app).store.result(owner(request), analysis_id, evidence=True)
        if result is None:
            raise HTTPException(404, "analysis not found")
        return result

    @app.delete("/v1/analysis/{analysis_id}", status_code=204)
    def delete_analysis(analysis_id: str, request: Request):
        if not runtime(app).store.delete_result(owner(request), analysis_id):
            raise HTTPException(404, "analysis not found")

    @app.delete("/v1/history")
    def erase_history(request: Request):
        return {"deleted": runtime(app).store.erase_owner(owner(request))}

    @app.get("/v1/analysis/{analysis_id}/messages")
    def messages(analysis_id: str, request: Request):
        current = runtime(app)
        if current.store.result(owner(request), analysis_id) is None:
            raise HTTPException(404, "analysis not found")
        return {"messages": current.store.messages(owner(request), analysis_id)}

    @app.post("/v1/rag/answer")
    def followup(req: FollowupRequest, request: Request):
        current = runtime(app)
        if not current.work_slots.acquire(blocking=False):
            raise HTTPException(503, "analysis capacity is busy; submit a job or retry")
        try:
            result = process_followup(req, current, owner(request))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            current.work_slots.release()
        if req.analysis_id:
            current.store.add_message(
                owner(request), req.analysis_id, redact_pii(req.question).text, result
            )
        return result

    @app.post("/v1/questions", status_code=202)
    def question_job(req: FollowupRequest, request: Request):
        current = runtime(app)
        if not req.analysis_id or current.store.result(owner(request), req.analysis_id) is None:
            raise HTTPException(404, "analysis not found")
        try:
            resolve_language(req.question, req.language)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        data = req.model_dump()
        data.update(kind="followup", question=redact_pii(req.question).text, context="")
        job_id = current.store.create_job(
            owner(request), data, current.config.record_max_pending_jobs
        )
        if job_id is None:
            raise HTTPException(503, "analysis queue is full; retry shortly")
        current.pool.submit(run_job, current, owner(request), job_id, data)
        return {"id": job_id, "state": "queued"}

    @app.post("/v1/analyze/media")
    def media():
        raise HTTPException(503, "media ingest disabled: no CSAM scanner configured")

    @app.get("/v1/admin/sources")
    def sources(request: Request):
        require_admin(request)
        return {"sources": main.get_index().documents()}

    @app.post("/v1/admin/sources", status_code=201)
    def add_source(req: SourceRequest, request: Request):
        require_admin(request)
        text, title, url = req.text, req.title, req.url
        if not text:
            page = runtime(app).live.fetcher.fetch(url)
            if not page.ok or not page.text:
                raise HTTPException(
                    422, f"source fetch refused or failed: {page.reason or 'empty'}"
                )
            text, title, url = page.text, page.title, page.final_url or page.url
        try:
            language = resolve_language(text, req.language)
            source_id = main.get_index().upsert(url=url, title=title, text=text, language=language)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"id": source_id}

    @app.delete("/v1/admin/sources/{source_id}", status_code=204)
    def delete_source(source_id: str, request: Request):
        require_admin(request)
        if not main.get_index().delete_document(source_id):
            raise HTTPException(404, "source not found")

    @app.get("/v1/admin/keys")
    def list_keys(request: Request):
        require_admin(request)
        return {"keys": runtime(app).store.list_keys()}

    @app.post("/v1/admin/keys", status_code=201)
    def add_key(req: KeyRequest, request: Request):
        require_admin(request)
        return runtime(app).store.create_key(req.label)

    @app.delete("/v1/admin/keys/{key_id}", status_code=204)
    def revoke_key(key_id: str, request: Request):
        require_admin(request)
        if not runtime(app).store.revoke_key(key_id):
            raise HTTPException(404, "key not found")

    assets = Path(__file__).resolve().parents[2] / "packages/extension"
    if assets.exists():

        @app.get("/app/{asset}", include_in_schema=False)
        def client_asset(asset: str):
            from fastapi.responses import FileResponse

            if asset not in {"popup.html", "popup.js", "popup.css", "shared.js", "languages.json"}:
                raise HTTPException(404, "asset not found")
            return FileResponse(assets / asset)

    @app.get("/", include_in_schema=False)
    def root():
        from fastapi.responses import RedirectResponse

        return (
            RedirectResponse("/app/popup.html")
            if assets.exists()
            else {"service": "Record", "docs": "/docs"}
        )
