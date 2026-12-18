"""
RepoMind FastAPI routes.
Endpoints:
- GET /health
- POST /query
- POST /query/stream (Server-Sent Events)
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import re
import time
from typing import AsyncGenerator

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.api import demo
from app.api.deps import demo_repositories, get_actor_identity
from app.budget import get_current_budget, request_budget_scope
from app.config import BASE_DIR, DB_PATH, RepositorySnapshot, get_build_commit, get_repo_full_name, get_repo_root, repository_scope
from app.database import connect_sqlite, init_db, reserve_repository_slot
from app.graph.nodes import input_guardrail_node, reset_token_callback, set_token_callback
from app.graph.workflow import repomind_graph
from app.guardrails import redact_secrets
from app.repo_manager import clone_and_index_repo, get_active_repo_info, parse_github_url, prepare_query_repo
from app.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RepoIndexRequest,
    RepoIndexResponse,
    UsageMetrics,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Patterns that must never reach the frontend
_PRIVATE_PATTERNS = [
    re.compile(r"\b(ip|key):[a-f0-9]{8,}\b", re.IGNORECASE),  # hashed IPs / key fingerprints
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),                # raw IPv4 addresses
    re.compile(r"'[a-f0-9]{12,}'"),                            # any hex actor-id in quotes
    re.compile(r"for '[^']{8,}'"),                             # "for '<something>'" identity leaks
]

# Map internal bracket-tags to human-readable labels
_TAG_MAP = {
    "[Input Guardrail | LLM Router]": "Routing query",
    "[Input Guardrail]": "Query validated",
    "[Rate Limiter]": "Rate limit OK",
    "[Orchestrator Plan |": "Planning investigation",
    "[Orchestrator Plan]": "Planning investigation",
    "[Orchestrator Review |": "Reviewing evidence",
    "[Orchestrator Review]": "Reviewing evidence",
    "[Citation Verifier]": "Verifying citations",
    "[Orchestrator Synthesize]": "Synthesizing answer",
    "[Output Guardrail]": "Finalizing response",
    "[No Evidence Exit]": "No evidence found",
    "[General Coding Fast Path]": "Answering question",
    "[repository_intelligence": "Repository Intelligence agent",
    "[debugging": "Debugging agent",
    "[change_impact": "Change Impact agent",
    "[test_intelligence": "Test Intelligence agent",
    "[repository_intelligence | AST Fast Path]": "Repository Intelligence agent (fast path)",
}


def _sanitize_log(log: str) -> str:
    """Convert internal trace log lines into safe, user-friendly UI messages."""
    # Strip private identity / IP data first
    sanitized = log
    for pat in _PRIVATE_PATTERNS:
        sanitized = pat.sub("", sanitized)

    # Remap internal bracket-tags to readable labels
    for tag, label in _TAG_MAP.items():
        if tag in sanitized:
            # Keep the informative part after the tag if any
            after = sanitized.split("]", 1)[-1].strip(" .:") if "]" in sanitized else ""
            # Remove internal attempt numbers, pipe separators, etc.
            after = re.sub(r"\s*\|\s*Attempt\s*\d+/\d*", "", after)
            after = re.sub(r"\s*\|\s*Attempt\s*\d+", "", after)
            sanitized = f"{label}: {after}".strip(": ") if after else label
            break

    # Drop any residual bracket-prefixed internal tags
    sanitized = re.sub(r"^\[[\w\s|]+\]\s*", "", sanitized)

    # Collapse extra whitespace and punctuation
    sanitized = re.sub(r"\s{2,}", " ", sanitized).strip(" .:,")
    return sanitized or log  # fall back to original only if result is empty


@router.get("/repo/active", dependencies=[Depends(get_actor_identity)])
async def get_active_repository():
    """Retrieve metadata for the operator-configured default repository."""
    return {**get_active_repo_info(), "demo_repositories": demo_repositories()}


def _public_repository_name(target: str) -> str:
    try:
        owner, name, _ = parse_github_url(target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Enter a valid GitHub repository URL or slug.") from exc
    return f"{owner}/{name}"


async def _require_repository_slot(actor_id: str, name: str) -> None:
    if not await anyio.to_thread.run_sync(reserve_repository_slot, actor_id, name):
        raise HTTPException(
            status_code=429,
            detail="Your account can index up to 5 distinct public repositories in 365 days. You can still use your previously indexed repositories.",
        )


@router.post("/repo/index", response_model=RepoIndexResponse)
@router.post("/repo/link", response_model=RepoIndexResponse)
async def index_repository(request: RepoIndexRequest, actor_id: str = Depends(get_actor_identity)):
    """Prepare a public GitHub checkout and return its pinned revision."""
    await _require_repository_slot(actor_id, _public_repository_name(request.repo_url))
    try:
        result = await anyio.to_thread.run_sync(clone_and_index_repo, request.repo_url)
        return RepoIndexResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as e:
        logger.warning("Failed to prepare repository: %s", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The requested repository could not be indexed.",
        ) from e


def _redact_answer_sources(sources: list[dict]) -> list[dict]:
    cleaned = []
    for source in sources or []:
        item = dict(source)
        if isinstance(item.get("purpose"), str):
            item["purpose"] = redact_secrets(item["purpose"])[0]
        if isinstance(item.get("snippet"), str):
            item["snippet"] = redact_secrets(item["snippet"])[0]
        cleaned.append(item)
    return cleaned


@router.get("/version")
async def version_info():
    """Return deployed build metadata including commit SHA."""
    commit = get_build_commit()
    return {"version": "1.0.0", "commit": commit, "short_commit": commit[:7]}


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint: verifies database readiness and repository availability."""
    db_ready = False
    try:
        init_db()
        conn = connect_sqlite()
        try:
            conn.execute("SELECT 1").fetchone()
            db_ready = True
        finally:
            conn.close()
    except Exception as e:
        logger.error("Health check database probe failed: %s", e)

    repo_root = get_repo_root()
    repo_name = get_repo_full_name()
    repo_available = bool(repo_name and repo_root and repo_root.exists())
    status_str = "ok" if db_ready else "error"

    return HealthResponse(
        status=status_str,
        repo_name=repo_name,
        repo_available=repo_available,
        database_ready=db_ready,
        version="1.0.0",
        commit=get_build_commit(),
    )


def _format_sse(event_type: str, data: dict) -> str:
    """Format a standard Server-Sent Event frame."""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


async def _prepare_query(request: QueryRequest, actor_id: str) -> tuple[RepositorySnapshot, dict | None]:
    target = request.repo_url or get_repo_full_name()
    repo_name = ""
    if target:
        repo_name = _public_repository_name(target)
    elif request.repo_revision:
        raise HTTPException(status_code=400, detail="A repository is required for a pinned revision.")

    snapshot = RepositorySnapshot(repo_name, BASE_DIR / "data" / ".no-repository")
    if not target:
        return snapshot, None
    with repository_scope(snapshot):
        decision = await anyio.to_thread.run_sync(
            input_guardrail_node, {
                "user_query": request.query, "chat_history": request.history[-6:],
                "defer_repository_scope": True,
            }
        )
    if decision.get("plan_reasoning") != "__ROUTE__:repo_specific":
        return snapshot, decision
    await _require_repository_slot(actor_id, repo_name)
    try:
        result = await anyio.to_thread.run_sync(prepare_query_repo, target, request.repo_revision)
    except ValueError as exc:
        raise HTTPException(status_code=409 if request.repo_revision else 400, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Could not prepare requested repository: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="The requested repository could not be prepared.") from exc
    return RepositorySnapshot(result["repo_name"], Path(result["repo_path"]), result["repo_revision"]), decision


def _run_graph_sync(initial_state: dict, budget_tracker, snapshot: RepositorySnapshot) -> dict:
    """Run LangGraph synchronously inside an isolated thread with propagated budget context."""
    with request_budget_scope(budget_tracker), repository_scope(snapshot):
        for attempt in range(2):
            try:
                result = repomind_graph.invoke(initial_state)
            except RuntimeError:
                if attempt == 0:
                    continue
                raise
            if (result.get("final_report") or "").strip():
                return result
        raise RuntimeError("Empty response after retry")


@router.post("/query", response_model=QueryResponse)
async def execute_query(
    request: QueryRequest,
    req: Request,
    actor_id: str = Depends(get_actor_identity),
):
    """Execute a non-streaming query against RepoMind."""
    snapshot, decision = await _prepare_query(request, actor_id)

    with request_budget_scope() as budget:
        initial_state = {
            "user_query": request.query,
            **({"input_decision": decision} if decision is not None else {}),
            "chat_history": request.history[-6:],
            "actor_id": actor_id,
            "attempt_count": 0,
            "plan_reasoning": "",
            "tasks": [],
            "evidence": [],
            "verified_evidence": [],
            "is_sufficient": False,
            "missing_info_feedback": "",
            "trace_logs": [],
            "final_report": "",
        }

        try:
            result = await anyio.to_thread.run_sync(_run_graph_sync, initial_state, budget, snapshot)
        except Exception as e:
            logger.exception("Error executing RepoMind query: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An internal error occurred during query execution.",
            )

        report = redact_secrets(result.get("final_report", ""))[0]
        raw_logs_str = " ".join(result.get("trace_logs", []))
        status_val = "completed"
        if "[Rate Limiter]" in raw_logs_str and "limit" in report.lower():
            status_val = "rate_limited"
        elif "[Input Guardrail] Blocked" in raw_logs_str or "I cannot answer that question" in report:
            status_val = "blocked"

        usage = UsageMetrics(
            exa_calls=budget.exa_calls,
            context7_calls=budget.context7_calls,
            firecrawl_pages=budget.firecrawl_pages,
            cache_hits=budget.cache_hits,
            total_exa_usd=budget.total_exa_usd,
        )

        return QueryResponse(
            query=request.query,
            repo_revision=snapshot.revision,
            report=report,
            answer_sources=_redact_answer_sources(result.get("answer_sources", [])),
            trace_logs=[_sanitize_log(l) for l in result.get("trace_logs", [])],
            usage=usage,
            status=status_val,
        )


@router.post("/query/stream")
async def stream_query(
    request: QueryRequest,
    req: Request,
    actor_id: str = Depends(get_actor_identity),
):
    """
    Stream query execution traces, node progress, tokens, and final engineering report via SSE.
    """
    req_start = time.perf_counter()
    snapshot, decision = await _prepare_query(request, actor_id)
    return _stream_query(request, req, actor_id, snapshot, decision, req_start)


@router.post("/demo/repo/link")
async def link_trial_repository(payload: demo.DemoTarget, req: Request):
    demo.ensure_enabled()
    _, name = demo.normalize_repo(payload.repo_url)
    if demo.guest_slot.locked():
        raise HTTPException(429, "The trial is busy. Try again shortly.", headers={"Retry-After": "15"})
    async with demo.guest_slot:
        peer = req.client.host if req.client else "unknown"
        if not await anyio.to_thread.run_sync(demo.reserve_demo_import, payload.visitor_id, peer):
            raise HTTPException(429, "Trial repository limit reached for today (UTC). Sign in to continue.")
        return await anyio.to_thread.run_sync(demo.open_trial_repo, payload.visitor_id, name)


@router.post("/demo/query/stream")
async def stream_demo_query(payload: demo.DemoQuery, req: Request):
    start = time.perf_counter()
    snapshot = demo.resolve_snapshot(payload.visitor_id, payload.repo_url)
    if demo.guest_slot.locked():
        raise HTTPException(429, "The live demo is busy. Try again shortly.", headers={"Retry-After": "15"})
    await demo.guest_slot.acquire()
    try:
        peer = req.client.host if req.client else "unknown"
        if not await anyio.to_thread.run_sync(demo.reserve_demo_query, payload.visitor_id, peer):
            raise HTTPException(429, "Trial question limit reached for today (UTC). Sign in to continue.")
        history = [{"role": turn.role, "text": redact_secrets(turn.text)[0]} for turn in payload.history]
        request = QueryRequest(query=payload.query, history=history, response_style=payload.response_style)
        response = _stream_query(request, req, "public-demo", snapshot, None, start, guest=True)
    except BaseException:
        demo.guest_slot.release()
        raise

    body = response.body_iterator

    async def release_on_close():
        try:
            async for chunk in body:
                yield chunk
        finally:
            try:
                await body.aclose()
            finally:
                demo.guest_slot.release()

    response.body_iterator = release_on_close()
    return response


def _stream_query(request, req, actor_id, snapshot, decision, req_start, *, guest=False):
    async def event_generator() -> AsyncGenerator[str, None]:
        with request_budget_scope() as budget:
            initial_state = {
                "user_query": request.query,
                **({"input_decision": decision} if decision is not None else {}),
                "chat_history": request.history[-6:],
                "actor_id": actor_id,
                "demo_guest": guest,
                "attempt_count": 0,
                "plan_reasoning": "",
                "tasks": [],
                "evidence": [],
                "verified_evidence": [],
                "is_sufficient": False,
                "missing_info_feedback": "",
                "trace_logs": [],
                "final_report": "",
            }

            # 1. Initial Status Event
            status_msg = "Understanding your question"
            if decision and decision.get("plan_reasoning") == "__ROUTE__:web_research":
                status_msg = "Searching public sources"
            stage = "specialist" if snapshot.revision else "init"
            yield _format_sse(
                "status",
                {"stage": stage, "message": status_msg, "text": "", "repo_revision": snapshot.revision},
            )

            final_report = ""
            collected_logs = []
            verified_citations = []
            answer_sources = []
            streamed_live_tokens = False
            sse_queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()
            last_step_t = req_start
            ttft_ms: int | None = None

            def _on_live_token(tok: str) -> None:
                loop.call_soon_threadsafe(sse_queue.put_nowait, ("token", tok))

            cb_token = set_token_callback(_on_live_token)

            async def _produce_graph_events() -> None:
                try:
                    with repository_scope(snapshot):
                        for attempt in range(1 if guest else 2):
                            has_report = False
                            try:
                                async for event in repomind_graph.astream(initial_state, stream_mode="updates"):
                                    has_report |= any(bool(output.get("final_report", "").strip()) for output in event.values())
                                    await sse_queue.put(("event", event))
                            except RuntimeError:
                                if attempt == 0 and not has_report:
                                    continue
                                raise
                            if has_report:
                                await sse_queue.put(("done", None))
                                return
                    raise RuntimeError("Empty response after retry")
                except Exception as exc:
                    await sse_queue.put(("error", exc))

            producer_task = asyncio.create_task(_produce_graph_events())

            try:
                while True:
                    if await req.is_disconnected():
                        producer_task.cancel()
                        logger.info("Client disconnected from /query/stream for actor '%s'", actor_id)
                        return

                    kind, payload_item = await sse_queue.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        raise payload_item
                    if kind == "token":
                        if not streamed_live_tokens:
                            ttft_ms = int((time.perf_counter() - req_start) * 1000)
                        streamed_live_tokens = True
                        yield _format_sse("token", {"token": payload_item, "text": payload_item})
                        continue

                    now_t = time.perf_counter()
                    step_ms = int((now_t - last_step_t) * 1000)
                    last_step_t = now_t
                    event = payload_item
                    for node_name, node_output in event.items():
                        logger.info("[SSE Timing] node=%s step_ms=%d total_ms=%d", node_name, step_ms, int((now_t - req_start) * 1000))
                        logs = node_output.get("trace_logs", [])
                        if logs:
                            collected_logs.extend(logs)

                        if "answer_sources" in node_output:
                            answer_sources = node_output["answer_sources"]
                            verified_citations = [
                                f"{source['path']}:L{source['first']}-L{source['last']}"
                                for source in answer_sources
                            ]

                        if node_output.get("final_report", "").strip():
                            final_report = node_output["final_report"]

                        # Yield incremental stage progress
                        if node_name == "orchestrator_plan":
                            yield _format_sse(
                                "progress",
                                {
                                    "node": "planner",
                                    "stage": "planning",
                                    "message": "Understanding your question",
                                },
                            )
                        elif node_name in (
                            "repository_intelligence",
                            "debugging",
                            "change_impact",
                            "test_intelligence",
                        ):
                            yield _format_sse(
                                "progress",
                                {
                                    "node": node_name,
                                    "stage": "specialist",
                                    "message": "Looking through the repository",
                                },
                            )
                        elif node_name == "verify_citations":
                            verified = node_output.get("verified_evidence", [])
                            verified_citations = list(dict.fromkeys(
                                f"{e['file_path']}:L{e['start_line']}-L{e['end_line']}" for e in verified
                            ))
                            yield _format_sse(
                                "progress",
                                {
                                    "node": "citation_verifier",
                                    "stage": "verification",
                                    "message": "Checking the sources",
                                },
                            )

                final_report = redact_secrets(final_report)[0] if final_report else final_report
                answer_sources = _redact_answer_sources(answer_sources)

                # 2. Fallback token stream if no live synthesis tokens were emitted (e.g. guardrail or mock)
                if final_report and not streamed_live_tokens and not answer_sources:
                    words = final_report.split(" ")
                    for i, word in enumerate(words):
                        if await req.is_disconnected():
                            return
                        chunk = word + (" " if i < len(words) - 1 else "")
                        yield _format_sse("token", {"token": chunk, "text": chunk})
                        if i % 6 == 0:
                            await asyncio.sleep(0.01)

                # 3. Final Complete Event
                usage_dict = {
                    "exa_calls": budget.exa_calls,
                    "context7_calls": budget.context7_calls,
                    "firecrawl_pages": budget.firecrawl_pages,
                    "cache_hits": budget.cache_hits,
                    "total_exa_usd": budget.total_exa_usd,
                }

                total_ms = int((time.perf_counter() - req_start) * 1000)
                logger.info("[SSE Timing] complete total_ms=%d ttft_ms=%s", total_ms, ttft_ms)
                yield _format_sse(
                    "complete",
                    {
                        "report": final_report,
                        "text": "",
                        "trace_logs": [] if guest else [_sanitize_log(l) for l in collected_logs],
                        "verified_citations": verified_citations,
                        "answer_sources": answer_sources,
                        "repo_revision": snapshot.revision,
                        "usage": usage_dict,
                        "timing_ms": {"total_ms": total_ms, "ttft_ms": ttft_ms},
                        "done": True,
                    },
                )

            except Exception as e:
                logger.exception("Error in /query/stream: %s", e)
                yield _format_sse(
                    "error",
                    {"error": "RepoMind couldn’t complete this answer. Please try again."},
                )
            finally:
                reset_token_callback(cb_token)
                if not producer_task.done():
                    producer_task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
