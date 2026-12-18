"""Operator-approved snapshots and independent guest query admission."""
import asyncio
from contextlib import closing
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Literal
from uuid import UUID

import anyio
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.config import RepositorySnapshot
from app.database import _utc_day_str, connect_sqlite, init_db
from app.repo_manager import parse_github_url, prepare_query_repo

CATALOG = {
    "vihant06/attendencemanagement": ("Vihant06/AttendenceManagement", "ad48946b5977499e9404695c182a87a80523d1cc"),
    "fastapi/fastapi": ("fastapi/fastapi", "05e6df7e906c3decba377c37548019973f40bf15"),
}
_ready: dict[str, tuple[RepositorySnapshot, int]] = {}
_warm_task: asyncio.Task | None = None
guest_slot = asyncio.Lock()
_ip_key = (os.getenv("REPOMIND_DEMO_IP_SECRET") or secrets.token_hex(32)).encode()
logger = logging.getLogger(__name__)


class DemoTurn(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(max_length=1500)


class DemoQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    visitor_id: UUID
    repo_url: str = Field(max_length=240)
    query: str = Field(min_length=1, max_length=1200)
    history: list[DemoTurn] = Field(default_factory=list, max_length=6)
    response_style: Literal["balanced", "concise", "detailed"] = "balanced"


async def _warm() -> None:
    for key, (name, revision) in CATALOG.items():
        try:
            cached = await anyio.to_thread.run_sync(prepare_query_repo, name, revision)
            if cached["repo_revision"] != revision:
                raise ValueError("Unexpected checkout revision")
            _ready[key] = (RepositorySnapshot(name, Path(cached["repo_path"]), revision),
                           cached["total_files_count"])
        except Exception:
            logger.warning("Demo snapshot unavailable for %s", name)


def warm_catalog() -> None:
    global _warm_task
    if _warm_task is None and os.getenv("REPOMIND_DEMO_LIVE_ENABLED", "1") == "1":
        _warm_task = asyncio.create_task(_warm())


def catalog() -> list[dict]:
    return [
        {"name": name, "url": f"https://github.com/{name}", "revision": revision,
         "indexed": key in _ready, "filesCount": _ready[key][1] if key in _ready else None}
        for key, (name, revision) in CATALOG.items()
    ]


def resolve_snapshot(repo_url: str) -> RepositorySnapshot:
    try:
        owner, repo, _ = parse_github_url(repo_url)
    except ValueError:
        raise HTTPException(400, "Choose an approved public GitHub demo repository.") from None
    key = f"{owner}/{repo}".lower()
    if key not in CATALOG:
        raise HTTPException(403, "Sign in to import a new repository.")
    if os.getenv("REPOMIND_DEMO_LIVE_ENABLED", "1") != "1" or key not in _ready or not _ready[key][0].root.is_dir():
        raise HTTPException(503, "Live demo is warming up or unavailable. Try the recorded example.")
    return _ready[key][0]


def reserve_demo_query(visitor: UUID, peer: str, db_path: str | None = None) -> bool:
    """Reserve visitor, network and global UTC-day quotas in a single transaction."""
    init_db(db_path)
    now = time.time()
    day = _utc_day_str(now)
    ip = hmac.new(_ip_key, peer.encode(), hashlib.sha256).hexdigest()
    scopes = ((f"visitor:{visitor}", 5), (f"network:{ip}", 15), ("global", 50))
    try:
        with closing(connect_sqlite(db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM rate_limit_events WHERE event_type='demo_query' AND day_utc < ?", (day,),
            )
            for actor, limit in scopes:
                count = conn.execute(
                    "SELECT COUNT(*) FROM rate_limit_events WHERE actor_id=? AND event_type='demo_query' AND day_utc=?",
                    (actor, day),
                ).fetchone()[0]
                if count >= limit:
                    return False
            conn.executemany(
                "INSERT INTO rate_limit_events (actor_id,event_type,service,units,cost_usd,created_at,day_utc) "
                "VALUES (?, 'demo_query', 'demo', 1, 0, ?, ?)",
                [(actor, now, day) for actor, _ in scopes],
            )
        return True
    except sqlite3.Error:
        logger.warning("Demo quota storage unavailable")
        raise HTTPException(503, "Live demo temporarily unavailable.") from None
