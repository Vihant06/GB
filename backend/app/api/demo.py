"""Bounded guest imports and independent guest query admission."""
import asyncio
from contextlib import closing
from dataclasses import dataclass
import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.config import RepositorySnapshot
from app.database import _utc_day_str, connect_sqlite, init_db
from app.repo_manager import parse_github_url

guest_slot = asyncio.Lock()
_ip_key = (os.getenv("REPOMIND_DEMO_IP_SECRET") or secrets.token_hex(32)).encode()
logger = logging.getLogger(__name__)
_TRIAL_SECONDS = 1800
_MAX_CACHE = 8
_MAX_PACK_BYTES = 32 * 1024 * 1024
_MAX_TREE_BYTES = 32 * 1024 * 1024
_MAX_FILES = 5000


class DemoTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    visitor_id: UUID
    repo_url: str = Field(max_length=240)


class DemoTurn(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(max_length=1500)


class DemoQuery(DemoTarget):
    query: str = Field(min_length=1, max_length=1200)
    history: list[DemoTurn] = Field(default_factory=list, max_length=6)
    response_style: Literal["balanced", "concise", "detailed"] = "balanced"


@dataclass
class TrialSnapshot:
    snapshot: RepositorySnapshot
    files_count: int
    directory: TemporaryDirectory
    expires_at: float


_snapshots: dict[str, TrialSnapshot] = {}
_trials: dict[UUID, tuple[str, float]] = {}


def ensure_enabled() -> None:
    if os.getenv("REPOMIND_DEMO_LIVE_ENABLED", "1") != "1":
        raise HTTPException(503, "The live trial is temporarily unavailable.")


def normalize_repo(repo_url: str) -> tuple[str, str]:
    try:
        owner, repo, _ = parse_github_url(repo_url)
    except ValueError:
        raise HTTPException(400, "Enter a public GitHub repository URL or owner/repository.") from None
    return f"{owner}/{repo}".lower(), f"{owner}/{repo}"


def _anonymous_git(root: Path, *args: str, timeout: int = 5) -> bytes:
    git_env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("GIT_", "GCM_"))}
    git_env.update(HOME=str(root), USERPROFILE=str(root), GIT_CONFIG_NOSYSTEM="1",
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1",
                   LC_ALL="C")
    command = ["git", "-c", "credential.helper=", "-c", "http.followRedirects=false",
               "-c", "fetch.unpackLimit=1", *args]
    if args[0] == "fetch" and os.name == "posix":
        # Keep the fetch in one pack and bound its size in Git's worker processes.
        command = [sys.executable, "-c",
                   "import os, resource, sys; "
                   "limit = int(sys.argv[1]); resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit)); "
                   "os.execvp(sys.argv[2], sys.argv[2:])", str(_MAX_PACK_BYTES), *command]
    result = subprocess.run(command, cwd=root, env=git_env, capture_output=True, timeout=timeout)
    if result.returncode == 0:
        return result.stdout
    if any(error in result.stderr.lower() for error in (b"could not read username", b"repository not found",
                                                        b"authentication failed")):
        raise HTTPException(403, "The trial can only open publicly accessible GitHub repositories.")
    if b"file size limit" in result.stderr.lower() or b"died of signal 25" in result.stderr.lower():
        raise HTTPException(413, "This repository is too large for the trial.")
    raise HTTPException(503, "The public snapshot could not be prepared. Try again later.")


def open_trial_repo(visitor: UUID, name: str) -> dict:
    """Fetch a temporary bare public snapshot without touching workspace checkouts."""
    key, name = normalize_repo(name)
    url = f"https://github.com/{name}.git"
    now = time.monotonic()
    for old, entry in list(_snapshots.items()):
        if entry.expires_at <= now:
            entry.directory.cleanup()
            del _snapshots[old]
    for actor, (_, expiry) in list(_trials.items()):
        if expiry <= now:
            del _trials[actor]

    entry = _snapshots.get(key)
    if entry is None:
        if len(_snapshots) >= _MAX_CACHE:
            raise HTTPException(429, "The trial repository cache is full. Try again later.")
        directory = TemporaryDirectory(prefix="repomind-trial-")
        root = Path(directory.name)

        try:
            _anonymous_git(root, "init", "--bare", "--template=")
            _anonymous_git(root, "fetch", "--depth=1", "--no-tags", "--no-recurse-submodules", url, "HEAD", timeout=35)
            revision = _anonymous_git(root, "rev-parse", "FETCH_HEAD").decode().strip()
            if not re.fullmatch("[0-9a-f]{40}", revision):
                raise ValueError("Unexpected revision")
            entries = _anonymous_git(root, "ls-tree", "-r", "-l", "-z", revision).split(b"\0")
            blobs = [entry.split(b"\t", 1)[0].split() for entry in entries if entry]
            sizes = [int(parts[3]) for parts in blobs if len(parts) == 4 and parts[1] == b"blob"]
            if len(sizes) > _MAX_FILES or sum(sizes) > _MAX_TREE_BYTES:
                raise HTTPException(413, "This repository exceeds the trial's file or source size limit.")
            entry = TrialSnapshot(RepositorySnapshot(name, root, revision), len(sizes), directory,
                                  time.monotonic() + _TRIAL_SECONDS)
            _snapshots[key] = entry
        except BaseException as exc:
            directory.cleanup()
            if isinstance(exc, (OSError, ValueError, subprocess.SubprocessError)):
                raise HTTPException(503, "The public snapshot could not be prepared. Try again later.") from None
            raise
    else:
        # Recheck anonymous access before giving another visitor a cached snapshot.
        try:
            _anonymous_git(entry.snapshot.root, "ls-remote", "--exit-code", url, "HEAD", timeout=10)
        except (OSError, subprocess.SubprocessError):
            raise HTTPException(503, "GitHub could not verify this repository right now.") from None
    _trials[visitor] = (key, entry.expires_at)
    return {"name": entry.snapshot.name, "url": f"https://github.com/{entry.snapshot.name}",
            "revision": entry.snapshot.revision, "indexed": True, "filesCount": entry.files_count}


def resolve_snapshot(visitor: UUID, repo_url: str) -> RepositorySnapshot:
    ensure_enabled()
    key, _ = normalize_repo(repo_url)
    grant = _trials.get(visitor)
    entry = _snapshots.get(key)
    if not grant or grant[0] != key or grant[1] <= time.monotonic() or not entry or not entry.snapshot.root.is_dir():
        raise HTTPException(409, "Open the public repository in this trial before asking a question.")
    return entry.snapshot


def _reserve(visitor: UUID, peer: str, kind: Literal["demo_query", "demo_import"],
             limits: tuple[int, int, int], db_path: str | None) -> bool:
    init_db(db_path)
    now = time.time()
    day = _utc_day_str(now)
    ip = hmac.new(_ip_key, peer.encode(), hashlib.sha256).hexdigest()
    scopes = zip((f"visitor:{visitor}", f"network:{ip}", "global"), limits)
    try:
        with closing(connect_sqlite(db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM rate_limit_events WHERE event_type=? AND day_utc < ?", (kind, day))
            rows = list(scopes)
            for actor, limit in rows:
                count = conn.execute(
                    "SELECT COUNT(*) FROM rate_limit_events WHERE actor_id=? AND event_type=? AND day_utc=?",
                    (actor, kind, day),
                ).fetchone()[0]
                if count >= limit:
                    return False
            conn.executemany(
                "INSERT INTO rate_limit_events (actor_id,event_type,service,units,cost_usd,created_at,day_utc) "
                "VALUES (?, ?, 'demo', 1, 0, ?, ?)",
                [(actor, kind, now, day) for actor, _ in rows],
            )
        return True
    except sqlite3.Error:
        logger.warning("Trial quota storage unavailable")
        raise HTTPException(503, "The trial is temporarily unavailable.") from None


def reserve_demo_query(visitor: UUID, peer: str, db_path: str | None = None) -> bool:
    return _reserve(visitor, peer, "demo_query", (5, 15, 50), db_path)


def reserve_demo_import(visitor: UUID, peer: str, db_path: str | None = None) -> bool:
    return _reserve(visitor, peer, "demo_import", (3, 6, 15), db_path)
