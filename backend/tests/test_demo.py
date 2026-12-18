"""Guest demo isolation and quota regressions."""
from concurrent.futures import ThreadPoolExecutor
import time
from unittest.mock import Mock
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.api import demo
from app.config import RepositorySnapshot
from app.main import app


def test_demo_quota_is_atomic_and_ignores_local_bypass(tmp_path, monkeypatch):
    monkeypatch.setenv("REPOMIND_LOCAL_UNLIMITED_QUERIES", "1")
    database = str(tmp_path / "demo.db")
    visitor = uuid4()
    with ThreadPoolExecutor(max_workers=4) as pool:
        allowed = list(pool.map(lambda _: demo.reserve_demo_query(visitor, "peer-a", database), range(8)))
    assert sum(allowed) == 5
    assert sum(demo.reserve_demo_query(uuid4(), "peer-a", database) for _ in range(12)) == 10
    assert sum(demo.reserve_demo_query(uuid4(), f"peer-{i}", database) for i in range(50)) == 35


def test_guest_scope_keeps_workspace_routes_protected(monkeypatch):
    monkeypatch.setattr(demo, "_snapshots", {})
    monkeypatch.setattr(demo, "_trials", {})
    monkeypatch.setenv("REPOMIND_DEMO_LIVE_ENABLED", "1")
    client = TestClient(app)
    payload = {"visitor_id": str(uuid4()), "query": "Explain the backend", "repo_url": "someone/private"}
    assert client.post("/demo/query/stream", json=payload).status_code == 409
    assert client.post("/demo/query/stream", json={**payload, "repo_url": "https://example.org/a/b"}).status_code == 400
    assert client.post("/demo/query/stream", json={**payload, "repo_revision": "a" * 40}).status_code == 422
    assert client.post("/demo/repo/link", json={"visitor_id": payload["visitor_id"], "repo_url": "https://example.org/a/b"}).status_code == 400
    for path in ("/repo/index", "/query", "/query/stream"):
        assert client.post(path, json={"repo_url": "someone/private", "query": "hi"}).status_code == 401
    # The active workspace talks directly to Supabase for history. Guests do not get a server history route.
    assert client.get("/conversations").status_code == 404


def test_guest_stream_uses_the_existing_graph_and_pinned_snapshot(tmp_path, monkeypatch):
    from app.api import routes
    import json

    monkeypatch.setenv("REPOMIND_DEMO_LIVE_ENABLED", "1")
    visitor = uuid4()
    revision = "a" * 40
    snapshot = RepositorySnapshot("example-org/other-repo", tmp_path, revision)
    expiry = time.monotonic() + 60
    entry = demo.TrialSnapshot(snapshot, 1, Mock(), expiry)
    monkeypatch.setattr(demo, "_snapshots", {"example-org/other-repo": entry})
    monkeypatch.setattr(demo, "_trials", {visitor: ("example-org/other-repo", expiry)})
    monkeypatch.setattr(demo, "reserve_demo_query", lambda visitor, peer: isinstance(visitor, UUID))
    monkeypatch.setattr(routes, "prepare_query_repo", lambda *args: (_ for _ in ()).throw(AssertionError("guest attempted import")))

    async def stream(state, **kwargs):
        from app.config import get_repo_snapshot
        assert state["demo_guest"] is True
        assert state["actor_id"] == "public-demo"
        assert get_repo_snapshot() == snapshot
        yield {"repository_answer": {"final_report": "Example answer.", "trace_logs": ["private debug"]}}

    monkeypatch.setattr(routes.repomind_graph, "astream", stream)
    client = TestClient(app)
    payload = {"visitor_id": str(visitor), "query": "Explain the repo",
               "repo_url": "https://github.com/example-org/other-repo.git"}
    assert client.post("/demo/query/stream", json={**payload, "visitor_id": str(uuid4())}).status_code == 409
    assert client.post("/demo/query/stream", json={**payload, "repo_url": "another/repo"}).status_code == 409
    response = client.post("/demo/query/stream", json=payload)
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    complete = next(event for event in events if event.get("done"))
    assert complete["repo_revision"] == revision
    assert complete["report"] == "Example answer."
    assert complete["trace_logs"] == []
    assert complete["timing_ms"]["total_ms"] >= 0
    assert not demo.guest_slot.locked()


def test_trial_import_quota_is_independent(tmp_path):
    database = str(tmp_path / "trial.db")
    visitor = uuid4()
    for _ in range(3):
        assert demo.reserve_demo_import(visitor, "peer", database)
    assert not demo.reserve_demo_import(visitor, "peer", database)
    assert demo.reserve_demo_query(visitor, "peer", database)


def test_trial_links_only_public_github_without_credentials(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    def get(url, **kwargs):
        assert session.trust_env is False
        assert kwargs["allow_redirects"] is False
        assert url.startswith("https://api.github.com/repos/example-org/")
        name = url.rsplit("/", 1)[-1]
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                               json=lambda: {"private": name == "private", "full_name": f"example-org/{name}",
                                             "size": 20_001 if name == "oversize" else 4})

    session = SimpleNamespace(get=get)
    monkeypatch.setattr(demo.requests, "Session", lambda: nullcontext(session))
    monkeypatch.setattr(demo, "_snapshots", {})
    monkeypatch.setattr(demo, "_trials", {})
    monkeypatch.setenv("REPOMIND_DEMO_LIVE_ENABLED", "1")
    monkeypatch.setattr(demo, "reserve_demo_import", lambda visitor, peer: True)
    revision = b"c" * 40

    def git(args, **kwargs):
        assert "credential.helper=" in args
        assert "http.followRedirects=false" in args
        assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
        if "fetch" in args:
            assert "https://github.com/example-org/public.git" in args
        if "rev-parse" in args:
            return revision
        if "ls-tree" in args:
            return b"100644 blob " + revision + b" 4\tREADME.md\0"
        return b""

    monkeypatch.setattr(demo.subprocess, "check_output", git)
    client = TestClient(app)
    visitor = uuid4()
    request = {"visitor_id": str(visitor)}
    assert client.post("/demo/repo/link", json={**request, "repo_url": "example-org/private"}).status_code == 403
    assert client.post("/demo/repo/link", json={**request, "repo_url": "example-org/oversize"}).status_code == 413
    linked = client.post("/demo/repo/link", json={**request, "repo_url": "https://github.com/example-org/public"})
    assert linked.status_code == 200
    assert linked.json() == {"name": "example-org/public", "url": "https://github.com/example-org/public",
                             "revision": revision.decode(), "indexed": True, "filesCount": 1}
    assert demo.resolve_snapshot(visitor, "example-org/public").revision == revision.decode()
