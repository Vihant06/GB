"""Guest demo isolation and quota regressions."""
from concurrent.futures import ThreadPoolExecutor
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
    monkeypatch.setattr(demo, "_ready", {})
    monkeypatch.setenv("REPOMIND_DEMO_LIVE_ENABLED", "1")
    monkeypatch.setattr(demo, "warm_catalog", lambda: None)
    client = TestClient(app)
    catalogue = client.get("/demo/repos")
    assert catalogue.status_code == 200
    assert len(catalogue.json()["repositories"]) >= 2
    assert all("repo_path" not in item for item in catalogue.json()["repositories"])
    payload = {"visitor_id": str(uuid4()), "query": "Explain the backend", "repo_url": "someone/private"}
    assert client.post("/demo/query/stream", json=payload).status_code == 403
    assert client.post("/demo/query/stream", json={**payload, "repo_url": "https://example.org/a/b"}).status_code == 400
    assert client.post("/demo/query/stream", json={**payload, "repo_revision": "a" * 40}).status_code == 422
    assert client.post("/demo/query/stream", json={**payload, "repo_url": "fastapi/fastapi"}).status_code == 503
    for path in ("/repo/index", "/query", "/query/stream"):
        assert client.post(path, json={"repo_url": "someone/private", "query": "hi"}).status_code == 401
    # The active workspace talks directly to Supabase for history. Guests do not get a server history route.
    assert client.get("/conversations").status_code == 404


def test_guest_stream_uses_the_existing_graph_and_pinned_snapshot(tmp_path, monkeypatch):
    from app.api import routes
    import json

    monkeypatch.setenv("REPOMIND_DEMO_LIVE_ENABLED", "1")
    revision = demo.CATALOG["fastapi/fastapi"][1]
    snapshot = RepositorySnapshot("fastapi/fastapi", tmp_path, revision)
    monkeypatch.setattr(demo, "_ready", {"fastapi/fastapi": (snapshot, 1)})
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
    response = client.post("/demo/query/stream",
                           json={"visitor_id": str(uuid4()), "query": "Explain the repo",
                                 "repo_url": "https://github.com/fastapi/fastapi.git"})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    complete = next(event for event in events if event.get("done"))
    assert complete["repo_revision"] == revision
    assert complete["report"] == "Example answer."
    assert complete["trace_logs"] == []
    assert complete["timing_ms"]["total_ms"] >= 0
    assert not demo.guest_slot.locked()
