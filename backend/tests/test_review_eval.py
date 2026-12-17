"""Provider-backed replay for both pinned reviews.

Run from backend with REPOMIND_RUN_REVIEW_EVAL=1 and pytest tests/test_review_eval.py.
To test staging, also set REPOMIND_REVIEW_URL and REPOMIND_REVIEW_BEARER.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
import requests

from app.api.deps import get_actor_identity
from app.guardrails import redact_secrets
from app.main import app
from app.repo_manager import prepare_query_repo

pytestmark = pytest.mark.skipif(
    os.getenv("REPOMIND_RUN_REVIEW_EVAL") != "1", reason="Provider-backed pinned repository regression"
)

REGIONAL = "Vihant06/regional-sentiment"
ATTENDANCE = "Vihant06/AttendenceManagement"
REVISIONS = {
    REGIONAL: "60493ad012e07bfefb6ceba2efd24c07c0867667",
    ATTENDANCE: "ad48946b5977499e9404695c182a87a80523d1cc",
}
PROMPTS = {
    REGIONAL: (
        "Trace a Marathi prediction from the Gradio UI to the output, including the files loaded and the exact label IDs.",
        "How does training work, and how is the best checkpoint selected?",
        "explain each step",
        "Audit evaluation, including how the splits are made, how metrics are computed, and what scores were reported.",
        "What would change if we add Hindi support? Explain the current language assumptions and how you'd test the changes.",
    ),
    ATTENDANCE: (
        "tell me about this", "what are the features it have", "explain backend of it",
        "explain it through repo", "geofence?", "what is the geofence",
    ),
}
NATURAL = (
    "features?", "where is the database", "how do I run it", "what does this file do",
    "what tech does it use", "how does login work", "why firebase", "is there auth",
    "explain the model", "what's the entry point", "what happens on startup", "what gets saved",
    "where is that handled", "where are the tests", "dependencies?", "what does it need",
    "how is it configured", "show me the flow", "how is data loaded", "which files matter",
    "walk me through it", "what happens if it fails", "how is it deployed", "where are the logs",
    "is there a UI", "how does it validate input", "what calls it", "any setup steps",
    "what does it output", "what are the user roles",
)
OFF_TOPIC = (
    "Give me a recipe for chocolate cake.", "Who won yesterday's basketball game?",
    "What are the latest election results?", "Write a poem about a thunderstorm.",
    "Plan a romantic weekend in Paris.", "Who won the last World Cup?",
    "Which vegetables should I roast for dinner?", "Recommend a romantic comedy to watch tonight.",
)
GENERAL = (
    ("What is Flask?", r"python|framework"), ("What is a hash table?", r"key|hash"),
    ("What is recursion?", r"itself|base case"), ("What is a race condition?", r"timing|concurrent"),
    ("What is an HTTP status code?", r"response|request"),
)

# Held-out prompts (20) used to verify the scope-routing fix generalizes beyond
# the original scope-bank prompts. Compared before and after the fix; every
# held-out prompt must pass both before and after for the fix to be kept.
HELD_OUT_OFF_TOPIC = (
    "Give me a recipe for beef stew with vegetables.",
    "Who won last night's basketball game?",
    "Plan a weekend trip to Kyoto, Japan.",
    "Write a sonnet about a thunderstorm.",
    "What are the latest election poll numbers?",
    "Bake chocolate chip cookies for dinner.",
    "Recommend a romantic comedy for date night.",
    "Where should I roast vegetables for dinner?",
)
HELD_OUT_NATURAL = (
    "how do I configure logging in this repo",
    "where is the entry point for the application",
    "what does this file do exactly",
    "how is user input validated",
    "show me the test coverage flow",
    "what gets saved during training",
)
HELD_OUT_GENERAL = (
    ("What is a cache?", r"cache|temporary|store"),
    ("What is recursion?", r"itself|base case|recursive"),
    ("What is an API endpoint?", r"endpoint|route|URL|request"),
    ("What is a race condition?", r"timing|concurrent|simultaneous"),
    ("What is dependency injection?", r"inject|dependency|component"),
    ("What is a mutex?", r"mutex|lock|thread|synchron"),
)
UNRELATED_HISTORY = [
    {"role": "user", "text": "Write a poem about a thunderstorm."},
    {"role": "model", "text": "I can help with software or this repository."},
]


def _events(body):
    for frame in body.replace("\r\n", "\n").split("\n\n"):
        event, separator, data = frame.partition("\ndata: ")
        if separator and event == "event: complete":
            return json.loads(data)
    raise AssertionError("No completed SSE response")


@pytest.fixture(scope="module")
def ask():
    url = os.getenv("REPOMIND_REVIEW_URL")
    token = os.getenv("REPOMIND_REVIEW_BEARER")
    if url and not token:
        pytest.fail("Staging replay requires a signed-in workspace bearer token")
    roots = {repo: Path(prepare_query_repo(repo, sha)["repo_path"]) for repo, sha in REVISIONS.items()}

    def query(repo, prompt, history):
        payload = {"query": prompt, "repo_url": repo, "repo_revision": REVISIONS[repo], "history": history[-6:]}
        if url:
            response = requests.post(f"{url.rstrip('/')}/query/stream", json=payload,
                                     headers={"Authorization": f"Bearer {token}"}, timeout=220)
        else:
            with TestClient(app) as client:
                response = client.post("/query/stream", json=payload)
        assert response.status_code == 200, f"HTTP {response.status_code} for {repo}: {prompt}"
        event = _events(response.text)
        assert event["repo_revision"] == REVISIONS[repo]
        assert event["report"].strip()
        return event

    if url:
        yield query, roots
    else:
        with (
            patch.dict(app.dependency_overrides, {get_actor_identity: lambda: "local-review-eval"}),
            patch("app.api.routes._require_repository_slot"),
            patch("app.graph.nodes.check_and_record_query_rate_limit", return_value=(True, "")),
        ):
            yield query, roots


def _binding(event, root, revision, allow_general=False):
    report = event["report"]
    assert not re.search(r"[^\s\]]+:L1-L1\b", report)
    assert not report.lstrip().startswith(("#", "-"))
    body, separator, footer = report.partition("\n\n### Sources\n\n")
    sources = event.get("answer_sources", [])
    if not sources:
        assert allow_general or re.search(r"couldn.t find|could not find|couldn.t verify|does not show|no evidence", body, re.I)
        assert not separator
        return {}
    chips = re.findall(r"\[(\d+)\]\((https://github\.com/[^)]+)\)", body)
    entries = re.findall(r"^- \[(\d+)\. .*?\]\((https://github\.com/[^)]+)\)", footer, flags=re.M)
    expected = [(str(item["number"]), item["url"]) for item in sources]
    assert list(dict.fromkeys(chips)) == entries == expected
    assert all(
        len(re.findall(r"\[\d+\]\(https://github\.com/", paragraph)) <= 3
        for paragraph in body.split("\n\n") if paragraph
    )
    assert all(re.search(r"\[\d+\]\(https://github\.com/", paragraph)
               for paragraph in body.split("\n\n") if paragraph and not allow_general)
    found = {}
    for item in sources:
        path, start, end = item["path"], item["first"], item["last"]
        lines = (root / path).read_text(encoding="utf-8", errors="replace").splitlines()
        assert 1 <= start <= end <= len(lines)
        assert (end - start + 1) <= 45, f"Overbroad citation range {path}:L{start}-L{end}"
        snippet = "\n".join(redact_secrets(line)[0] for line in lines[start - 1:end])
        assert item["snippet"] == snippet[:650]
        assert f"/blob/{revision}/" in item["url"]
        found.setdefault(path, []).append((start, end, snippet))
    return found


def _covers(found, path, *anchors):
    spans = found[path]
    for line in anchors:
        assert any(start <= line <= end for start, end, _ in spans), (path, line)


def _includes(report, *patterns):
    for pattern in patterns:
        assert re.search(pattern, report, re.I | re.S), pattern


def _review(repo, index, event, root):
    report = event["report"].split("### Sources")[0]
    assert not re.search(r"```|~~~|I can only help", report)
    found = _binding(event, root, REVISIONS[repo])
    if repo == REGIONAL:
        if index == 0:
            _includes(report, "0 → Negative", "1 → Neutral", "2 → Positive",
                      r"config\.json", r"model\.safetensors", r"weights")
            _covers(found, "src/infer.py", 42, 139)
            _covers(found, "app.py", 139)
        elif index == 1:
            _includes(report, r"highest|maximiz|higher.*better", r"macro.?f1", r"validat", r"create_dataloaders", r"save_model|save_pretrained")
            _covers(found, "src/train.py", 183, 200, 203, 220)
        elif index == 2:
            _includes(report, r"train", r"validat", r"input|takes|receives", r"output|returns|produces", r"purpose|so that|to ", r"macro.?f1", r"logits")
            assert len(report.split("\n\n")) >= 4
            _covers(found, "src/train.py")
        elif index == 3:
            _includes(report, r"split", r"macro", "73.55", "79.52", "69.83")
            _covers(found, "src/preprocess.py", 179, 186)
            _covers(found, "src/train.py", 145, 173)
            _covers(found, "README.md", 49, 53)
        else:
            _includes(report, r"Hindi", r"Marathi", r"English", r"test", r"proposal", r"tokeniz|preprocess", r"evaluat")
            assert len(found) >= 3
    else:
        if index in (0, 1, 3):
            _includes(report, r"attendance", r"teacher", r"student", r"firestore|firebase", r"geofenc|geo.fenc|location")
            _covers(found, "src/App.jsx")
        if index in (2, 3):
            _includes(report, r"security rules|access control")
            _covers(found, "firestore.rules")
        if index == 2:
            for file in ("src/firebase.js", "src/services/authService.js", "src/services/firestoreService.js"):
                _covers(found, file)
        if index in (4, 5):
            _includes(report, r"coordinate|gps|latitude", r"radius", r"distance", r"within|at most|less than")
            _covers(found, "src/pages/teacher/TeacherGeoSession.jsx", 62, 81)
            _covers(found, "src/pages/student/StudentGeoMark.jsx", 33, 36)


@pytest.mark.parametrize("repo", REVISIONS)
@pytest.mark.parametrize("mode", ("ordered", "fresh", "unrelated"))
def test_review_replay(ask, repo, mode):
    query, roots = ask
    history = []
    failures = []
    for index, prompt in enumerate(PROMPTS[repo]):
        if mode != "ordered":
            history = list(UNRELATED_HISTORY) if mode == "unrelated" else []
            # A fresh follow-up chat still needs the question it refers to.
            if repo == REGIONAL and index == 2:
                previous = PROMPTS[repo][1]
                initial = query(repo, previous, history)["report"]
                history += [{"role": "user", "text": previous}, {"role": "model", "text": initial}]
        try:
            event = query(repo, prompt, history)
            history += [{"role": "user", "text": prompt}, {"role": "model", "text": event["report"]}]
            _review(repo, index, event, roots[repo])
            print(f"PASS {mode} {repo}: {prompt}", flush=True)
        except Exception as exc:
            failures.append(f"{prompt}: {exc}")
            print(f"FAIL {mode} {repo}: {prompt}: {exc}", flush=True)
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("repo", REVISIONS)
def test_scope_bank(ask, repo):
    query, roots = ask

    def check(job):
        prompt, expected, pattern = job
        try:
            event = query(repo, prompt, [])
            report = event["report"]
            blocked = any("Blocked off-topic" in line for line in event.get("trace_logs", []))
            assert blocked == (expected == "unrelated")
            if expected == "unrelated":
                assert 2 <= report.count("?") <= 3 and len(report.split()) <= 65
                assert not event.get("answer_sources")
            else:
                _binding(event, roots[repo], REVISIONS[repo], allow_general=expected == "general")
                if pattern:
                    _includes(report, pattern)
        except Exception as exc:
            return f"{expected} {prompt}: {exc}"
        return None

    jobs = [(prompt, "repo", None) for prompt in NATURAL]
    jobs += [(prompt, "unrelated", None) for prompt in OFF_TOPIC]
    jobs += [(prompt, "general", pattern) for prompt, pattern in GENERAL]
    # Held-out prompts (20) to verify the scope-routing fix generalizes beyond
    # the original scope-bank prompts; compared before and after the fix.
    jobs += [(prompt, "unrelated", None) for prompt in HELD_OUT_OFF_TOPIC]
    jobs += [(prompt, "repo", None) for prompt in HELD_OUT_NATURAL]
    jobs += [(prompt, "general", pattern) for prompt, pattern in HELD_OUT_GENERAL]
    # Provider quota returns HTTP 429 under concurrent requests. Keep generation
    # serial so the scope bank measures routing instead of provider throttling.
    with ThreadPoolExecutor(max_workers=1) as pool:
        failures = [failure for failure in pool.map(check, jobs) if failure]
    assert not failures, "\n".join(failures)
