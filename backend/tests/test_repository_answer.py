"""Deterministic contract checks for checkout retrieval and claim rendering."""
from pathlib import Path
import re
from unittest.mock import patch

import pytest

from app.config import RepositorySnapshot
from app.graph import repository_answer as answer


@pytest.fixture
def feature():
    lines = ["export const radius = 100;", "return distance <= radius;"]
    return answer.Passage("src/pages/GeoMark.jsx", 29, lines)


def binding(number=1, first=29, last=30):
    return answer.EvidenceRef(passage=number, first=first, last=last, purpose="Distance and radius check")


def statement(text, *refs, kind="prose"):
    return answer.Statement(text=text, kind=kind, references=list(refs))


def test_body_and_path_retrieval_finds_multiple_files():
    files = {
        "README.md": ["Vite starter"],
        "src/pages/GeoMark.jsx": ["function geofence() { return distance <= radius; }"],
        "src/pages/GeoSession.jsx": ["const [radius, setRadius] = useState(100);"],
        "firestore.rules": ["match /sessions/{id} { allow read: if request.auth != null; }"],
    }
    parts = [
        answer.SearchPart(requirement="Student geofence", keywords=["distance"], files=["src/pages/GeoMark.jsx"]),
        answer.SearchPart(requirement="Session creation", keywords=["radius"], files=["src/pages/GeoSession.jsx"]),
        answer.SearchPart(requirement="Security", keywords=["allow", "auth"], files=[]),
    ]
    paths = [p.path for p in answer._retrieve(files, parts, "How is the radius enforced?", False).values()]
    assert paths[:3] == ["src/pages/GeoMark.jsx", "src/pages/GeoSession.jsx", "firestore.rules"]


def test_claim_chips_footer_and_exact_source_are_bound(feature):
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    drafted = answer.Draft(statements=[
        statement("Check-in is allowed inside the radius.", binding()),
        statement("The default radius is 100 meters.", binding(), kind="bullet"),
        statement(feature.lines[-1], binding(first=30), kind="code"),
    ])
    answer._validate(drafted, {1: feature}, software=False, allow_code=True)
    payload = answer._render(snapshot, drafted, {1: feature})
    body, footer = payload["final_report"].split("### Sources")
    assert body.startswith("Check-in is allowed inside the radius. [1]")
    assert body.count("[1](") == 2 and body.count("[2](") == 1
    assert "src/pages/GeoMark.jsx" in footer and "Distance and radius check" in footer
    assert not re.search(r":L\d+-L\d+", body)
    for source in payload["answer_sources"]:
        assert source["url"].count("a" * 40) == 1
        assert source["url"] in body and footer.count(source["url"]) == 1
        assert source["snippet"] == "\n".join(feature.lines[source["first"] - 29:source["last"] - 28])
    assert payload["answer_sources"][1]["url"].endswith("#L30")


@pytest.mark.parametrize("invalid", [
    statement("Uncited implementation claim."),
    statement("Out of range.", binding(last=31)),
    statement("Unknown passage.", binding(number=2)),
    statement("Raw source.jsx:L1-L1", binding()),
    statement("Inserted \n```example```", binding()),
])
def test_invalid_claims_cannot_render(feature, invalid):
    with pytest.raises(ValueError):
        answer._validate(answer.Draft(statements=[invalid]), {1: feature}, software=False)


def test_unquoted_code_cannot_render(feature):
    draft = answer.Draft(statements=[
        statement("Check-in uses a radius.", binding()),
        statement("return distance < radius;", binding(first=30), kind="code"),
    ])
    with pytest.raises(ValueError, match="exact quote"):
        answer._validate(draft, {1: feature}, software=False, allow_code=True)


def test_empty_response_is_retried_and_only_audited_text_is_rendered(feature):
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    drafted = answer.Draft(statements=[statement("The draft claims exactly 100 meters.", binding())])
    audited = answer.Draft(statements=[statement("Check-in compares distance to the radius.", binding())])
    plan = answer.AnswerPlan(intent="repo", high_confidence=True, reason="", parts=[], suggested_questions=[])
    accepted = answer.ClaimAudit(checks=[answer.ClaimCheck(statement=1, supported=True, reason="Contains check")])
    with (
        patch.object(answer, "_read_checkout", return_value=([feature.path], {})),
        patch.object(answer, "_retrieve", return_value={1: feature}),
        patch.object(answer, "_ask", side_effect=[plan, ValueError("Empty response"), drafted, audited, accepted]) as ask,
    ):
        payload = answer.answer_from_checkout(snapshot, "explain it", "User: How is check-in handled?", None, None)
    assert ask.call_count == 5
    assert feature.lines[-1] in ask.call_args.args[-1]
    assert "compares distance" in payload["final_report"]
    assert "draft claims" not in payload["final_report"]
