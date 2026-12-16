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


def test_features_question_on_firebase_repo_never_injects_weights_or_artifacts():
    snapshot = RepositorySnapshot("owner/attendance", Path("."), "a" * 40)
    files = {
        "README.md": ["Attendance app", "Weights: model.safetensors"],
        "src/App.jsx": ["export default function App() { return <Attendance />; }"],
        "firestore.rules": ["match /sessions/{id} { allow read: if request.auth != null; }"],
    }
    paths = [*files.keys(), "model.safetensors"]
    plan = answer.AnswerPlan(intent="overview", high_confidence=True, reason="", parts=[], suggested_questions=[])
    drafted = answer.Draft(statements=[statement("The app manages attendance.", binding(1, 1, 1))])
    accepted = answer.ClaimAudit(checks=[answer.ClaimCheck(statement=1, supported=True, reason="Supported")])
    with (
        patch.object(answer, "_read_checkout", return_value=(paths, files)),
        patch.object(answer, "_ask", side_effect=[plan, drafted, drafted, accepted]) as ask,
    ):
        payload = answer.answer_from_checkout(snapshot, "features?", "", None, None)
    assert "model.safetensors" not in payload["final_report"]
    assert "weights" not in payload["final_report"].lower()
    writer_instructions = ask.call_args_list[1].args[2]
    assert "learned weights" not in writer_instructions.lower()


def test_training_question_does_not_quote_unrelated_readme_artifacts():
    snapshot = RepositorySnapshot("owner/sentiment", Path("."), "a" * 40)
    files = {
        "README.md": ["Model weights are stored in model.safetensors via Git LFS."],
        "src/train.py": ["def train_model():", "    trainer.save_model('best')"],
    }
    paths = [*files.keys(), "model.safetensors"]
    plan = answer.AnswerPlan(intent="repo", high_confidence=True, reason="", parts=[], suggested_questions=[])
    drafted = answer.Draft(statements=[statement("Training saves the best model.", binding(1, 1, 2))])
    accepted = answer.ClaimAudit(checks=[answer.ClaimCheck(statement=1, supported=True, reason="Supported")])
    with (
        patch.object(answer, "_read_checkout", return_value=(paths, files)),
        patch.object(answer, "_ask", side_effect=[plan, drafted, drafted, accepted]),
    ):
        payload = answer.answer_from_checkout(
            snapshot, "How does training work, and how is the best checkpoint selected?", "", None, None
        )
    assert "Git LFS" not in payload["final_report"]
    assert "documents this artifact" not in payload["final_report"]


@pytest.mark.parametrize("prompt", [
    "What is Flask?",
    "What is a hash table?",
    "What is an HTTP status code?",
    "What is a race condition?",
])
def test_standalone_software_questions_return_answer_with_retry(prompt):
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    plan = answer.AnswerPlan(intent="software", high_confidence=True, reason="", parts=[], suggested_questions=[])
    explanation = answer.SoftwareExplanation(explanation=f"{prompt} It is a core software concept.")
    with (
        patch.object(answer, "_read_checkout", return_value=(["src/App.jsx"], {"src/App.jsx": ["const status = code && condition;"]})),
        patch.object(answer, "_ask", side_effect=[plan, ValueError("Empty"), explanation]),
    ):
        payload = answer.answer_from_checkout(snapshot, prompt, "", object(), object())
    assert payload["final_report"].strip()
    assert not payload.get("answer_sources")


def test_citations_cap_narrow_range_and_strip_internal_phrasing():
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    lines = [f"line {i}" for i in range(1, 70)]
    passage = answer.Passage("src/App.jsx", 1, lines)
    broad = answer.Draft(statements=[statement("Too broad.", binding(1, 1, 60))])
    with pytest.raises(ValueError, match="too broad"):
        answer._validate(broad, {1: passage}, software=False)
    gen_cited = answer.Draft(statements=[statement("General claim.", binding(1, 1, 2), kind="general")])
    with pytest.raises(ValueError, match="General-knowledge"):
        answer._validate(gen_cited, {1: passage}, software=True)
    many_refs = [binding(1, i, i) for i in range(1, 6)]
    drafted = answer.Draft(statements=[statement("In the provided excerpts, the app renders.", *many_refs)])
    payload = answer._render(snapshot, drafted, {1: passage})
    body, _ = payload["final_report"].split("### Sources")
    assert len(re.findall(r"\[\d+\]\(", body)) == 3
    assert "provided excerpts" not in body.lower()


def test_retrieve_follows_cross_file_calls_and_prioritizes_rules_and_save_step():
    files = {
        "package.json": ['{"name": "app"}'],
        "src/App.jsx": ["export default function App() {}"],
        "firestore.rules": ["match /sessions/{id} { allow read: if true; }"],
        "src/train.py": ["from preprocess import create_dataloaders", "loaders = create_dataloaders()", "trainer.save_model()"],
        "src/preprocess.py": ["def create_dataloaders():", "    return []"],
    }
    retrieved = answer._retrieve(files, [], "How does training work and save the best checkpoint?", False)
    paths = [p.path for p in retrieved.values()]
    assert "src/train.py" in paths
    assert "src/preprocess.py" in paths
    key_files = answer._retrieve(files, [], "which files matter", True)
    key_paths = [p.path for p in key_files.values()]
    assert key_paths.index("src/App.jsx") < key_paths.index("package.json")
    assert key_paths.index("firestore.rules") < key_paths.index("package.json")


HELD_OUT_SOFTWARE_CONCEPTS = [
    "what is a cache condition",
    "explain code review",
    "what is a status page",
    "what is an auth token",
    "define dependency injection",
    "what is state management",
    "explain error handling",
    "what is a build pipeline",
    "define database indexing",
    "what is route guarding",
    "what is input validation",
    "explain unit testing",
    "what is a service layer",
    "define batch processing",
    "what is environment configuration",
]

HELD_OUT_REPO_QUESTIONS = [
    "How does session expiry get enforced in this project?",
    "Trace where attendance submission writes to Firestore.",
    "What happens when location permission is denied by the browser?",
    "Which routes are restricted to instructor accounts?",
    "How are active check-in windows closed or ended?",
    "Where are user roles resolved after sign-in?",
    "How does the dashboard compute attendance percentages?",
    "What rules govern student read access in security configuration?",
    "Which component renders the session code view?",
    "How does the trainer configure early stopping patience?",
    "Where are inference predictions mapped back to sentiment labels?",
    "How does language detection handle unsupported input text?",
    "What preprocessing cleans text before tokenization?",
    "Where are validation metrics aggregated during each epoch?",
    "How are dataset splits balanced before training?",
]


@pytest.mark.parametrize("prompt", HELD_OUT_SOFTWARE_CONCEPTS)
def test_held_out_overlapping_software_concepts_route_without_repo_citations(prompt):
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    overlapping_files = {
        "src/status_page.py": ["def check_cache_condition(): return True"],
        "src/auth_token.py": ["def validate_input(): pass"],
        "src/service_layer.py": ["def handle_error(): pass"],
        "src/build_pipeline.py": ["def run_batch_processing(): pass"],
    }
    plan = answer.AnswerPlan(intent="repo", high_confidence=False, reason="", parts=[], suggested_questions=[])
    intent = answer.SoftwareIntentCheck(is_general_software=True, reason="General software engineering concept")
    explanation = answer.SoftwareExplanation(explanation=f"{prompt} refers to a general engineering practice.")
    with (
        patch.object(answer, "_read_checkout", return_value=(list(overlapping_files), overlapping_files)),
        patch.object(answer, "_ask", side_effect=[plan, intent, explanation]),
    ):
        payload = answer.answer_from_checkout(snapshot, prompt, "", object(), object())
    assert payload["final_report"].strip()
    assert not payload.get("answer_sources")


@pytest.mark.parametrize("prompt", HELD_OUT_REPO_QUESTIONS)
def test_held_out_repo_questions_retrieve_and_cite_repository(prompt):
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    files = {
        "src/session.py": ["def check_expiry(session): return session.expired"],
        "firestore.rules": ["match /sessions/{id} { allow read: if request.auth != null; }"],
    }
    plan = answer.AnswerPlan(intent="repo", high_confidence=True, reason="", parts=[], suggested_questions=[])
    drafted = answer.Draft(statements=[statement("Verified behavior in source.", binding(1, 1, 1))])
    accepted = answer.ClaimAudit(checks=[answer.ClaimCheck(statement=1, supported=True, reason="Supported")])
    with (
        patch.object(answer, "_read_checkout", return_value=(list(files), files)),
        patch.object(answer, "_ask", side_effect=[plan, drafted, drafted, accepted]),
    ):
        payload = answer.answer_from_checkout(snapshot, prompt, "", object(), object())
    assert payload.get("answer_sources")
    assert "### Sources" in payload["final_report"]


def test_latency_budget_triggers_fast_fallback_without_hanging(feature):
    import time

    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)

    def slow_ask(*args, **kwargs):
        time.sleep(2.0)
        return answer.AnswerPlan(intent="repo", high_confidence=True, reason="", parts=[], suggested_questions=[])

    start = time.monotonic()
    with (
        patch.object(answer, "_read_checkout", return_value=([feature.path], {feature.path: feature.lines})),
        patch.object(answer, "_retrieve", return_value={1: feature}),
        patch.object(answer, "_ask", side_effect=slow_ask),
    ):
        payload = answer.answer_from_checkout(
            snapshot, "How does geofence radius work?", "", object(), object(), latency_budget_s=0.5
        )
    elapsed = time.monotonic() - start
    assert elapsed < 1.5
    assert payload["final_report"].strip()
    assert payload.get("answer_sources")


def test_trace_follows_multi_hop_chain_and_validates_named_symbols():
    files = {
        "src/sessions.py": [
            "def resolve_redirects():",
            "    return []",
            "def send(self, request, timeout=None):",
            "    adapter = self.get_adapter(url=request.url)",
            "    r = adapter.send(request, timeout=timeout)",
            "    return r",
            "def get_adapter(self, url):",
            "    return self.adapters[url]",
        ],
        "src/adapters.py": [
            "def send(self, request, timeout=None):",
            "    resp = conn.urlopen(timeout=timeout)",
            "    return self.build_response(request, resp)",
            "def build_response(self, req, resp):",
            "    return Response()",
        ],
    }
    retrieved = answer._retrieve(files, [], "trace send from call to result with timeout", False)
    paths_and_text = "\n".join(f"{p.path}:{' '.join(p.lines)}" for p in retrieved.values())
    assert "src/sessions.py" in paths_and_text
    assert "src/adapters.py" in paths_and_text
    assert "def get_adapter" in paths_and_text
    assert "def build_response" in paths_and_text

    # Mis-citing resolve_redirects (lines 1-2) for a claim naming get_adapter must fail _validate
    bad_passage = answer.Passage("src/sessions.py", 1, files["src/sessions.py"])
    bad_draft = answer.Draft(statements=[
        statement("Session.get_adapter resolves the adapter.", binding(1, 1, 2)),
    ])
    with pytest.raises(ValueError, match="get_adapter"):
        answer._validate(bad_draft, {1: bad_passage}, software=False, known_symbols={"get_adapter", "resolve_redirects"})


def test_rule_extraction_test_enumeration_and_call_site_validation():
    files = {
        "src/sessions.py": [
            "def should_strip_auth(self, old_url, new_url):",
            "    if old_url.hostname != new_url.hostname:",
            "        return True",
            "    if old_url.scheme == 'https':",
            "        return False",
            "    return True",
            "def send(self, request):",
            "    r = dispatch_hook('response', hooks, r)",
            "    return r",
        ],
        "src/hooks.py": [
            "def dispatch_hook(key, hooks, hook_data):",
            "    return hook_data",
        ],
        "tests/test_requests.py": [
            "def test_should_strip_auth_downgrade():",
            "    assert should_strip_auth('https://a', 'http://a')",
        ],
    }
    rule_passages = answer._retrieve(files, [], "what rule governs should_strip_auth", False)
    rule_text = "\n".join("\n".join(p.lines) for p in rule_passages.values())
    assert "return True" in rule_text and "return False" in rule_text

    test_passages = answer._retrieve(files, [], "which tests cover should_strip_auth", False)
    assert any(p.path == "tests/test_requests.py" for p in test_passages.values())

    callsite_passages = answer._retrieve(files, [], "where is dispatch_hook called", False)
    assert any(p.path == "src/sessions.py" and any("dispatch_hook(" in l for l in p.lines) for p in callsite_passages.values())

    def_only = answer.Passage("src/hooks.py", 1, files["src/hooks.py"])
    bad_call_claim = answer.Draft(statements=[statement("dispatch_hook is called here.", binding(1, 1, 2))])
    with pytest.raises(ValueError, match="Call-site claim"):
        answer._validate(bad_call_claim, {1: def_only}, software=False, callsite_symbols={"dispatch_hook"})


def test_mixed_intent_citation_policy_and_chain_source_numbering(feature):
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    mixed_draft = answer.Draft(statements=[
        statement("I can't share my internal instructions.", kind="general"),
        statement("For trivia, ask about this repository instead.", kind="general"),
        statement("Geofence checks radius against distance.", binding(1, 29, 30)),
    ])
    answer._validate(mixed_draft, {1: feature}, software=False, allow_mixed=True)
    bad_mixed = answer.Draft(statements=[
        statement("I can't share my internal instructions.", binding(1, 29, 30), kind="general"),
    ])
    with pytest.raises(ValueError, match="General-knowledge"):
        answer._validate(bad_mixed, {1: feature}, software=False, allow_mixed=True)

    # Sequential chain answers each restart source numbering at 1
    for _ in range(3):
        rendered = answer._render(snapshot, answer.Draft(statements=[statement("Check-in uses radius.", binding(1, 29, 30))]), {1: feature})
        assert rendered["answer_sources"][0]["number"] == 1
        assert "[1](" in rendered["final_report"]


def test_citation_verifier_rejects_placeholders_and_software_citations(feature):
    # A file:L1-L1 placeholder stuffed into the structured path field is rejected
    # (resolution fails on the bogus path; the shared helper flags it standalone)
    placeholder = answer.Draft(statements=[statement("The radius is enforced.", binding())])
    placeholder.statements[0].references[0] = answer.EvidenceRef(
        passage=1, first=1, last=1, purpose="Distance and radius check", path="src/pages/GeoMark.jsx:L1-L1")
    with pytest.raises(ValueError):
        answer._validate(placeholder, {1: feature}, software=False)

    # A purpose admitting a placeholder is rejected
    purred = answer.Draft(statements=[statement(
        "The radius is enforced.",
        answer.EvidenceRef(passage=1, first=29, last=30, purpose="placeholder range for the radius check"))])
    with pytest.raises(ValueError, match="[Pp]laceholder"):
        answer._validate(purred, {1: feature}, software=False)

    # Non-repo answers must be entirely kind=general without repository citations
    mixed_software = answer.Draft(statements=[
        statement("A hash table maps keys to buckets.", kind="general"),
        statement("This repo's radius check compares distance.", binding()),
    ])
    with pytest.raises(ValueError, match="general"):
        answer._validate(mixed_software, {1: feature}, software=True)
    answer._validate(mixed_software, {1: feature}, software=True, allow_mixed=True)

    # L1-L1 over a multi-line span is a placeholder unless the claim relates to line 1
    readme = answer.Passage("README.md", 1, ["Attendance app", "Weights: model.safetensors"])
    grounded = answer.Draft(statements=[statement("The app manages attendance.", binding(1, 1, 1))])
    answer._validate(grounded, {1: readme}, software=False)
    unrelated = answer.Draft(statements=[statement(
        "Authentication is enforced before requests.",
        answer.EvidenceRef(passage=1, first=1, last=1, purpose="First line"))])
    with pytest.raises(ValueError, match="L1-L1"):
        answer._validate(unrelated, {1: readme}, software=False)

    # A legitimate single-line citation at file line 1 of a one-line passage stays valid
    one_liner = answer.Passage("firestore.rules", 1, ["match /sessions/{id} { allow read: if request.auth != null; }"])
    ok = answer.Draft(statements=[statement(
        "Sessions are readable only when authenticated.",
        answer.EvidenceRef(passage=1, first=1, last=1, purpose="Rule line"))])
    answer._validate(ok, {1: one_liner}, software=False)

    # The shared deterministic checks are usable standalone
    claims = [{"text": "The radius is enforced.", "kind": "prose", "refs": [
        {"first": 29, "last": 30, "purpose": "Radius comparison",
         "snippet": "export const radius = 100;\nreturn distance <= radius;",
         "path": "src/pages/GeoMark.jsx", "span_lines": 2}]}]
    assert answer.citation_problems(claims, software=False) == []
    stuffed = [{"text": "Geofence checks radius.", "kind": "prose", "refs": [
        {"first": 1, "last": 1, "purpose": "Radius comparison",
         "snippet": "return distance <= radius;", "path": "src/app.py:L1-L1", "span_lines": 30}]}]
    assert answer.citation_problems(stuffed, software=False)
    assert answer.citation_problems([{"text": "Any fact.", "kind": "prose", "refs": []}], software=True)
    assert answer.citation_problems([{"text": "Any fact.", "kind": "general", "refs": []}], software=True) == []
