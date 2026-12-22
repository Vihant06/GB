from pathlib import Path
from unittest.mock import patch

import pytest

from app.config import RepositorySnapshot
from app.graph import repository_answer as answer


class WriterReached(BaseException):
    pass


@pytest.mark.parametrize("initially_retrieved", [False, True], ids=["retrieval-miss", "budget-trim"])
def test_exact_file_reaches_writer(initially_retrieved):
    path = "src/pipeline.py"
    marker = "return validate_checkpoint()"
    lines = [f"# {'background ' * 85}" for _ in range(330)] + [
        "def choose_checkpoint():", f"    {marker}",
    ]
    files = {path: lines, "README.md": ["# Project"]}
    ranked = {1: answer.Passage("README.md", 1, files["README.md"])}
    if initially_retrieved:
        ranked[2] = answer.Passage(path, 288, lines[287:])
    plan = answer.AnswerPlan(intent="repo", high_confidence=True, reason="", parts=[], suggested_questions=[])
    packets = []

    def invoke(model, schema, instructions, packet, *args, **kwargs):
        if schema is answer.AnswerPlan:
            return plan
        packets.append(packet)
        raise WriterReached

    with (
        patch.object(answer, "_read_checkout", return_value=(list(files), files)),
        patch.object(answer, "_retrieve", return_value=ranked),
        patch.object(answer, "_ask_budgeted", side_effect=invoke),
        pytest.raises(WriterReached),
    ):
        answer.answer_from_checkout(
            RepositorySnapshot("owner/project", Path("."), "a" * 40),
            f"What does choose_checkpoint do in {path}?", "", None, None,
        )
    assert marker in packets[-1]


def test_absence_claim_is_checked_against_pinned_tree():
    files = answer._SourceFiles()
    files.tracked_paths = frozenset({"src/pipeline.py", "assets/large.bin"})
    passages = {1: answer.Passage("src/pipeline.py", 8, ["def choose_checkpoint():", "    return 1"])}
    for filename, expected in [
        ("src/pipeline.py", "exists at this commit"),
        ("assets/large.bin", "couldn’t verify its contents"),
        ("src/missing.py", "does not contain"),
    ]:
        draft = answer.Draft(statements=[answer.Statement(kind="gap", text=f"I couldn't find {filename}.", references=[])])
        revised = answer._verify_file_gaps(draft, files, passages)
        assert expected in revised.statements[0].text


@pytest.mark.parametrize("path", [".env", "config/.env.production", "keys/id_rsa", "keys/tls.pem", "config/secrets.json"])
def test_exact_lookup_excludes_secret_paths(path):
    assert not answer._safe_source_path(path)


def test_citation_description_trims_between_words():
    assert answer._citation_description("The handler validates attendance", 23) == "The handler validates…"


@pytest.mark.parametrize("path", ["src/train.py", "jobs/build_classifier.py"])
def test_overview_reserves_training_evidence_without_filename_in_question(path):
    lines = ["# " + "background " * 85] * 43 + ["trainer.train()", "trainer.save_model(output_dir)"]
    files = {path: lines, "README.md": ["# Classifier"]}
    ranked = {1: answer.Passage("README.md", 1, files["README.md"]), 2: answer.Passage(path, 1, lines)}
    packets = []

    def invoke(model, schema, instructions, packet, *args, **kwargs):
        if schema is answer.AnswerPlan:
            return answer.AnswerPlan(intent="repo", high_confidence=True, reason="", parts=[], suggested_questions=[])
        packets.append(packet)
        raise WriterReached

    with (
        patch.object(answer, "_read_checkout", return_value=(list(files), files)),
        patch.object(answer, "_retrieve", return_value=ranked),
        patch.object(answer, "_ask_budgeted", side_effect=invoke),
        pytest.raises(WriterReached),
    ):
        answer.answer_from_checkout(
            RepositorySnapshot("owner/project", Path("."), "a" * 40),
            "What does this app do, and where should I start?", "", None, None,
        )
    assert f"| {path} |" in packets[-1]
    assert "trainer.train()" in packets[-1]


def test_overview_roles_for_non_ml_app():
    selected = answer._overview_evidence({
        "README.md": ["# Web app"],
        "bin/bootstrap.js": ["server.listen(3000)"],
        "docs/tutorial.md": ["model.fit(data)", "trainer.train()"],
        "test/example.py": ["trainer.train()"],
    })
    assert {role: passage.path for role, passage in selected} == {
        "README": "README.md", "entry point": "bin/bootstrap.js",
    }


def test_overview_timeout_fallback_uses_reserved_sources():
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    passages = {
        1: answer.Passage("README.md", 2, ["A classifier for text."]),
        2: answer.Passage("bin/start.py", 4, ["server.launch()"]),
        3: answer.Passage("jobs/learn.py", 6, ["trainer.train()"]),
        4: answer.Passage("jobs/score.py", 8, ["accuracy_score(predicted, expected)"]),
    }
    result = answer._fast_retrieval_fallback(
        snapshot, "What does this project do?", passages, software=False,
        overview={1: "README", 2: "entry point", 3: "training", 4: "evaluation"},
    )
    assert "incomplete" in result["final_report"].lower()
    assert {source["path"] for source in result["answer_sources"]} == {p.path for p in passages.values()}


def test_coverage_adds_omitted_roles_without_duplication():
    passages = {1: answer.Passage("cli/start.py", 4, ["server.launch()"]),
                2: answer.Passage("jobs/learn.py", 5, ["trainer.train()"])}
    draft = answer.Draft(statements=[answer.Statement(kind="prose", text="It starts the server.", references=[
        answer.EvidenceRef(passage=1, first=4, last=4, purpose="Starts the server")])])
    result = answer._complete_role_coverage(draft, passages, {1: "entry point", 2: "training"})
    assert len(result.statements) == 2
    assert result.statements[-1].references[0].passage == 2


@pytest.mark.parametrize("question", [
    "Does this repository contain src/train.py?",
    "Does this repository contain `src/train.py` at the linked commit? Verify the exact path against the pinned Git tree and link to that tree. Scope your conclusion to that path. If you can’t verify the tree, say so.",
])
def test_exact_absence_cites_only_manifest(question):
    snapshot = RepositorySnapshot("owner/project", Path("."), "a" * 40)
    files = answer._SourceFiles({"docs/guide.md": ["Some unrelated text"]})
    files.tracked_paths = frozenset(files)
    with patch.object(answer, "_read_checkout", return_value=(list(files), files)):
        result = answer.answer_from_checkout(snapshot, question, "", None, None)
    assert f"https://github.com/owner/project/tree/{snapshot.revision}" in result["final_report"]
    assert "does not contain" in result["final_report"]
    assert not result.get("answer_sources")


@pytest.mark.parametrize(("claim", "caught"), [
    ("I couldn't find src/train.py.", True),
    ("src/train.py does not exist.", True),
    ("src/train.py is missing.", True),
    ("No training script is available.", True),
    ("The repository lacks src/train.py.", True),
    ("There is no src/train.py.", True),
    ("The repository has no way to train a model.", True),
    ("You would need to create src/train.py from scratch.", False),
])
def test_existing_absence_checker_wording(claim, caught):
    files = answer._SourceFiles()
    files.tracked_paths = frozenset({"src/train.py"})
    draft = answer.Draft(statements=[answer.Statement(kind="gap", text=claim, references=[])])
    assert (answer._verify_file_gaps(draft, files, {}).statements[0].text != claim) is caught


def test_structured_absence_is_verified_even_without_negative_prose():
    files = answer._SourceFiles()
    files.tracked_paths = frozenset()
    draft = answer.Draft.model_validate({"statements": [{
        "kind": "gap", "text": "About your question.", "references": [], "missing_paths": ["src/train.py"],
    }]})
    assert "does not contain" in answer._verify_file_gaps(draft, files, {}).statements[0].text


def test_feature_absence_reads_language_detection_outside_initial_evidence():
    files = answer._SourceFiles({
        "src/infer.py": ["import langdetect", "", "def detect_language(text):", "    return langdetect.detect(text)"],
        "README.md": ["Text classifier"],
    })
    files.tracked_paths = frozenset(files)
    passages = {1: answer.Passage("README.md", 1, files["README.md"])}
    draft = answer.Draft(statements=[answer.Statement(
        kind="gap", text="No evidence was found for a language detection component, so routing cannot be confirmed.", references=[])])
    revised = answer._verify_file_gaps(draft, files, passages)
    ref = revised.statements[0].references[0]
    assert passages[ref.passage].path == "src/infer.py"
    assert "detect_language" in revised.statements[0].text


def test_unverified_behavior_reports_search_scope():
    files = answer._SourceFiles({"src/main.py": ["def start():", "    return True"]})
    draft = answer.Draft(statements=[answer.Statement(
        kind="prose", text="The app does not support scheduled export.", references=[])])
    result = answer._verify_file_gaps(draft, files, {})
    assert "searched declarations in 1 readable source files" in result.statements[0].text
    assert "export" in result.statements[0].text
    assert "does not support" not in result.statements[0].text
