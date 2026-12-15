"""Run with the pinned repository in REPOMIND_EVAL_ROOT or the managed cache."""

import os
from pathlib import Path

import pytest
from git import Repo

from app.config import RepositorySnapshot
from app.api.routes import _run_graph_sync
from app.budget import request_budget_scope

SHA = "60493ad012e07bfefb6ceba2efd24c07c0867667"
ROOT = Path(
    os.getenv(
        "REPOMIND_EVAL_ROOT",
        Path(__file__).resolve().parents[1]
        / "data/repositories/managed/vihant06/regional-sentiment",
    )
)
ORIGINAL = [
    "Trace what happens from the moment I submit Marathi text in the app to the moment it shows Positive, Neutral, or Negative. Identify the entry point, tokenizer, model or checkpoint, and label mapping. Cite the exact functions and lines at each handoff.",
    "Show me the relevant training code and explain each step in order, from loading the datasets to saving the best checkpoint. Which model is fine-tuned, and how does the code decide which checkpoint is best? Cite the code for both the model initialization and the training loop.",
    "Where is the explanation of each step? Walk me through them like I’m a junior developer. For each step, tell me what goes in, what comes out, and why it matters.",
    "What evidence does this repo provide that the model works well on English and Marathi? Trace the dataset splits and metric calculations, then find any checked-in results. Separate the scores the repo actually reports from the metrics the code is configured to compute. Cite both.",
    "If I add Hindi as a supported language, which files would need to change across training, evaluation, inference, and the UI? Trace any language-specific assumptions, identify which parts could already handle Hindi input, and propose the smallest set of tests that would verify support. Cite the current code behind each conclusion.",
]
ALTERNATE = [
    "Follow the prediction pipeline through the UI, tokenizer, weights and label mapping for a Marathi sentence.",
    "Walk through fine-tuning and show training code. How is the winning checkpoint selected?",
    "Break it down step by step, including the inputs, outputs and purpose.",
    "Audit performance by language. Compare dataset splits, configured metrics and reported scores.",
    "How could we introduce Hindi as another language? Review pipeline changes, assumptions and tests.",
]


ANCHORS = {
    "binding": [".click(", "fn=analyze_sentiment"],
    "handler": ["get_predictor()", ".predict(text)", 'result["probabilities"]'],
    "loading": ["config.json", "AutoTokenizer", "XLMRobertaForSequenceClassification"],
    "weights": ["models/best_model/model.safetensors"],
    "detection": ["detect(text)", "Other/Unknown"],
    "encoding": ["self.tokenizer(", "self.model(", "softmax"],
    "labels": ['0: "Negative"', '1: "Neutral"', '2: "Positive"'],
    "selection": ["argmax", "LABEL_MAPPING[predicted_class_id]"],
    "base model": ["xlm-roberta-base"],
    "data": ["create_dataloaders", "train_dataset", "val_dataset"],
    "metrics": ["argmax", "precision_recall_fscore_support", "macro_f1"],
    "initialization": ["AutoModelForSequenceClassification", "num_labels=3"],
    "training": [
        'metric_for_best_model="macro_f1"',
        "greater_is_better=True",
        "EarlyStoppingCallback(",
        "trainer.train(",
    ],
    "export": ["trainer.save_model", "tokenizer.save_pretrained"],
    "splits": ["sentiment_train.csv", "MahaSent_All_Test.csv", "concat"],
    "test languages": ['languages == "en"', 'languages == "mr"'],
    "validation languages": ["'en'", "'mr'", "mask"],
    "language mapping": ["English", "Marathi"],
    "interface": ["experimental"],
    "results": ["73.55%", "79.52%", "69.83%"],
}


def ask(question, history):
    with request_budget_scope() as budget:
        result = _run_graph_sync(
            dict(
                user_query=question,
                chat_history=history,
                actor_id="release-eval",
                attempt_count=0,
                tasks=[],
                evidence=[],
                verified_evidence=[],
                trace_logs=[],
                final_report="",
                plan_reasoning="",
                is_sufficient=False,
                missing_info_feedback="",
            ),
            budget,
            RepositorySnapshot("Vihant06/regional-sentiment", ROOT, SHA),
        )
    report = result["final_report"]
    assert report.strip() and "Missing evidence" not in report, report
    assert result["verified_evidence"], report
    for item in result["verified_evidence"]:
        path, lo, hi = item["file_path"], item["start_line"], item["end_line"]
        source = Repo(ROOT).git.show(f"{SHA}:{path}").splitlines()
        assert item["source_text"] == "\n".join(source[lo - 1 : hi])
        for anchor in ANCHORS[item["goal"]]:
            assert anchor in item["source_text"], (anchor, path, lo, hi)
        assert f"/blob/{SHA}/{path}#L{lo}-L{hi}" in report
    history.extend([dict(role="user", text=question), dict(role="model", text=report)])
    return report, result["verified_evidence"]


@pytest.mark.parametrize(
    "questions", [ORIGINAL, ALTERNATE], ids=["review", "paraphrase"]
)
@pytest.mark.parametrize("index", range(5))
def test_workflow(questions, index, monkeypatch):
    if not ROOT.is_dir():
        pytest.skip("Set REPOMIND_EVAL_ROOT to the pinned regional-sentiment checkout")
    assert Repo(ROOT).head.commit.hexsha == SHA
    monkeypatch.setenv("REPOMIND_LOCAL_UNLIMITED_QUERIES", "1")
    history = []
    if index == 2:
        ask(questions[1], history)
    report, evidence = ask(questions[index], history)

    def cited(path, line):
        return any(
            e["file_path"] == path and e["start_line"] <= line <= e["end_line"]
            for e in evidence
        )

    if index == 0:
        assert all(
            s in report
            for s in [
                "0 → Negative",
                "1 → Neutral",
                "2 → Positive",
                "config.json",
                "model.safetensors",
                "weights",
            ]
        )
        assert cited("app.py", 74) and cited("src/infer.py", 75)
        assert (
            cited("src/infer.py", 42)
            and cited("src/infer.py", 139)
            and cited("app.py", 139)
        )
    elif index == 1:
        assert cited("src/train.py", 177) and cited("src/train.py", 36)
        assert "highest validation macro F1" in report and "xlm-roberta-base" in report
        assert "src/train.py#L183-L220" in report and "trainer.train(" in report
    elif index == 2:
        assert len(evidence) >= 5
        for e in evidence:
            assert all(word in e["claim"] for word in ["Input", "Output", "Purpose"])
    elif index == 3:
        assert (
            cited("src/preprocess.py", 179)
            and cited("src/train.py", 153)
            and cited("README.md", 52)
        )
        assert all(
            s in report for s in ["79.52%", "69.83%", "macro_f1", "sentiment_train.csv"]
        )
    else:
        assert all(
            s in report
            for s in ["Hindi", "Proposed tests", "fallback", "validation", "UI"]
        )
        assert len({e["file_path"] for e in evidence}) >= 5


def test_conversation_replay(monkeypatch):
    if not ROOT.is_dir():
        pytest.skip("Set REPOMIND_EVAL_ROOT to the pinned checkout")
    monkeypatch.setenv("REPOMIND_LOCAL_UNLIMITED_QUERIES", "1")
    history = []
    for question in ORIGINAL:
        report, evidence = ask(question, history)
        if question == ORIGINAL[2]:
            assert "highest validation macro F1" in report
            assert "trainer.train(" not in report
    assert "Hindi" in report and "Proposed tests" in report
    ask(ALTERNATE[1], history)
    ask(ORIGINAL[1], history)
    report, _ = ask("Explain each step", history)
    assert "highest validation macro F1" in report and "Purpose" in report


def test_empty_report_retry(monkeypatch):
    from unittest.mock import Mock
    from app.api.routes import repomind_graph

    invoke = Mock(
        side_effect=[{"final_report": " "}, {"final_report": "Recovered"}, {}, {}]
    )
    monkeypatch.setattr(repomind_graph, "invoke", invoke)
    with request_budget_scope() as budget:
        snapshot = RepositorySnapshot("example/project", ROOT, SHA)
        assert _run_graph_sync({}, budget, snapshot)["final_report"] == "Recovered"
        with pytest.raises(RuntimeError, match="Empty response"):
            _run_graph_sync({}, budget, snapshot)
    assert invoke.call_count == 4
