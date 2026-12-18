"""Extract evidence for ML workflows from tracked Python and documentation."""

import ast
import re
from textwrap import dedent

from git import Repo, GitError

from app.config import get_repo_snapshot


def workflow_query(query, context=""):
    if not re.search(
        r"train|fine.tun|checkpoint|predict|evaluat", query, re.I
    ) and re.search(
        r"\b(?:each step|every step|step.by.step|walk me through (?:it|them)|break (?:it|that) down)\b",
        query,
        re.I,
    ):
        for turn in reversed(context.splitlines()):
            if turn.startswith("User: ") and not re.search(
                r"^User: (?:where is the explanation|walk me through (it|them)|break (it|that) down|explain each step)",
                turn,
                re.I,
            ):
                if re.search(r"train|fine.tun|checkpoint|predict|evaluat", turn, re.I):
                    return turn[6:] + "\n" + query
                break
    return query


def language_target(query):
    change = re.search(
        r"\b(?i:add|support|introduce|enable|extend|onboard|include|integrate|expand to)(?:ing|ed)?\s+(?:support for |to |a new language )?([A-Z][a-z]+)\b",
        query,
    )
    return (
        change[1]
        if change and re.search(r"language|locale|multilingual", query, re.I)
        else None
    )


def parts(query):
    q = query.lower()
    if language_target(query):
        return [
            "splits",
            "validation languages",
            "test languages",
            "language mapping",
            "detection",
            "encoding",
            "interface",
        ]
    goals = []
    if re.search(r"predict|inference|classif|sentiment|label mapping", q) and re.search(
        r"trace|flow|journey|handoff|tokeniz|mapping|pipeline", q
    ):
        goals.extend(
            [
                "binding",
                "handler",
                "loading",
                "weights",
                "detection",
                "encoding",
                "labels",
                "selection",
            ]
        )
    if re.search(r"train(?:ing)?|fine.tun", q) and re.search(
        r"steps?|explain|walk|checkpoint|workflow|break down|explanation", q
    ):
        goals.extend(
            ["base model", "data", "metrics", "initialization", "training", "export"]
        )
    if re.search(
        r"reported|scores?|results|audit|evidence|performance", q
    ) and re.search(r"metrics?|evaluat|splits?|accuracy|f1", q):
        goals.extend(["splits", "metrics", "test languages", "results"])
    return list(dict.fromkeys(goals))


def sources(snapshot):
    try:
        with Repo(snapshot.root) as repo:
            blobs = [entry for entry in repo.commit(snapshot.revision).tree.traverse()
                     if entry.type == "blob" and entry.mode in (0o100644, 0o100755)
                     and entry.path.endswith((".py", ".md"))]
            remaining = 2_000_000
            for blob in sorted(blobs, key=lambda item: (item.path.count("/"), item.path))[:250]:
                if blob.size > min(remaining, 250_000):
                    continue
                remaining -= blob.size
                yield blob.path, blob.data_stream.read().decode("utf-8", errors="replace").splitlines()
    except (GitError, OSError):
        return


def workflow_evidence(query):
    goals = parts(query)
    snapshot = get_repo_snapshot()
    if not goals or not snapshot or not snapshot.revision:
        return []
    docs = list(sources(snapshot))
    # Resolve training symbols against the module that constructs the trainer first.
    if "training" in goals:
        docs.sort(
            key=lambda doc: not any("TrainingArguments(" in line for line in doc[1])
        )
    found = {}

    def record(goal, name, lines, start, end, claim):
        if goal in goals and goal not in found and 0 <= start <= end < len(lines):
            found[goal] = dict(
                file_path=name,
                start_line=start + 1,
                end_line=end + 1,
                claim=claim,
                specialist="repository_intelligence",
                goal=goal,
                source_text="\n".join(lines[start : end + 1]),
            )

    for name, lines in docs:
        if len(found) == len(goals):
            break

        def locate(pattern, offset=0):
            return next(
                (i for i in range(offset, len(lines)) if re.search(pattern, lines[i])),
                None,
            )

        def span(goal, first, last, description, limit=60):
            if goal not in goals or goal in found:
                return
            start = locate(first)
            if start is None:
                return
            end = locate(last, start)
            if end is None or end - start > limit:
                return
            excerpt = "\n".join(lines[start : end + 1])
            claim = description(excerpt) if callable(description) else description
            if claim:
                record(goal, name, lines, start, end, claim)

        if name.lower().endswith(".md"):
            span(
                "weights",
                r"[\w/.-]+\.safetensors",
                r"\.safetensors",
                lambda s: (
                    "The checkpoint weights are stored in "
                    + re.search(r"[\w/.-]+\.safetensors", s)[0]
                    + "."
                ),
            )
            span(
                "results",
                r"^\|.*(?:Accuracy|F1)",
                r"^\s*$",
                lambda s: (
                    "**Reported scores**\n\n" + s.strip()
                    if re.search(r"\d+\.\d+", s)
                    else None
                ),
            )
            continue
        span(
            "binding",
            r"\.click\($",
            r"^\s*\)",
            lambda s: (
                "The UI click calls " + re.search(r"fn\s*=\s*(\w+)", s)[1] + "."
                if re.search(r"fn\s*=\s*(\w+)", s) and "predict" in s.lower()
                else None
            ),
        )
        span(
            "loading",
            r"if .*config\.json",
            r"self\.model = .*from_pretrained",
            lambda s: (
                "The local directory check uses config.json as configuration. AutoTokenizer and "
                + re.search(r"self.model = (\w+)\.", s)[1]
                + " load from the selected path."
                if "AutoTokenizer" in s and re.search(r"self.model = (\w+)\.", s)
                else None
            ),
        )
        span(
            "encoding",
            r"inputs = self\.tokenizer\(",
            r"softmax\(",
            lambda s: (
                "Tokenization produces model inputs. The model produces logits and softmax converts them into probabilities."
                if "logits" in s
                else None
            ),
        )
        span(
            "selection",
            r"= .*argmax\(",
            r"= \w*LABEL\w*\[\w+\]",
            lambda s: (
                "Argmax selects the class ID. The lookup converts it to a label using "
                + s.splitlines()[-1].strip()
                + "."
            ),
        )
        span(
            "data",
            r"tokenizer = .*from_pretrained",
            r"val_dataset = .*\.dataset",
            lambda s: (
                "Input — processed examples and tokenizer"
                + (" (via create_dataloaders)" if "create_dataloaders" in s else "")
                + ". Output — training and validation datasets. Purpose — prepare separate samples for learning and validation."
            ),
        )
        span(
            "metrics",
            r"def compute_metrics\(",
            r"return metrics",
            lambda s: (
                "Input — validation logits and labels. Output — "
                + ", ".join(dict.fromkeys(re.findall(r'"(\w+)"\s*:', s)))
                + ". Purpose — compare argmax predictions to labels using "
                + ", ".join(dict.fromkeys(re.findall(r"average=['\"](\w+)", s)))
                + " averaging."
                if "argmax" in s and "average=" in s
                else None
            ),
        )
        span(
            "initialization",
            r"model = \w+ForSequenceClassification\.from_pretrained\(\s*$",
            r"^\s*\)",
            lambda s: (
                "Input — pretrained model and label count. Output — classifier. Purpose — initialize the prediction head.\n\n"
                + f"~~~python\n{dedent(s)}\n~~~"
            ),
        )
        span(
            "export",
            r"trainer.save_model\(",
            r"tokenizer.save_pretrained\(",
            lambda s: (
                "Input — trained parameters and tokenizer. Output — saved artifacts (trainer.save_model / tokenizer.save_pretrained). Purpose — reuse them for prediction.\n\n~~~python\n"
                + dedent(s)
                + "\n~~~"
            ),
        )
        span(
            "splits",
            r"= .*split\(.*\.csv",
            r"concat\(.*test",
            lambda s: (
                "Split files grouped for training, validation and testing — "
                + ", ".join(re.findall(r"[\w.-]+\.csv", s))
                + "."
            ),
        )
        span(
            "validation languages",
            r"for lang in \[",
            r"mask = ",
            lambda s: (
                "Validation groups use "
                + s.splitlines()[0].split(" in ")[-1].rstrip(":")
            ),
        )
        span(
            "test languages",
            r"_mask = \(languages ==",
            r"^\s*#.*(?:Per-language|Combined)",
            lambda s: (
                "Evaluation masks — " + ", ".join(re.findall(r'languages == "\w+"', s))
            ),
        )
        span(
            "detection",
            r"= detect\(",
            r"return .*\.get\(",
            lambda s: "Detection falls back via " + s.splitlines()[-1].strip(),
        )
        span(
            "interface",
            r"(?i)officially evaluated on",
            r".",
            lambda s: "Displayed scope — " + s.strip().strip('",'),
        )
        if not any(
            re.search(
                r"TrainingArguments\(|LABEL|LANGUAGE|MODEL_NAME|\.(?:predict|classify)\(",
                line,
            )
            for line in lines
        ):
            continue
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                predict = next(
                    (
                        c
                        for c in ast.walk(node)
                        if isinstance(c, ast.Call)
                        and isinstance(c.func, ast.Attribute)
                        and c.func.attr in {"predict", "classify"}
                    ),
                    None,
                )
                if (
                    predict
                    and any(isinstance(n, ast.Return) for n in ast.walk(node))
                    and len(body) < 4500
                ):
                    outputs = list(dict.fromkeys(re.findall(r'\w+\["(\w+)"\]', body)))
                    if outputs:
                        record(
                            "handler",
                            name,
                            lines,
                            node.lineno - 1,
                            node.end_lineno - 1,
                            f"{node.name} calls {ast.unparse(predict)}. It reads the result fields "
                            + ", ".join(outputs)
                            + " to prepare the response.",
                        )
            if not isinstance(node, ast.Assign) or not isinstance(
                node.targets[0], ast.Name
            ):
                continue
            key = node.targets[0].id
            value = node.value
            if key == "MODEL_NAME" and isinstance(value, ast.Constant):
                record(
                    "base model",
                    name,
                    lines,
                    node.lineno - 1,
                    node.end_lineno - 1,
                    f"Input — model identifier. Output — {value.value}. Purpose — select pretrained parameters.",
                )
            if isinstance(value, ast.Dict) and ("LABEL" in key or "LANGUAGE" in key):
                try:
                    mapping = ast.literal_eval(value)
                except (ValueError, TypeError):
                    continue
                if mapping and all(
                    isinstance(k, int) and isinstance(v, str)
                    for k, v in mapping.items()
                ):
                    record(
                        "labels",
                        name,
                        lines,
                        node.lineno - 1,
                        node.end_lineno - 1,
                        key
                        + " — "
                        + ", ".join(f"{k} → {v}" for k, v in mapping.items()),
                    )
                if "LANGUAGE" in key:
                    record(
                        "language mapping",
                        name,
                        lines,
                        node.lineno - 1,
                        node.end_lineno - 1,
                        f"{key} = {mapping}",
                    )
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "TrainingArguments"
            ):
                options = {
                    kw.arg: kw.value.value
                    for kw in value.keywords
                    if isinstance(kw.value, ast.Constant)
                }
                metric = options.get("metric_for_best_model")
                end = locate(r"= \w+\.train\(", node.end_lineno)
                if (
                    metric
                    and end
                    and end - node.lineno < 80
                    and "greater_is_better" in options
                ):
                    direction = "highest" if options["greater_is_better"] else "lowest"
                    excerpt = dedent("\n".join(lines[node.lineno - 1 : end + 1]))
                    label = (
                        str(metric)
                        .removeprefix("eval_")
                        .replace("_", " ")
                        .replace("f1", "F1")
                    )
                    claim = f"Input — model, datasets and training arguments. Output — checkpoints. Purpose — select the {direction} validation {label} ({metric})."
                    if options.get("load_best_model_at_end"):
                        claim += " The trainer restores the best model at the end."
                    if "EarlyStoppingCallback(" in excerpt and "callbacks=" in excerpt:
                        patience = re.search(
                            r"early_stopping_patience\s*=\s*(\d+)", excerpt
                        )
                        if patience:
                            claim += f" Early stopping allows {patience[1]} evaluations without improvement."
                    if re.search(r"\bcode\b|snippet", query.splitlines()[-1], re.I):
                        claim += "\n\n~~~python\n" + excerpt + "\n~~~"
                    record("training", name, lines, node.lineno - 1, end, claim)
    if not found:
        return []
    if language_target(query):
        language = language_target(query)
        suggestions = {
            "splits": "Add labeled splits and normalize labels before merging.",
            "validation languages": "Extend validation groups.",
            "test languages": "Add a held-out evaluation group and report its metrics.",
            "language mapping": "Register the language code and display name.",
            "detection": "Test detection and the unknown-language fallback.",
            "encoding": "Reuse the text path, then measure accuracy before claiming support.",
            "interface": "Update the UI description after evaluation.",
        }
        for goal, item in found.items():
            item["claim"] += f"\n\nProposed change for {language} — {suggestions[goal]}"
        checks = {
            "splits": "Assert split isolation and label IDs.",
            "test languages": "Compare group metrics to a hand-calculated example.",
            "interface": "Submit native text and check language, label and probabilities.",
        }
        for goal, check in checks.items():
            if goal in found:
                found[goal]["claim"] += f"\n\nProposed tests for {language} - {check}"
    return list(found[g] for g in goals if g in found)
