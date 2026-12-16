"""Shared symbol/import index for repository retrieval and code tools.

Pure functions over an in-memory ``{path: lines}`` checkout. No disk access, no
LLM. Python is parsed with ``ast``; JavaScript/TypeScript uses a small brace
matcher so exported functions, prototype methods and ``app[method]`` route
definitions all yield exact definition spans.
"""
from __future__ import annotations

import ast
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

_SKIP_DIRS = {
    "node_modules", ".git", "dist", "build", "vendor", "coverage",
    ".venv", "venv", "__pycache__", ".next", "out",
}
_PY_SUFFIXES = {".py"}
_JS_SUFFIXES = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
CONFIG_BASENAMES = {
    "package.json", "firebase.json", "firestore.indexes.json", ".firebaserc",
    "pyproject.toml", "requirements.txt", "setup.py", "setup.cfg", "tsconfig.json",
    "vite.config.js", "vite.config.ts", "webpack.config.js", "dockerfile",
    "makefile", "procfile", ".env.example",
}
_ROUTE_VERBS = ("get", "post", "put", "patch", "delete", "head", "options", "all")

_PY_DEF_RE = re.compile(r"^[ \t]*(?:async\s+)?(?:def|class)\s+[A-Za-z_]\w*", re.M)
_JS_FUNC_RE = re.compile(
    r"^[ \t]*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)",
    re.M,
)
_JS_CONST_RE = re.compile(
    r"^[ \t]*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\b|\()",
    re.M,
)
_JS_PROTO_RE = re.compile(
    r"^[ \t]*([A-Za-z_$][\w$]*)\.prototype\.([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?function\b",
    re.M,
)
_JS_EXPORT_RE = re.compile(
    r"^[ \t]*(?:module\.)?exports\.([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\b|\()",
    re.M,
)
_JS_ASSIGN_RE = re.compile(
    r"^[ \t]*([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)?)\s*=\s*(?:async\s*)?function(?:\s+([A-Za-z_$][\w$]*))?\s*\(",
    re.M,
)
_JS_ROUTE_RE = re.compile(
    r"^[ \t]*(app|router)\[([A-Za-z_$][\w$]*)\]\s*=\s*function\b",
    re.M,
)
_JS_CLASS_RE = re.compile(r"^[ \t]*(?:export\s+)?(?:default\s+)?class\s+([A-Za-z_$][\w$]*)", re.M)
_JS_CONST_CAPS_RE = re.compile(r"^[ \t]*(?:export\s+)?const\s+([A-Z][A-Z0-9_]{2,})\s*=", re.M)
_JS_REQUIRE_RE = re.compile(r"""require\s*\(\s*(['"])(.+?)\1\s*\)""")
_JS_IMPORT_RE = re.compile(r"""\bfrom\s+(['"])(.+?)\1""")
_JS_BARE_IMPORT_RE = re.compile(r"""^[ \t]*import\s+(['"])(.+?)\1""", re.M)


@dataclass(frozen=True)
class Symbol:
    file: str
    name: str
    start: int
    end: int
    kind: str = "function"
    signature: str = ""


@dataclass
class CodeIndex:
    files: dict[str, list[str]]
    symbols: dict[str, list[Symbol]] = field(default_factory=dict)
    by_name: dict[str, list[Symbol]] = field(default_factory=dict)
    imports: dict[str, set[str]] = field(default_factory=dict)
    importers: dict[str, set[str]] = field(default_factory=dict)
    config_files: dict[str, str] = field(default_factory=dict)

    def definitions(self, names: set[str]) -> list[Symbol]:
        lowered = {n.lower() for n in names if n}
        out: list[Symbol] = []
        for name in lowered:
            out.extend(self.by_name.get(name, []))
        return out

    def names_defined_at(self, path: str) -> set[str]:
        return {s.name.lower() for s in self.symbols.get(path, [])}


def is_config_path(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    if name in CONFIG_BASENAMES:
        return True
    return name.endswith((".rules", ".firebaserc", ".env.example"))


def is_test_path(path: str) -> bool:
    parts = [p.lower() for p in PurePosixPath(path).parts]
    if any(p in {"test", "tests", "spec", "specs", "__tests__", "testing"} for p in parts):
        return True
    name = parts[-1]
    return (
        name.startswith("test_")
        or name.endswith(("_test.py", "_spec.py", ".test.js", ".test.ts", ".test.jsx", ".test.tsx",
                          ".spec.js", ".spec.ts", ".spec.jsx", ".spec.tsx"))
    )


def is_example_path(path: str) -> bool:
    parts = [p.lower() for p in PurePosixPath(path).parts]
    return any(p in {"examples", "example", "samples", "sample", "demo", "demos",
                     "tutorials", "tutorial"} for p in parts)


def is_doc_path(path: str) -> bool:
    parts = [p.lower() for p in PurePosixPath(path).parts]
    if any(p in {"docs", "doc", "documentation", "benchmarks", "benchmark",
                 "guides", "guide"} for p in parts):
        return True
    if is_example_path(path):
        return False
    return PurePosixPath(path).suffix.lower() in {".md", ".rst", ".txt"}


def is_changelog_path(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return name.startswith(("changelog", "changes", "history", "news"))


def path_class(path: str) -> str:
    if is_test_path(path):
        return "test"
    if is_changelog_path(path):
        return "changelog"
    if is_config_path(path):
        return "config"
    if is_example_path(path):
        return "example"
    if is_doc_path(path):
        return "doc"
    parts = [p.lower() for p in PurePosixPath(path).parts]
    if parts and parts[0] in {"lib", "src", "app", "pkg", "packages", "internal", "core"}:
        return "prod"
    if any(p in {"lib", "src", "app", "internal"} for p in parts[:-1]):
        return "prod"
    return "other"


def detect_intent(query: str) -> str:
    lowered = query.lower()
    if re.search(r"\b(?:tests?|specs?|unit\s+tests?|test\s+coverage|which\s+tests?)\b", lowered):
        return "test"
    if re.search(r"\b(?:examples?|samples?|demos?|tutorials?)\b", lowered):
        return "example"
    if (
        re.search(r"\b(?:reported|documented|documentation|readme|docs?|paper|benchmarks?|scores?|results?)\b", lowered)
        and not re.search(r"\b(?:code|implementation|implemented|function|method|class|module)\b", lowered)
    ):
        return "doc"
    return "impl"


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _js_match_brace(text: str, open_index: int) -> int:
    depth = 0
    quote: str | None = None
    escape = False
    i = open_index
    while i < len(text):
        ch = text[i]
        if quote:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
        elif ch in "\"'`":
            quote = ch
        elif ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
            newline = text.find("\n", i)
            i = len(text) if newline < 0 else newline
            continue
        elif ch == "/" and i + 1 < len(text) and text[i + 1] == "*":
            close = text.find("*/", i + 2)
            i = len(text) if close < 0 else close + 1
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return len(text) - 1


def _py_args(node: ast.AST) -> str:
    args = getattr(node, "args", None)
    if args is None:
        return ""
    try:
        return ast.unparse(args)
    except Exception:
        return ""


def _python_symbols(path: str, text: str) -> list[Symbol]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out: list[Symbol] = []

    def visit(node: ast.AST, prefix: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                end = getattr(child, "end_lineno", child.lineno)
                out.append(Symbol(path, child.name, child.lineno, end, "class", ""))
                visit(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end = getattr(child, "end_lineno", child.lineno)
                signature = _py_args(child)
                kind = "method" if prefix or isinstance(node, ast.ClassDef) else "function"
                out.append(Symbol(path, child.name, child.lineno, end, kind, signature))
                if prefix:
                    out.append(Symbol(path, f"{prefix}{child.name}", child.lineno, end, kind, signature))
                visit(child, "")
            else:
                visit(child, prefix)

    visit(tree)
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id.isupper() and len(target.id) >= 3:
                out.append(Symbol(path, target.id, node.lineno,
                                  getattr(node, "end_lineno", node.lineno), "constant", ""))
    return out


def _javascript_symbols(path: str, text: str) -> list[Symbol]:
    out: list[Symbol] = []

    def add(name: str, start: int, kind: str, signature: str = "") -> None:
        brace = text.find("{", start)
        if brace < 0:
            return
        close = _js_match_brace(text, brace)
        out.append(Symbol(path, name, _line_of(text, start), _line_of(text, close), kind, signature))

    for match in _JS_FUNC_RE.finditer(text):
        add(match.group(1), match.start(), "function", match.group(2).strip())
    for match in _JS_CONST_RE.finditer(text):
        add(match.group(1), match.start(), "function")
    for match in _JS_PROTO_RE.finditer(text):
        add(f"{match.group(1)}.{match.group(2)}", match.start(), "method")
    for match in _JS_EXPORT_RE.finditer(text):
        add(match.group(1), match.start(), "function")
    for match in _JS_ASSIGN_RE.finditer(text):
        add(match.group(1), match.start(), "method")
    for match in _JS_ROUTE_RE.finditer(text):
        start = match.start()
        add(f"{match.group(1)}[method]", start, "route")
        target = f"{match.group(1)}"
        brace = text.find("{", start)
        if brace >= 0:
            close = _js_match_brace(text, brace)
            start_line = _line_of(text, start)
            end_line = _line_of(text, close)
            for verb in _ROUTE_VERBS:
                out.append(Symbol(path, f"{target}.{verb}", start_line, end_line, "route-alias"))
    for match in _JS_CLASS_RE.finditer(text):
        start = match.start()
        brace = text.find("{", start)
        if brace >= 0:
            close = _js_match_brace(text, brace)
            out.append(Symbol(path, match.group(1), _line_of(text, start),
                              _line_of(text, close), "class"))
            methods = re.compile(r"^[ \t]*(?:static\s+)?(?:async\s+)?([#$\w]+)\s*\([^()]*\)\s*\{", re.M)
            for method in methods.finditer(text, brace + 1, close):
                if method[1] not in {"if", "for", "switch", "while", "catch", "with"}:
                    add(f"{match[1]}.{method[1]}", method.start(), "method")
                    add(method[1], method.start(), "method")
    for match in _JS_CONST_CAPS_RE.finditer(text):
        start = match.start()
        end = match.end()
        semi = text.find(";", end)
        newline = text.find("\n", end)
        if semi != -1 and (newline == -1 or semi < newline):
            end = semi
        elif newline != -1:
            end = newline
        out.append(Symbol(path, match.group(1), _line_of(text, start),
                          _line_of(text, end), "constant"))
    deduped: dict[tuple[str, int], Symbol] = {}
    for symbol in out:
        deduped.setdefault((symbol.name, symbol.start), symbol)
    return list(deduped.values())


def extract_symbols(path: str, lines: list[str]) -> list[Symbol]:
    suffix = PurePosixPath(path).suffix.lower()
    text = "\n".join(lines)
    if suffix in _PY_SUFFIXES:
        return _python_symbols(path, text)
    if suffix in _JS_SUFFIXES:
        return _javascript_symbols(path, text)
    return []


def extract_imports(path: str, lines: list[str]) -> list[str]:
    suffix = PurePosixPath(path).suffix.lower()
    text = "\n".join(lines)
    if suffix in _PY_SUFFIXES:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return []
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                prefix = "." * (node.level or 0)
                modules.append(f"{prefix}{node.module}")
        return modules
    if suffix in _JS_SUFFIXES:
        modules = [m.group(2) for m in _JS_REQUIRE_RE.finditer(text)]
        modules.extend(m.group(2) for m in _JS_IMPORT_RE.finditer(text))
        modules.extend(m.group(2) for m in _JS_BARE_IMPORT_RE.finditer(text))
        return modules
    return []


def _resolve_import(spec: str, importer: str, files: dict[str, list[str]]) -> str | None:
    if spec.startswith("."):
        base = posixpath.normpath(posixpath.join(posixpath.dirname(importer), spec))
        for suffix in ("", ".py", ".js", ".jsx", ".ts", ".tsx", "/index.js", "/index.ts"):
            if base + suffix in files:
                return base + suffix
        return None
    stem = spec.split("/")[-1].split(".")[-1]
    if not stem:
        return None
    for candidate in files:
        if PurePosixPath(candidate).stem == stem:
            return candidate
    return None


def build_index(files: dict[str, list[str]]) -> CodeIndex:
    index = CodeIndex(files=files)
    for path, lines in files.items():
        if not lines or any(part in _SKIP_DIRS for part in PurePosixPath(path).parts):
            continue
        symbols = extract_symbols(path, lines)
        if symbols:
            index.symbols[path] = symbols
            for symbol in symbols:
                index.by_name.setdefault(symbol.name.lower(), []).append(symbol)
        if is_config_path(path):
            index.config_files[PurePosixPath(path).name.lower()] = path
    for path, lines in files.items():
        modules = extract_imports(path, lines)
        if not modules:
            continue
        index.imports[path] = set(modules)
        for spec in modules:
            target = _resolve_import(spec, path, files)
            if target and target != path:
                index.importers.setdefault(target, set()).add(path)
    return index
