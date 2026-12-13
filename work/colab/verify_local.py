"""Local syntax, notebook integrity, and stdlib text-logic verification."""
from __future__ import annotations

import ast
import csv
import gzip
import json
import py_compile
import re
from pathlib import Path

COLAB_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(r"DS Bootcamp Classic ML + LLM 27w1")


def check_syntax() -> None:
    for py_file in sorted(COLAB_DIR.glob("*.py")):
        py_compile.compile(str(py_file), doraise=True)
        print(f"[OK] py_compile: {py_file.name}")


def check_notebook() -> None:
    nb_path = COLAB_DIR / "avito_ranking_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if src.startswith("%%writefile "):
                body = src.split("\n", 1)[1]
                ast.parse(body)
    print(f"[OK] notebook valid JSON & embedded Python cells parse cleanly ({len(nb['cells'])} cells)")


def check_text_logic_on_real_rows() -> None:
    # Extract pure-Python normalization/tokenizers without importing numpy
    tf_src = (COLAB_DIR / "text_features.py").read_text(encoding="utf-8")
    tree = ast.parse(tf_src)
    ns: dict = {"re": re}
    keep_names = {"TOKEN_RE", "NUM_RE", "LATIN_RE", "HIDDEN_TOKEN", "normalize_text", "tokenize", "stem4_tokens"}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in keep_names for t in targets):
                exec(compile(ast.Module([node], type_ignores=[]), "<tf>", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_names:
            exec(compile(ast.Module([node], type_ignores=[]), "<tf>", "exec"), ns)

    normalize_text = ns["normalize_text"]
    tokenize = ns["tokenize"]
    stem4_tokens = ns["stem4_tokens"]
    NUM_RE = ns["NUM_RE"]
    LATIN_RE = ns["LATIN_RE"]

    with gzip.open(DATA_DIR / "train.csv.gz", "rt", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for i in range(5):
            row = next(r)
            qn = normalize_text(row["query"])
            tn = normalize_text(row["title"])
            qt = tokenize(qn)
            tt = tokenize(tn)
            qst = set(stem4_tokens(qt))
            tst = set(stem4_tokens(tt))
            print(
                f"Sample {i}: q={qn!r} | t={tn!r} | "
                f"stem4_inter={qst & tst} | nums=({NUM_RE.findall(qn)}, {NUM_RE.findall(tn)}) | "
                f"latins=({LATIN_RE.findall(qn)}, {LATIN_RE.findall(tn)})"
            )

    # Check [скрыто] and ё->е edge cases
    assert normalize_text("Котёл [скрыто] 215/60") == "котел   215/60"
    assert tokenize(normalize_text("EP-133 215/60 R16")) == ["ep", "133", "215", "60", "r16"]
    print("[OK] text normalization & edge cases passed")


if __name__ == "__main__":
    check_syntax()
    check_notebook()
    check_text_logic_on_real_rows()
