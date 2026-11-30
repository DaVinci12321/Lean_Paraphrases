"""Loading the formalizations produced by the two studies.

Everything is normalised into plain dicts ("items") with the same keys, so the
compilation check and the structure analysis can treat the manual study and the
automated extension uniformly.

Item keys
---------
study      "automated" | "manual"
model      "gpt" | "claude"
ptype      "rigorous" | "nonrigorous"
index      problem index (1-based; rigorous and non-rigorous share it)
paraphrase the natural-language paraphrase that was formalized (may be "")
preamble   list[str]  import/open/... lines the model emitted (no `import`)
statement  str        the Lean declaration (single line for the automated study)

`preamble` + `statement` is exactly what the paper's judges saw: the automated
pipeline stores the model's header lines separately from the flattened
declaration (Extension/lp_common.py: `lean_preamble`, `flatten_lean`,
`rebuild_lean`).  We rebuild the file the same way so that "compiles" refers to
the very text that was judged.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent          # lib/ -> Validation/ -> repo root
EXT_DIR = REPO / "Extension"
MANUAL_DIR = REPO / "Manual"

MODELS = {"gpt": "GPT 5.6 Sol", "claude": "Claude Opus 5"}
PTYPES = ("rigorous", "nonrigorous")


# --------------------------------------------------------------------------
# Small text helpers (mirrors of the ones in Extension/lp_common.py, kept here
# so this folder has no dependency on the API clients that module pulls in)
# --------------------------------------------------------------------------

FENCE_RE = re.compile(r"```(?:lean4?|Lean4?)?\s*\n?(.*?)```", re.S)
PREAMBLE_RE = re.compile(r"^\s*(import|open|set_option|variable|universe)\b")
DECL_RE = re.compile(r"(?m)^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*"
                     r"(theorem|lemma|example)\b")


def strip_code_fence(text: str) -> str:
    if not text:
        return ""
    m = FENCE_RE.search(text)
    return (m.group(1) if m else text).strip()


def split_lean(block: str) -> tuple[list[str], str]:
    """Split a Lean block into (header lines, declaration text)."""
    block = strip_code_fence(block)
    m = DECL_RE.search(block)
    if not m:
        return [], ""
    header = [ln.strip() for ln in block[:m.start()].splitlines()
              if ln.strip() and PREAMBLE_RE.match(ln)]
    return header, block[m.start():].strip()


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _header_lines(preamble: str) -> list[str]:
    """'import Mathlib | open Real' -> ['open Real'] (imports are handled by
    the compile step, which always emits a single `import Mathlib`)."""
    lines = [p.strip() for p in (preamble or "").split("|") if p.strip()]
    return [ln for ln in lines if not ln.startswith("import")]


# --------------------------------------------------------------------------
# Automated extension
# --------------------------------------------------------------------------

def load_extension(ext_dir: Path = EXT_DIR, models=None, limit: int | None = None
                   ) -> list[dict]:
    """The 4 x 890 formalizations of the automated study."""
    items: list[dict] = []
    for model in (models or MODELS):
        for ptype in PTYPES:
            path = ext_dir / "formalized" / model / f"formalized_{ptype}.jsonl"
            if not path.exists():
                print(f"[warn] missing {path}; skipping")
                continue
            for rec in read_jsonl(path):
                statement = (rec.get("statement") or "").strip()
                header = _header_lines(rec.get("preamble", ""))
                if not statement and rec.get("raw"):
                    # fall back to the model's raw output
                    hdr, body = split_lean(rec["raw"])
                    header = [h for h in hdr if not h.startswith("import")]
                    statement = body
                items.append({
                    "study": "automated", "model": model, "ptype": ptype,
                    "index": rec["index"], "paraphrase": rec.get("paraphrase", ""),
                    "preamble": header, "statement": statement,
                })
    if limit is not None:
        items = [it for it in items if it["index"] <= limit]
    return items


def load_references(ext_dir: Path = EXT_DIR) -> dict[int, dict]:
    """index -> {'reference': flattened reference Lean statement, ...}."""
    path = ext_dir / "dataset" / "dataset.jsonl"
    if not path.exists():
        print(f"[warn] missing {path}; reference comparisons disabled")
        return {}
    refs = {}
    for rec in read_jsonl(path):
        refs[rec["index"]] = {
            "reference": rec.get("formal_flat") or "",
            "source_problem": rec.get("source_problem", ""),
            "theorem_name": rec.get("theorem_name", ""),
        }
    return refs


def load_evaluation(ext_dir: Path = EXT_DIR) -> dict[tuple, str]:
    """(model, ptype, index) -> 'EQUIVALENT' | 'NOT_EQUIVALENT' | ... (judges)."""
    out: dict[tuple, str] = {}
    for model in MODELS:
        for ptype in PTYPES:
            path = ext_dir / "evaluation" / f"{model}_{ptype}.jsonl"
            if not path.exists():
                continue
            for rec in read_jsonl(path):
                out[(model, ptype, rec["index"])] = rec.get("status", "")
    return out


# --------------------------------------------------------------------------
# Manual study
# --------------------------------------------------------------------------
# Manual/leanparaphrasescode_{gpt,anthropic}.py print, for each of the 100
# problems:   <prompt line>\n<problem>\n \n \n <model answer> \n --------------------
# The repository does not ship those printed outputs (they were checked by
# hand), so the user supplies them as text files; see README.

DASHES = "--------------------"


def parse_manual_output(path: Path, model: str) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    chunks = [c for c in text.split(DASHES) if c.strip()]
    items = []
    for i, chunk in enumerate(chunks[:100], start=1):
        parts = chunk.lstrip("\n").split("\n", 2)
        if len(parts) < 3:
            print(f"[warn] {path.name}: could not parse entry {i}")
            continue
        _prompt, problem, rest = parts
        answer = rest.strip("\n")
        header, body = split_lean(answer)
        if not body:           # no theorem found: keep the raw answer so that the
            body = strip_code_fence(answer)  # compile check can report it as failed
        ptype = "rigorous" if i <= 50 else "nonrigorous"
        index = i if i <= 50 else i - 50
        items.append({
            "study": "manual", "model": model, "ptype": ptype, "index": index,
            "paraphrase": problem.strip(),
            "preamble": [h for h in header if not h.startswith("import")],
            "statement": body,
        })
    return items


def load_manual(gpt_path: Path | None, claude_path: Path | None,
                limit: int | None = None) -> list[dict]:
    items: list[dict] = []
    for model, path, default in (("gpt", gpt_path, MANUAL_DIR / "gpt_output.txt"),
                                 ("claude", claude_path, MANUAL_DIR / "claude_output.txt")):
        path = Path(path) if path else default
        if not path.exists():
            print(f"[info] manual-study output for {MODELS[model]} not found at {path}; "
                  f"skipping it (see README, 'Manual study').")
            continue
        items.extend(parse_manual_output(path, model))
    if limit is not None:
        items = [it for it in items if it["index"] <= limit]
    return items


# --------------------------------------------------------------------------
# Helpers shared by the analyses
# --------------------------------------------------------------------------

def item_key(it: dict) -> str:
    return f"{it['study']}/{it['model']}/{it['ptype']}/{it['index']}"


def group_pairs(items: list[dict]) -> dict[tuple, dict]:
    """(study, model, index) -> {'rigorous': item, 'nonrigorous': item}
    (only entries that have both members)."""
    pairs: dict[tuple, dict] = {}
    for it in items:
        pairs.setdefault((it["study"], it["model"], it["index"]), {})[it["ptype"]] = it
    return {k: v for k, v in pairs.items() if len(v) == 2}


def load_human_labels(path: Path | None = None) -> dict[tuple[str, str, int], str]:
    """The author's manual-study judgements: {(model, ptype, problem): 'correct' | 'incorrect'}."""
    import csv
    path = path or (MANUAL_DIR / "human_labels.csv")
    out: dict[tuple[str, str, int], str] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(l for l in fh if not l.lstrip().startswith("#")):
            if r.get("label") in ("correct", "incorrect"):
                out[(r["model"], r["ptype"], int(r["problem"]))] = r["label"]
    return out
