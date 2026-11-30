"""Quantifying the "impact of wording on the structure of the output".

The paper claims that rewording a problem changes the *structure* of the Lean
statement a model produces, even when both statements are correct.  This module
turns that claim into numbers, using only the text of the statements (no Lean
and no API calls needed).

Pipeline
--------
1. NORMALISE a statement so that differences that do not matter disappear:
     * the theorem name, comments, the `:= by sorry` proof, `import`/`open` lines;
     * namespace prefixes (`Real.sqrt` -> `sqrt`, `Nat.divisors` -> `divisors`);
     * ASCII/Unicode spellings (`<=` = `≤`, `->` = `→`, `Real` = `ℝ`, `λ` = `fun`);
     * the names of bound variables and hypotheses (alpha-renaming).
   Two renamings are used:  `anon`  maps every bound name to the single token
   VAR (robust: adding one hypothesis does not shift every later name) and is
   the primary one;  `indexed`  maps names to v1, v2, ... in order of first use.

2. COMPARE two normalised statements with several complementary measures:
     ned          normalised token edit distance  =  Levenshtein(a, b) / max(|a|, |b|)
                  in [0, 1];  0 means identical after normalisation.
     jaccard      1 - multiset-Jaccard similarity of the token bags (order-free).
     tree_ned     (optional, --tree-edit) normalised tree edit distance between
                  the bracket-structure trees of the two statements (needs `zss`).
     shape flags  eight yes/no checks of the statement's logical *shape*:
                    n_hyp_changed          number of hypotheses differs
                    hyp_profile_changed    kinds of hypotheses differ (>, ≠, ∈, ...)
                    n_vars_changed         number of declared variables differs
                    domain_set_changed     set of number systems used {ℝ,ℕ,ℤ,ℚ,ℂ} differs
                                           (catches "assumed the numbers were naturals")
                    quantifier_seq_changed order/kind of ∀ ∃ ∑ ∏ ... differs
                    logic_profile_changed  ∧ ∨ ↔ → ¬ counts differ
                    conclusion_head_changed top-level form (=, order, ↔, →, ∃, IsLeast, ...) differs
                    literals_changed       multiset of numeric literals differs (25/100 vs 1/4)
                  `shape_changed` = any flag; `shape_score` = fraction of flags raised.

3. ANALYSE (see `run_structure`):
     A  paraphrase effect   rigorous vs non-rigorous formalization, same model
     B  reference drift     does the non-rigorous output sit farther from the
                            original formal statement than the rigorous one?
     C  model-choice control  GPT vs Claude on the *same* paraphrase, to put the
                            size of the paraphrase effect in context
     D  by correctness      A split by the judges' verdicts, to test the paper's
                            claim that structure changes even when both outputs
                            are correct.

The alpha-renaming and the binder detection are heuristics (a full Lean parser
is out of scope); see the "Caveats" section of the report.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from lp_data import (MODELS, group_pairs, load_evaluation, load_references, split_lean,
                     strip_code_fence)
from stats_utils import (bootstrap_ci, describe, fmt_p, fmt_pct, mean, signflip_p, wilson_ci)

# --------------------------------------------------------------------------
# Tokenising
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"""
    (?P<num>\d+(?:\.\d+)?)
  | (?P<ident>[^\W\d][\w'!?]*(?:\.[^\W\d][\w'!?]*)*)
  | (?P<sym>:=|=>|<->|->|<=|>=|!=|∃!|\.\.|\S)
""", re.X)

KEYWORDS = {"theorem", "lemma", "example", "by", "sorry", "fun", "λ", "in", "at", "with", "if",
            "then", "else", "let", "have", "show", "from", "do", "match", "where", "open",
            "namespace", "section", "end", "def", "abbrev", "instance", "variable", "universe",
            "noncomputable", "private", "protected", "set_option", "Type", "Prop", "Sort"}

OPEN = {"(": ")", "[": "]", "{": "}", "⟨": "⟩", "⦃": "⦄"}
CLOSE = set(OPEN.values())
QUANTIFIERS = {"∀", "∃", "∃!", "∑", "∏", "⨆", "⨅", "⋃", "⋂", "∫", "fun", "λ"}
REL = {"=", "≠", "<", ">", "≤", "≥", "∣", "∈", "∉", "⊆", "⊂", "≡", "≈"}
LOGIC = {"∧", "∨", "↔", "→", "¬"}
ORDER = {"<", ">", "≤", "≥"}
NUMDOM = {"ℝ", "ℕ", "ℤ", "ℚ", "ℂ"}
SYMBOL_ALIASES = {"<->": "↔", "->": "→", "<=": "≤", ">=": "≥", "!=": "≠", "λ": "fun",
                  "↦": "=>", "Real": "ℝ", "Nat": "ℕ", "Int": "ℤ", "Rat": "ℚ", "Complex": "ℂ"}
PREDICATE_HEADS = {"IsLeast", "IsGreatest", "IsLUB", "IsGLB", "Tendsto", "HasDerivAt",
                   "Continuous", "Function.Injective", "Injective", "Surjective", "Bijective",
                   "StrictMono", "Monotone", "Prime", "Nat.Prime"}


def strip_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", " ", text, flags=re.S)
    return re.sub(r"--[^\n]*", "", text)


def tokenize(text: str) -> list[str]:
    return [m.group(0) for m in _TOKEN.finditer(text)]


def _drop_header_and_proof(text: str) -> str:
    """Remove fences, header lines, comments, `open .. in`, and the proof."""
    text = strip_code_fence(text)
    text = strip_comments(text)
    kept = []
    for line in text.splitlines():
        s = line.strip()
        if re.match(r"^(import|namespace|section|end|universe|variable|set_option|noncomputable\s+section)\b", s):
            continue
        m = re.match(r"^open\s+.*?\s+in\s+(.*)$", s)
        if m:
            s = m.group(1)
        elif re.match(r"^open\b", s):
            continue
        kept.append(s)
    text = "\n".join(kept)
    idx = text.rfind(":=")
    if idx >= 0 and (re.match(r"\s*:=\s*by\b", text[idx:]) or "sorry" in text[idx:]):
        text = text[:idx]
    return text


def _strip_decl_header(tokens: list[str]) -> list[str]:
    """Drop `theorem NAME` (the name is arbitrary and never part of the structure)."""
    i = 0
    while i < len(tokens) and tokens[i] in {"private", "protected", "noncomputable", "@"}:
        i += 1
        if tokens[i - 1] == "@" and i < len(tokens) and tokens[i] == "[":
            while i < len(tokens) and tokens[i] != "]":
                i += 1
            i += 1
    if i < len(tokens) and tokens[i] in {"theorem", "lemma", "example"}:
        i += 1
        if i < len(tokens) and tokens[i] not in {":", "(", "{", "[", "⦃"} and tokens[i - 1] != "example":
            i += 1                         # the theorem name
    return tokens[i:]


# --------------------------------------------------------------------------
# Binder detection and alpha-renaming
# --------------------------------------------------------------------------

def _is_name(tok: str) -> bool:
    return (tok not in KEYWORDS and "." not in tok and bool(re.match(r"^[^\W\d][\w'!?]*$", tok))
            and tok not in NUMDOM and tok not in SYMBOL_ALIASES)


def _match_close(tokens: list[str], i: int) -> int:
    """Index of the bracket closing tokens[i] (or len(tokens)-1 if unbalanced)."""
    depth = 0
    for j in range(i, len(tokens)):
        if tokens[j] in OPEN:
            depth += 1
        elif tokens[j] in CLOSE:
            depth -= 1
            if depth == 0:
                return j
    return len(tokens) - 1


def _main_colon(tokens: list[str]) -> int:
    """Index of the colon that separates the binders from the conclusion
    (first ':' at bracket depth 0), or -1."""
    depth = 0
    for i, t in enumerate(tokens):
        if t in OPEN:
            depth += 1
        elif t in CLOSE:
            depth -= 1
        elif t == ":" and depth == 0:
            return i
    return -1


def find_bound(tokens: list[str]) -> set[str]:
    """Names introduced by binders: signature binders, quantifier/lambda/sum
    binders and set-builder variables."""
    bound: set[str] = set()
    n = len(tokens)

    def names_in_group(i: int) -> tuple[list[str], int]:
        """tokens[i] is an opening bracket; returns (binder names, closing index)."""
        close = _match_close(tokens, i)
        j, names = i + 1, []
        while j < close and _is_name(tokens[j]):
            names.append(tokens[j])
            j += 1
        if names and j < n and tokens[j] == ":":
            return names, close
        return [], close

    # signature binders: bracket groups at depth 0 before the main colon
    mc = _main_colon(tokens)
    end_sig = mc if mc >= 0 else 0
    i = 0
    while i < end_sig:
        if tokens[i] in OPEN:
            names, close = names_in_group(i)
            bound.update(names)
            i = close + 1
        else:
            i += 1

    # quantifier-like binders and set-builder binders, anywhere
    for i, t in enumerate(tokens):
        if t in QUANTIFIERS:
            j = i + 1
            if j < n and tokens[j] in {"ᶠ", "'"}:      # ∀ᶠ, ∑'
                j += 1
            while j < n:
                if _is_name(tokens[j]):
                    bound.add(tokens[j])
                    j += 1
                elif tokens[j] == "⟨":
                    close = _match_close(tokens, j)
                    bound.update(x for x in tokens[j + 1:close] if _is_name(x))
                    j = close + 1
                elif tokens[j] in OPEN and tokens[j] != "{":
                    names, close = names_in_group(j)
                    bound.update(names)
                    j = close + 1
                else:
                    break
        elif t == "{" and i + 2 < n and _is_name(tokens[i + 1]) and tokens[i + 2] in {"|", ":", "∈", "∉"}:
            bound.add(tokens[i + 1])
    return bound


def normalise(text: str, mode: str = "anon") -> list[str]:
    """Normalised token list of a statement.  mode: 'anon' | 'indexed'."""
    tokens = _strip_decl_header(tokenize(_drop_header_and_proof(text)))
    bound = find_bound(tokens)
    names: dict[str, str] = {}

    def rename(name: str) -> str:
        if mode == "anon":
            return "VAR"
        if name not in names:
            names[name] = f"v{len(names) + 1}"
        return names[name]

    out: list[str] = []
    for t in tokens:
        if t in SYMBOL_ALIASES:
            out.append(SYMBOL_ALIASES[t])
        elif re.match(r"^[^\W\d]", t):                      # identifier (possibly dotted)
            head, _, rest = t.partition(".")
            if head in bound:
                out.append(rename(head) + (("." + rest) if rest else ""))   # h.le -> VAR.le
            elif rest:
                last = t.split(".")[-1]                         # Real.sqrt -> sqrt
                out.append(SYMBOL_ALIASES.get(last, last))
            else:
                out.append(t)
        else:
            out.append(t)
    return out


# --------------------------------------------------------------------------
# Distances
# --------------------------------------------------------------------------

def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two sequences."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def ned(a: list, b: list) -> float:
    m = max(len(a), len(b))
    return 0.0 if m == 0 else edit_distance(a, b) / m


def jaccard_distance(a: list, b: list) -> float:
    ca, cb = Counter(a), Counter(b)
    union = sum((ca | cb).values())
    return 0.0 if union == 0 else 1 - sum((ca & cb).values()) / union


try:                                   # optional dependency
    import zss                         # type: ignore
except ImportError:                    # pragma: no cover
    zss = None


def _build_tree(tokens: list[str]):
    """Bracket-structure tree: each bracket group is an internal node."""
    root = zss.Node("ROOT")
    stack = [root]
    size = 1
    for t in tokens:
        if t in OPEN:
            node = zss.Node("GROUP" + t)
            stack[-1].addkid(node)
            stack.append(node)
            size += 1
        elif t in CLOSE:
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].addkid(zss.Node(t))
            size += 1
    return root, size


def tree_ned(a: list[str], b: list[str], cap: int = 250) -> float | None:
    """Normalised Zhang-Shasha tree edit distance, or None if unavailable/too big."""
    if zss is None:
        return None
    ta, sa = _build_tree(a)
    tb, sb = _build_tree(b)
    if max(sa, sb) > cap:
        return None
    d = zss.simple_distance(ta, tb, get_children=zss.Node.get_children,
                            get_label=zss.Node.get_label,
                            label_dist=lambda x, y: 0 if x == y else 1)
    return d / max(sa, sb)


# --------------------------------------------------------------------------
# Shape features
# --------------------------------------------------------------------------

def _top_level(tokens: list[str]) -> list[str]:
    """Tokens that sit at bracket depth 0."""
    depth, out = 0, []
    for t in tokens:
        if t in OPEN:
            depth += 1
        elif t in CLOSE:
            depth -= 1
        elif depth == 0:
            out.append(t)
    return out


def conclusion_head(concl: list[str]) -> str:
    if not concl:
        return "none"
    if concl[0] in QUANTIFIERS and concl[0] not in {"fun"}:
        return "q:" + concl[0]
    top = _top_level(concl)
    for conn, name in (("↔", "iff"), ("→", "implies"), ("∨", "or"), ("∧", "and")):
        if conn in top:
            return name
    if concl[0] in PREDICATE_HEADS:
        return "pred:" + concl[0]
    for t in top:
        if t in REL:
            return "order" if t in ORDER else "rel:" + t
    return "other"


def shape_features(tokens: list[str]) -> dict:
    mc = _main_colon(tokens)
    sig, concl = (tokens[:mc], tokens[mc + 1:]) if mc >= 0 else ([], tokens)
    n_hyp = n_var = 0
    hyp_profile: Counter = Counter()
    i = 0
    while i < len(sig):
        if sig[i] in OPEN:
            close = _match_close(sig, i)
            group = sig[i + 1:close]
            if ":" in group:
                k = group.index(":")
                names, typ = group[:k], group[k + 1:]
                if any(t in REL or t in LOGIC or t in {"∀", "∃", "∃!"} for t in typ):
                    n_hyp += 1
                    first = next((t for t in typ if t in REL), None) or \
                        next((t for t in typ if t in LOGIC or t in {"∀", "∃", "∃!"}), "other")
                    hyp_profile["order" if first in ORDER else first] += 1
                else:
                    n_var += len(names)
            i = close + 1
        else:
            i += 1
    return {
        "n_hyp": n_hyp, "n_vars": n_var, "hyp_profile": hyp_profile,
        "domains": frozenset(t for t in tokens if t in NUMDOM),
        "quant_seq": tuple(t for t in tokens if t in QUANTIFIERS and t not in {"fun"}),
        "logic": Counter(t for t in tokens if t in LOGIC),
        "head": conclusion_head(concl),
        "literals": Counter(t for t in tokens if re.fullmatch(r"\d+(?:\.\d+)?", t)),
    }


SHAPE_FLAGS = ["n_hyp_changed", "hyp_profile_changed", "n_vars_changed", "domain_set_changed",
               "quantifier_seq_changed", "logic_profile_changed", "conclusion_head_changed",
               "literals_changed"]


def shape_diff(fa: dict, fb: dict) -> dict:
    flags = {
        "n_hyp_changed": fa["n_hyp"] != fb["n_hyp"],
        "hyp_profile_changed": fa["hyp_profile"] != fb["hyp_profile"],
        "n_vars_changed": fa["n_vars"] != fb["n_vars"],
        "domain_set_changed": fa["domains"] != fb["domains"],
        "quantifier_seq_changed": fa["quant_seq"] != fb["quant_seq"],
        "logic_profile_changed": fa["logic"] != fb["logic"],
        "conclusion_head_changed": fa["head"] != fb["head"],
        "literals_changed": fa["literals"] != fb["literals"],
    }
    flags["shape_changed"] = any(flags[k] for k in SHAPE_FLAGS)
    flags["shape_score"] = sum(flags[k] for k in SHAPE_FLAGS) / len(SHAPE_FLAGS)
    return flags


# --------------------------------------------------------------------------
# One comparison = all measures between two statement texts
# --------------------------------------------------------------------------

def compare(text_a: str, text_b: str, tree: bool = False, tree_cap: int = 250,
            indexed: bool = True) -> dict:
    a, b = normalise(text_a, "anon"), normalise(text_b, "anon")
    ai, bi = (normalise(text_a, "indexed"), normalise(text_b, "indexed")) if indexed else (a, b)
    res = {
        "len_a": len(a), "len_b": len(b),
        "identical": a == b,
        "identical_indexed": ai == bi,
        "ned": ned(a, b),
        "ned_indexed": ned(ai, bi),
        "jaccard": jaccard_distance(a, b),
        "tree_ned": tree_ned(a, b, tree_cap) if tree else None,
    }
    res.update(shape_diff(shape_features(a), shape_features(b)))
    return res


# --------------------------------------------------------------------------
# Analysis + report
# --------------------------------------------------------------------------

def _summ(xs: list[float], n_boot: int) -> str:
    if not xs:
        return "n=0"
    lo, hi = bootstrap_ci(xs, n_boot=n_boot)
    d = describe(xs)
    return (f"n={d['n']}  mean={d['mean']:.3f} (95% CI {lo:.3f}-{hi:.3f})  median={d['median']:.3f}  "
            f"p90={d['p90']:.3f}  identical={100 * d['frac_zero']:.1f}%")


def run_structure(items: list[dict], out_dir: Path, tree_edit: bool, n_boot: int,
                  n_perm: int, ext_dir=None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = group_pairs(items)
    refs = load_references(ext_dir) if ext_dir else load_references()
    verdicts = load_evaluation(ext_dir) if ext_dir else load_evaluation()
    if tree_edit and zss is None:
        print("[warn] --tree-edit requested but the `zss` package is not installed "
              "(pip install zss); skipping tree distance.")

    rows: list[dict] = []        # A: rigorous vs non-rigorous (+ B: vs reference)
    for (study, model, idx), d in sorted(pairs.items()):
        r, n = d["rigorous"], d["nonrigorous"]
        row = {"study": study, "model": model, "index": idx}
        row.update(compare(r["statement"], n["statement"], tree=tree_edit))
        ref = refs.get(idx, {}).get("reference") if study == "automated" else None
        if ref:
            c_r = compare(r["statement"], ref, indexed=False)
            c_n = compare(n["statement"], ref, indexed=False)
            row.update({"ned_rig_vs_ref": c_r["ned"], "ned_non_vs_ref": c_n["ned"],
                        "jaccard_rig_vs_ref": c_r["jaccard"], "jaccard_non_vs_ref": c_n["jaccard"],
                        "ref_identical_rig": c_r["identical"], "ref_identical_non": c_n["identical"]})
        if study == "automated":
            vr = verdicts.get((model, "rigorous", idx), "")
            vn = verdicts.get((model, "nonrigorous", idx), "")
            row["verdict_rig"], row["verdict_non"] = vr, vn
            row["verdict_class"] = ("both_equivalent" if vr == vn == "EQUIVALENT" else
                                    "both_not_equivalent" if vr == vn == "NOT_EQUIVALENT" else
                                    "verdict_flip" if {vr, vn} == {"EQUIVALENT", "NOT_EQUIVALENT"} else
                                    "other")
        rows.append(row)

    # C: cross-model control (same paraphrase, different model)
    cross: list[dict] = []
    by_key = {(it["study"], it["model"], it["ptype"], it["index"]): it for it in items}
    if {"gpt", "claude"} <= {it["model"] for it in items}:
        for (study, ptype, idx) in sorted({(i["study"], i["ptype"], i["index"]) for i in items}):
            g = by_key.get((study, "gpt", ptype, idx))
            c = by_key.get((study, "claude", ptype, idx))
            if g and c:
                cmp_ = compare(g["statement"], c["statement"], indexed=False)
                cross.append({"study": study, "ptype": ptype, "index": idx, "ned": cmp_["ned"],
                              "identical": cmp_["identical"], "shape_changed": cmp_["shape_changed"]})

    # ---- write per-pair detail
    (out_dir / "structure_pairs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (out_dir / "structure_cross_model.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cross) + "\n", encoding="utf-8")

    summary: dict = {}
    L: list[str] = []
    add = L.append
    add("STRUCTURAL SENSITIVITY -- how much does wording change the structure of the Lean output?")
    add("=" * 90)
    add(f"generated : {datetime.now().isoformat(timespec='seconds')}")
    add(f"pairs     : {len(rows)} (rigorous, non-rigorous) formalization pairs; "
        f"tree edit distance {'on' if (tree_edit and zss) else 'off'}")
    add("")
    add("Metric definitions (see structure.py for the exact implementation)")
    add("-" * 90)
    add("Statements are first NORMALISED: theorem name, comments, proof, header lines, namespace")
    add("prefixes (Real.sqrt = sqrt), ASCII/Unicode spellings, and the NAMES of bound variables /")
    add("hypotheses (alpha-renaming; every bound name -> VAR) are all erased.  Then:")
    add("  ned        = token Levenshtein distance / max length.  0 = identical after normalisation,")
    add("               1 = nothing in common.  'identical' % = share of pairs with ned == 0.")
    add("  jaccard    = 1 - Jaccard similarity of the multisets of tokens (ignores order).")
    add("  shape      = 8 yes/no checks (hypothesis count/kinds, variable count, number systems used,")
    add("               quantifier sequence, connectives, top-level form of the conclusion, numeric")
    add("               literals).  shape_changed = any check raised; shape_score = fraction raised.")
    add("A pair is called STRUCTURALLY DIFFERENT when its normalised statements are not identical")
    add("(ned > 0).  Because renaming and cosmetic differences are erased, this means the two")
    add("statements differ in what they say or in how they say it, not merely in naming.")
    add("")

    for study in sorted({r["study"] for r in rows}, reverse=True):
        add(f"{study.upper()} STUDY")
        add("=" * 90)
        sel_s = [r for r in rows if r["study"] == study]
        add("A. Paraphrase effect: rigorous vs non-rigorous formalization (same model)")
        add("-" * 90)
        for model in [m for m in MODELS if any(r["model"] == m for r in sel_s)] + ["ALL"]:
            sel = sel_s if model == "ALL" else [r for r in sel_s if r["model"] == model]
            name = "both models pooled" if model == "ALL" else MODELS[model]
            nid = sum(1 for r in sel if not r["identical"])
            lo, hi = wilson_ci(nid, len(sel))
            add(f"{name}")
            add(f"  structurally different pairs : {fmt_pct(nid, len(sel))}")
            add(f"  ned (anon)      : {_summ([r['ned'] for r in sel], n_boot)}")
            add(f"  ned (indexed)   : {_summ([r['ned_indexed'] for r in sel], n_boot)}")
            add(f"  jaccard         : {_summ([r['jaccard'] for r in sel], n_boot)}")
            tr = [r["tree_ned"] for r in sel if r.get("tree_ned") is not None]
            if tr:
                add(f"  tree ned        : {_summ(tr, n_boot)}   (pairs under the size cap)")
            ns = sum(1 for r in sel if r["shape_changed"])
            add(f"  shape changed   : {fmt_pct(ns, len(sel))};   mean shape_score = "
                f"{mean([r['shape_score'] for r in sel]):.3f}")
            flag_line = ", ".join(f"{f.replace('_changed', '')} {100 * sum(1 for r in sel if r[f]) / len(sel):.1f}%"
                                  for f in SHAPE_FLAGS)
            add(f"  per-check rate  : {flag_line}")
            summary[f"{study}/{model}/A"] = {
                "n": len(sel), "structurally_different": [nid, len(sel)],
                "ned_mean": mean([r["ned"] for r in sel]),
                "ned_median": describe([r["ned"] for r in sel]).get("median"),
                "shape_changed": [ns, len(sel)]}
            add("")

        # D. by correctness (automated only)
        if study == "automated":
            add("D. Does structure change even when BOTH outputs are judged correct?")
            add("-" * 90)
            add("(classes from the paper's dual-LLM equivalence verdicts for the two formalizations)")
            for cls in ("both_equivalent", "verdict_flip", "both_not_equivalent"):
                sub = [r for r in sel_s if r.get("verdict_class") == cls]
                if not sub:
                    continue
                nid = sum(1 for r in sub if not r["identical"])
                add(f"  {cls:<22} pairs={len(sub):>4}  structurally different: {fmt_pct(nid, len(sub))}")
                add(f"  {'':<22} ned: {_summ([r['ned'] for r in sub], n_boot)}")
                summary[f"{study}/D/{cls}"] = {"n": len(sub), "structurally_different": [nid, len(sub)],
                                                "ned_mean": mean([r["ned"] for r in sub])}
            be = [r for r in sel_s if r.get("verdict_class") == "both_equivalent"]
            if be:
                nid = sum(1 for r in be if not r["identical"])
                add(f"  => {nid} of {len(be)} pairs where BOTH formalizations are judged correct still "
                    f"differ structurally ({100 * nid / len(be):.1f}%).")
            add("")

            # B. reference drift
            add("B. Reference drift: is the non-rigorous output farther from the ORIGINAL formal")
            add("   statement (FormalMATH reference) than the rigorous one?  (paired, per problem)")
            add("-" * 90)
            for model in [m for m in MODELS if any(r["model"] == m for r in sel_s)] + ["ALL"]:
                sel = [r for r in (sel_s if model == "ALL" else [r for r in sel_s if r["model"] == model])
                       if "ned_non_vs_ref" in r]
                if not sel:
                    continue
                diffs = [r["ned_non_vs_ref"] - r["ned_rig_vs_ref"] for r in sel]
                lo, hi = bootstrap_ci(diffs, n_boot=n_boot)
                p = signflip_p(diffs, n_perm=n_perm)
                name = "both models pooled" if model == "ALL" else MODELS[model]
                add(f"{name}  (n={len(sel)})")
                add(f"  mean ned to reference : rigorous {mean([r['ned_rig_vs_ref'] for r in sel]):.3f}   "
                    f"non-rigorous {mean([r['ned_non_vs_ref'] for r in sel]):.3f}")
                add(f"  paired difference (non - rig) : {mean(diffs):+.3f}  (95% bootstrap CI {lo:+.3f} to {hi:+.3f}),"
                    f" sign-flip permutation p = {fmt_p(p)}")
                ir = sum(1 for r in sel if r["ref_identical_rig"])
                inn = sum(1 for r in sel if r["ref_identical_non"])
                add(f"  identical to reference after normalisation: rigorous {fmt_pct(ir, len(sel))}; "
                    f"non-rigorous {fmt_pct(inn, len(sel))}")
                summary[f"{study}/{model}/B"] = {"n": len(sel), "mean_diff": mean(diffs), "ci": [lo, hi], "p": p}
            add("")

            # C. cross-model control
            if cross:
                add("C. Model-choice control: GPT vs Claude on the SAME paraphrase")
                add("-" * 90)
                add("(puts the paraphrase effect in A in context: how different are two models' outputs")
                add(" for one and the same input?)")
                for ptype in ("rigorous", "nonrigorous"):
                    sub = [c for c in cross if c["study"] == study and c["ptype"] == ptype]
                    if sub:
                        nid = sum(1 for c in sub if not c["identical"])
                        add(f"  {ptype:<12} {fmt_pct(nid, len(sub))} structurally different;  "
                            f"ned: {_summ([c['ned'] for c in sub], n_boot)}")
                a_all = [r["ned"] for r in sel_s]
                x_all = [c["ned"] for c in cross if c["study"] == study]
                add(f"  mean ned: paraphrase effect (A, same model) = {mean(a_all):.3f}  vs  "
                    f"model-choice effect (C, same paraphrase) = {mean(x_all):.3f}")
                summary[f"{study}/C"] = {"paraphrase_effect_ned": mean(a_all), "model_effect_ned": mean(x_all)}
                add("")

    # biggest movers, for qualitative inspection
    add("Pairs with the largest structural divergence (for inspection)")
    add("-" * 90)
    top = sorted(rows, key=lambda r: -r["ned"])[:10]
    for r in top:
        add(f"  {r['study']}/{r['model']}/problem {r['index']}: ned={r['ned']:.3f} "
            f"shape_score={r['shape_score']:.2f}")
    add("  (full per-pair numbers: structure_pairs.jsonl)")
    add("")
    add("Caveats")
    add("-" * 90)
    add("* Binder detection and alpha-renaming are token-level heuristics, not a Lean parser. Shadowed")
    add("  names, pattern-matching binders and unusual notation can be mis-handled; because the same")
    add("  procedure is applied to both members of every pair, this adds noise, not a directional bias.")
    add("* Edit distance counts every difference equally. `a ≥ b` vs `b ≤ a`, or `(2 : ℝ)` vs `2`, count as")
    add("  differences although they may be semantically equal; the shape checks and the correctness")
    add("  split (D) help separate cosmetic from substantive change. Structure is not correctness.")
    add("* 'Reference drift' compares to the FormalMATH statement, whose own style (e.g. `open Real`,")
    add("  set-builder vs Finset forms) differs from the models'; read B as a paired contrast")
    add("  (rigorous vs non-rigorous against the SAME reference), not as an absolute distance.")
    add("* The manual study has no stored reference statements, so only analysis A is available for it.")
    (out_dir / "structure_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    report = "\n".join(L) + "\n"
    (out_dir / "structure_report.txt").write_text(report, encoding="utf-8")
    print(f"\nWrote {out_dir / 'structure_report.txt'}")
    print(report)
