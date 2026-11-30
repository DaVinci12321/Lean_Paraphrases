#!/usr/bin/env python3
"""Characterise the 110 problems that were pruned from the automated study.

Background
----------
The automated pipeline accepted 1000 paraphrase pairs.  Problems on which the two
LLM judges ended up on opposite sides in ANY of the four configurations
(2 models x 2 paraphrases) were dropped, leaving 890.  Reviewers asked whether
that pruning could bias the headline results (it may remove precisely the
hardest or most paraphrase-sensitive problems).  This script answers with data
that already exists on disk (`Extension/removed_problems/original_backup`), with
no API calls:

  1  COMPOSITION   are the 110 different from the 890 in source, domain, length,
                   formal-statement complexity, or how hard the paraphrase pair
                   was to generate?                         (permutation tests)
  2  ANATOMY       what exactly did the judges disagree about: which configs,
                   which judge said yes / no, with what confidence?
  3  DIFFICULTY    do the models' outputs on pruned problems look harder
                   (farther from the reference formalization, longer, less
                   stable between the two wordings)?
  4  SENSITIVITY   how would the headline numbers (equivalence rate, wording-
                   induced verdict flips) change if the 110 were included under
                   different ways of resolving the disagreements, and what are
                   the best/worst-case bounds?
  5  COMPILATION   (optional, --compile) do the pruned problems' outputs compile
                   as often as the kept ones'?  Needs the Lean project.

Run:   python pruning_analysis.py                (a few minutes, no network)
       python pruning_analysis.py --compile      (adds Lean; ~440 statements)
Output: results/pruning/pruning_report.txt, pruning_summary.json, pruning_problems.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))

import structure as st                                              # noqa: E402
from lp_data import EXT_DIR, MODELS, PTYPES, read_jsonl            # noqa: E402
from stats_utils import (bootstrap_diff_ci, describe, fmt_p, fmt_pct, mcnemar_exact_p,   # noqa: E402
                         mean, median, perm_test_categorical, perm_test_mean_diff,
                         wilson_ci)

CONFIGS = [(m, t) for m in MODELS for t in PTYPES]
CONFIG_NAME = {(m, t): f"{m}_{t}" for m, t in CONFIGS}
JUDGES = ["claude_opus_5", "gpt_5_6_sol"]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

class Data:
    """Everything about the original 1000 problems, keyed by ORIGINAL index."""

    def __init__(self, ext_dir: Path):
        rem = ext_dir / "removed_problems"
        bk = rem / "original_backup"
        for needed in (rem / "summary.json", rem / "index_map.json",
                       bk / "dataset" / "dataset.jsonl"):
            if not needed.exists():
                raise SystemExit(f"missing {needed}; the pruning backups are required")
        self.summary = json.loads((rem / "summary.json").read_text(encoding="utf-8"))
        self.removed = set(self.summary["removed_indices_original"])
        self.index_map = {int(k): v for k, v in
                          json.loads((rem / "index_map.json").read_text(encoding="utf-8"))["map"].items()}
        self.dataset = {r["index"]: r for r in read_jsonl(bk / "dataset" / "dataset.jsonl")}
        self.removed_info = {r["original_index"]: r for r in read_jsonl(rem / "removed_problems.jsonl")}
        self.evals = {c: {r["index"]: r for r in read_jsonl(bk / "evaluation" / f"{CONFIG_NAME[c]}.jsonl")}
                      for c in CONFIGS}
        self.bk_formal = {c: {r["index"]: r for r in read_jsonl(bk / "formalized" / c[0] /
                                                                  f"formalized_{c[1]}.jsonl")}
                          for c in CONFIGS}
        self.cur_formal = {c: {r["index"]: r for r in read_jsonl(ext_dir / "formalized" / c[0] /
                                                                   f"formalized_{c[1]}.jsonl")}
                           for c in CONFIGS}
        self.all_idx = sorted(self.dataset)
        self.kept = [i for i in self.all_idx if i not in self.removed]

    def statement(self, c: tuple, orig: int) -> str:
        """Pruned problems: the pre-pruning backup.  Kept problems: the current
        (flatten-bug-repaired) files, via the old->new index map."""
        if orig in self.removed:
            return (self.bk_formal[c][orig].get("statement") or "").strip()
        new = self.index_map.get(orig)
        return (self.cur_formal[c][new].get("statement") or "").strip() if new else ""

    def vote(self, c: tuple, orig: int, judge: str):
        v = (self.evals[c].get(orig, {}).get("verdicts") or {}).get(judge, {})
        if not v or "error" in v:
            return None
        return bool(v.get("equivalent"))

    def conf(self, c: tuple, orig: int, judge: str):
        v = (self.evals[c].get(orig, {}).get("verdicts") or {}).get(judge, {})
        try:
            return float(v.get("confidence"))
        except (TypeError, ValueError):
            return None

    def status(self, c: tuple, orig: int) -> str:
        return self.evals[c].get(orig, {}).get("status", "MISSING")


def domain_top(domain: str) -> str:
    parts = [p.strip() for p in (domain or "").replace(";", "").split("->") if p.strip()]
    if not parts:
        return "unknown"
    return parts[1] if len(parts) > 1 and parts[0] == "Mathematics" else parts[0]


# --------------------------------------------------------------------------
# Per-problem features
# --------------------------------------------------------------------------

def build_features(d: Data) -> dict[int, dict]:
    feats: dict[int, dict] = {}
    for i in d.all_idx:
        r = d.dataset[i]
        ref_tokens = st.normalise(r.get("formal_flat", ""))
        shape = st.shape_features(ref_tokens)
        mc = r.get("min_confidence") or {}
        f = {
            "orig_index": i, "removed": i in d.removed,
            "origin": r.get("source_origin", "?"), "domain": domain_top(r.get("domain", "")),
            "src_len": len(r.get("source_problem", "")),
            "rig_len": len(r.get("rigorous", "")), "non_len": len(r.get("nonrigorous", "")),
            "len_ratio": len(r.get("nonrigorous", "")) / max(1, len(r.get("rigorous", ""))),
            "ref_tokens": len(ref_tokens), "ref_hyps": shape["n_hyp"], "ref_vars": shape["n_vars"],
            "ref_quantifiers": len(shape["quant_seq"]),
            "attempts_to_accept": r.get("accepted_on_attempt"),
            "min_paraphrase_conf": min(mc.values()) if mc else None,
        }
        ned_ref, cand_len, ident = [], [], []
        for c in CONFIGS:
            s = d.statement(c, i)
            toks = st.normalise(s)
            cand_len.append(len(toks))
            if s and r.get("formal_flat"):
                cmp_ = st.compare(s, r["formal_flat"], indexed=False)
                ned_ref.append(cmp_["ned"])
                ident.append(1.0 if cmp_["identical"] else 0.0)
            f[f"ned_ref_{CONFIG_NAME[c]}"] = ned_ref[-1] if s and r.get("formal_flat") else None
        f["mean_ned_to_ref"] = mean(ned_ref) if ned_ref else None
        f["mean_candidate_tokens"] = mean(cand_len) if cand_len else None
        f["frac_identical_to_ref"] = mean(ident) if ident else None
        for m in MODELS:
            sr, sn = d.statement((m, "rigorous"), i), d.statement((m, "nonrigorous"), i)
            f[f"ned_pair_{m}"] = st.compare(sr, sn, indexed=False)["ned"] if sr and sn else None
        pairs = [f[f"ned_pair_{m}"] for m in MODELS if f[f"ned_pair_{m}"] is not None]
        f["mean_ned_pair"] = mean(pairs) if pairs else None
        feats[i] = f
    return feats


# --------------------------------------------------------------------------
# Report helpers
# --------------------------------------------------------------------------

NUMERIC_METRICS = [
    ("src_len", "source problem length (chars)"),
    ("rig_len", "rigorous paraphrase length (chars)"),
    ("non_len", "non-rigorous paraphrase length (chars)"),
    ("len_ratio", "non-rigorous / rigorous length ratio"),
    ("ref_tokens", "reference formal statement size (tokens)"),
    ("ref_hyps", "reference: number of hypotheses"),
    ("ref_quantifiers", "reference: number of quantifiers/binders"),
    ("attempts_to_accept", "attempts needed to generate an accepted pair"),
    ("min_paraphrase_conf", "lowest judge confidence when pair was accepted"),
    ("mean_candidate_tokens", "model output size (tokens, mean of 4 configs)"),
    ("mean_ned_to_ref", "distance of model output from reference (ned, mean of 4)"),
    ("frac_identical_to_ref", "share of 4 outputs identical to the reference"),
    ("mean_ned_pair", "rigorous-vs-non-rigorous output distance (ned, mean of 2 models)"),
]


def compare_numeric(rows_removed: list[dict], rows_kept: list[dict], key: str, n_perm: int,
                    n_boot: int) -> dict | None:
    x = [r[key] for r in rows_removed if r.get(key) is not None]
    y = [r[key] for r in rows_kept if r.get(key) is not None]
    if len(x) < 5 or len(y) < 5:
        return None
    lo, hi = bootstrap_diff_ci(x, y, n_boot=n_boot)
    return {"n_removed": len(x), "n_kept": len(y), "mean_removed": mean(x), "mean_kept": mean(y),
            "median_removed": median(x), "median_kept": median(y), "diff": mean(x) - mean(y),
            "ci": [lo, hi], "p": perm_test_mean_diff(x, y, n_perm=n_perm)}


def composition_section(feats: dict[int, dict], n_perm: int, n_boot: int, L: list[str],
                        summary: dict) -> None:
    add = L.append
    removed = [f for f in feats.values() if f["removed"]]
    kept = [f for f in feats.values() if not f["removed"]]
    add("1. COMPOSITION: are the 110 pruned problems different from the 890 kept?")
    add("=" * 90)
    add(f"pruned n={len(removed)}, kept n={len(kept)}.  p-values are permutation tests (no distributional")
    add("assumptions); with ~13 metrics a few p < 0.05 are expected by chance, so read patterns, not single p's.")
    add("")
    for key, title in (("origin", "source dataset (origin)"), ("domain", "mathematical domain")):
        labels = [1 if f["removed"] else 0 for f in feats.values()]
        cats = [f[key] for f in feats.values()]
        cnt = Counter(cats)
        small = {c for c, n in cnt.items() if n < 15}
        cats2 = ["(other, <15 problems)" if c in small else c for c in cats]
        p = perm_test_categorical(labels, cats2, n_perm=min(n_perm, 2000))
        add(f"By {title}   (independence test p = {fmt_p(p)})")
        tally = Counter(cats2)
        tally_r = Counter(c for c, f in zip(cats2, feats.values()) if f["removed"])
        add(f"  {'category':<42}{'total':>6}{'pruned':>8}   pruned rate (95% CI)")
        for c, n in tally.most_common():
            k = tally_r.get(c, 0)
            lo, hi = wilson_ci(k, n)
            add(f"  {c[:41]:<42}{n:>6}{k:>8}   {100 * k / n:5.1f}%  ({100 * lo:.1f}-{100 * hi:.1f})")
        add(f"  overall pruning rate: {100 * len(removed) / len(feats):.1f}%")
        summary[f"composition_{key}_p"] = p
        add("")
    add("Numeric properties   (mean pruned vs mean kept; difference with 95% bootstrap CI; permutation p)")
    add(f"  {'metric':<62}{'pruned':>9}{'kept':>9}{'diff':>9}   95% CI            p")
    sig = []
    for key, title in NUMERIC_METRICS:
        res = compare_numeric(removed, kept, key, n_perm, n_boot)
        if not res:
            continue
        summary[f"composition_{key}"] = res
        add(f"  {title:<62}{res['mean_removed']:>9.3f}{res['mean_kept']:>9.3f}{res['diff']:>+9.3f}   "
            f"[{res['ci'][0]:+.3f},{res['ci'][1]:+.3f}]  {fmt_p(res['p'])}")
        if res["p"] < 0.05:
            sig.append((title, res))
    add("")
    if sig:
        add("Metrics where pruned and kept problems differ at p < 0.05:")
        for title, res in sig:
            add(f"  - {title}: pruned {res['mean_removed']:.3f} vs kept {res['mean_kept']:.3f} "
                f"(p = {fmt_p(res['p'])})")
    else:
        add("No numeric property differs between pruned and kept problems at p < 0.05.")
    add("")


def anatomy_section(d: Data, L: list[str], summary: dict) -> None:
    add = L.append
    add("2. ANATOMY OF THE DISAGREEMENTS")
    add("=" * 90)
    per_cfg = {CONFIG_NAME[c]: sum(1 for i in d.removed if d.status(c, i) == "UNDECIDED") for c in CONFIGS}
    expected = d.summary.get("disagreements_per_configuration", {})
    add("Undecided problems per configuration among the pruned set (pipeline summary in brackets):")
    for name, n in per_cfg.items():
        add(f"  {name:<20}{n:>4}   [{expected.get(name, '?')}]")
    n_split = Counter(sum(1 for c in CONFIGS if d.status(c, i) == "UNDECIDED") for i in d.removed)
    add("Number of configurations (of 4) that split, per pruned problem:")
    for k in sorted(n_split):
        add(f"  {k} configuration(s): {n_split[k]} problems")
    gpt_only = sum(1 for i in d.removed if any(d.status(("gpt", t), i) == "UNDECIDED" for t in PTYPES)
                   and not any(d.status(("claude", t), i) == "UNDECIDED" for t in PTYPES))
    claude_only = sum(1 for i in d.removed if any(d.status(("claude", t), i) == "UNDECIDED" for t in PTYPES)
                      and not any(d.status(("gpt", t), i) == "UNDECIDED" for t in PTYPES))
    both = len(d.removed) - gpt_only - claude_only
    add(f"Problem level: split only for GPT's outputs {gpt_only}, only for Claude's {claude_only}, both {both}")
    rig_only = sum(1 for i in d.removed if any(d.status((m, "rigorous"), i) == "UNDECIDED" for m in MODELS)
                   and not any(d.status((m, "nonrigorous"), i) == "UNDECIDED" for m in MODELS))
    non_only = sum(1 for i in d.removed if any(d.status((m, "nonrigorous"), i) == "UNDECIDED" for m in MODELS)
                   and not any(d.status((m, "rigorous"), i) == "UNDECIDED" for m in MODELS))
    add(f"By wording: split only on the rigorous paraphrase {rig_only}, only on the non-rigorous {non_only}, "
        f"on both {len(d.removed) - rig_only - non_only}")
    add("")
    patterns: Counter = Counter()
    reasons: Counter = Counter()
    conf_no, conf_yes = [], []
    for c in CONFIGS:
        for i in d.removed:
            if d.status(c, i) != "UNDECIDED":
                continue
            vc, vg = d.vote(c, i, JUDGES[0]), d.vote(c, i, JUDGES[1])
            reason = d.evals[c][i].get("reason", "")
            reasons["judges disagreed" if "disagreed" in reason else
                    "agreed but low confidence" if "neither reached" in reason else "other / judge error"] += 1
            if vc is None or vg is None:
                continue
            if vc != vg:
                patterns[f"Claude judge says {'yes' if vc else 'no'}, GPT judge says {'yes' if vg else 'no'}"] += 1
                for j in JUDGES:
                    v = d.vote(c, i, j)
                    cf = d.conf(c, i, j)
                    if cf is not None:
                        (conf_yes if v else conf_no).append(cf)
    add("Why each undecided configuration was undecided:")
    for k, n in reasons.most_common():
        add(f"  {k:<30}{n:>5}")
    add("Direction of the disagreements (all undecided configurations of pruned problems):")
    for k, n in patterns.most_common():
        add(f"  {k:<50}{n:>5}")
    if conf_yes and conf_no:
        add(f"Mean confidence of the dissenting votes: 'equivalent' votes {mean(conf_yes):.2f}, "
            f"'not equivalent' votes {mean(conf_no):.2f}")
    # judge strictness over everything
    add("Overall strictness of each judge (share of 'not equivalent' votes, all 1000 problems x 4 configs):")
    for j in JUDGES:
        votes = [d.vote(c, i, j) for c in CONFIGS for i in d.all_idx]
        votes = [v for v in votes if v is not None]
        add(f"  {j:<16}{fmt_pct(sum(1 for v in votes if not v), len(votes))}")
    summary["anatomy"] = {"per_config": per_cfg, "n_configs_split": dict(n_split),
                          "gpt_only": gpt_only, "claude_only": claude_only, "both": both,
                          "patterns": dict(patterns), "reasons": dict(reasons)}
    add("")


# --- sensitivity ----------------------------------------------------------

def scenario_labels(d: Data, c: tuple, scenario: str) -> dict[int, bool | None]:
    """Per-problem True/False/None verdict for one configuration."""
    out: dict[int, bool | None] = {}
    for i in d.all_idx:
        status = d.status(c, i)
        pub = True if status == "EQUIVALENT" else False if status == "NOT_EQUIVALENT" else None
        if scenario == "published rule":
            out[i] = pub
        elif scenario == "undecided = wrong":
            out[i] = False if pub is None else pub
        elif scenario == "undecided = right":
            out[i] = True if pub is None else pub
        elif scenario == "Claude judge alone":
            out[i] = d.vote(c, i, JUDGES[0])
        elif scenario == "GPT judge alone":
            out[i] = d.vote(c, i, JUDGES[1])
        else:
            raise ValueError(scenario)
    return out


SCENARIOS = ["published rule", "undecided = wrong", "undecided = right", "Claude judge alone",
             "GPT judge alone"]


def sensitivity_section(d: Data, L: list[str], summary: dict) -> None:
    add = L.append
    add("4. SENSITIVITY: would including the 110 change the headline results?")
    add("=" * 90)
    add("The published numbers use the 890 kept problems and the published decision rule. Here the")
    add("same quantities are recomputed on all 1000 problems, resolving the pruned problems' split")
    add("verdicts in different ways:")
    add("  published rule       status as published (undecided configurations drop out of that statistic)")
    add("  undecided = wrong    every undecided configuration counted as NOT equivalent (pessimistic)")
    add("  undecided = right    every undecided configuration counted as equivalent (optimistic)")
    add("  Claude/GPT judge alone   one judge's verdict for every configuration (no undecided class)")
    add("")
    # published (kept only) reference rows, for self-validation against the paper
    add("4a. Equivalence rate per configuration")
    add("-" * 90)
    add(f"  {'configuration':<20}{'kept 890 (published)':>24}  " + "  ".join(f"{s:>20}" for s in SCENARIOS))
    for c in CONFIGS:
        pub = scenario_labels(d, c, "published rule")
        kept = [pub[i] for i in d.kept]
        k, n = sum(1 for v in kept if v), sum(1 for v in kept if v is not None)
        row = f"  {CONFIG_NAME[c]:<20}{100 * k / max(1, n):>23.1f}%  "
        cells = []
        for s in SCENARIOS:
            lab = scenario_labels(d, c, s)
            vals = [v for v in lab.values() if v is not None]
            cells.append(f"{100 * sum(1 for v in vals if v) / max(1, len(vals)):>19.1f}%")
            summary.setdefault("equiv_rate", {}).setdefault(CONFIG_NAME[c], {})[s] = \
                [sum(1 for v in vals if v), len(vals)]
        add(row + "  ".join(cells))
    add("")
    add("4b. Wording-induced verdict flips (same model, same problem: correct on one wording, wrong on the other)")
    add("-" * 90)
    add("flip rate = flips / problems for which both wordings have a verdict, with 95% Wilson interval.")
    for m in MODELS:
        cr, cn = (m, "rigorous"), (m, "nonrigorous")
        add(f"{MODELS[m]}")
        for label, idxs in (("kept 890", d.kept), ("all 1000", d.all_idx), ("pruned 110", sorted(d.removed))):
            for s in SCENARIOS:
                lr, ln = scenario_labels(d, cr, s), scenario_labels(d, cn, s)
                pairs = [(lr[i], ln[i]) for i in idxs if lr[i] is not None and ln[i] is not None]
                if not pairs:
                    continue
                flips = sum(1 for a, b in pairs if a != b)
                if label == "kept 890" and s != "published rule":
                    continue          # the 890 are only meaningful under the published rule here
                if label == "pruned 110" and s == "published rule":
                    continue          # their published status is 'undecided' by construction
                lo, hi = wilson_ci(flips, len(pairs))
                only_r = sum(1 for a, b in pairs if a and not b)
                only_n = sum(1 for a, b in pairs if b and not a)
                add(f"  {label:<11}{s:<22} pairs={len(pairs):>5}  flips={flips:>4} = {100 * flips / len(pairs):5.2f}% "
                    f"({100 * lo:.2f}-{100 * hi:.2f})   only-rigorous-correct {only_r}, "
                    f"only-non-rigorous-correct {only_n}, McNemar p={fmt_p(mcnemar_exact_p(only_r, only_n))}")
                summary.setdefault("flips", {}).setdefault(m, {})[f"{label}/{s}"] = {
                    "pairs": len(pairs), "flips": flips, "only_rigorous": only_r, "only_nonrigorous": only_n}
        add("")
    add("4c. Best/worst-case bounds on the flip rate over all 1000 problems (published statuses)")
    add("-" * 90)
    add("lower bound: only the flips among problems decided on both wordings;")
    add("upper bound: additionally every problem with an undecided wording counted as a flip.")
    for m in MODELS:
        pr = scenario_labels(d, (m, "rigorous"), "published rule")
        pn = scenario_labels(d, (m, "nonrigorous"), "published rule")
        decided = [(pr[i], pn[i]) for i in d.all_idx if pr[i] is not None and pn[i] is not None]
        flips = sum(1 for a, b in decided if a != b)
        undec = sum(1 for i in d.all_idx if pr[i] is None or pn[i] is None)
        n = len(d.all_idx)
        kept_pairs = [(pr[i], pn[i]) for i in d.kept]
        kept_flips = sum(1 for a, b in kept_pairs if a is not None and b is not None and a != b)
        add(f"  {MODELS[m]:<14} published (890 kept): {kept_flips}/{len(d.kept)} = {100 * kept_flips / len(d.kept):.2f}%   "
            f"all 1000: between {100 * flips / n:.2f}% and {100 * (flips + undec) / n:.2f}%  "
            f"({flips} certain flips, {undec} problems with an undecided wording)")
        summary.setdefault("flip_bounds", {})[m] = {"kept_flips": kept_flips, "kept_n": len(d.kept),
                                                    "certain_flips_1000": flips, "undecided_problems": undec, "n": n}
    add("")


def difficulty_section(feats: dict[int, dict], L: list[str], summary: dict, n_perm: int, n_boot: int) -> None:
    add = L.append
    removed = [f for f in feats.values() if f["removed"]]
    kept = [f for f in feats.values() if not f["removed"]]
    add("3. DIFFICULTY PROXIES ON THE MODELS' OUTPUTS (pruned vs kept)")
    add("=" * 90)
    add("(distances use the normalised-token edit distance 'ned' of structure.py; 0 = identical)")
    cols = [("mean_ned_to_ref", "distance from the reference formalization"),
            ("frac_identical_to_ref", "share identical to the reference"),
            ("mean_candidate_tokens", "output size (tokens)"),
            ("mean_ned_pair", "rigorous-vs-non-rigorous output distance")]
    for c in CONFIGS:
        cols.append((f"ned_ref_{CONFIG_NAME[c]}", f"distance from reference, {CONFIG_NAME[c]}"))
    for m in MODELS:
        cols.append((f"ned_pair_{m}", f"rigorous-vs-non-rigorous distance, {m}"))
    add(f"  {'metric':<56}{'pruned':>9}{'kept':>9}{'diff':>9}   95% CI            p")
    for key, title in cols:
        res = compare_numeric(removed, kept, key, n_perm, n_boot)
        if res:
            summary.setdefault("difficulty", {})[key] = res
            add(f"  {title:<56}{res['mean_removed']:>9.3f}{res['mean_kept']:>9.3f}{res['diff']:>+9.3f}   "
                f"[{res['ci'][0]:+.3f},{res['ci'][1]:+.3f}]  {fmt_p(res['p'])}")
    add("")


# --- optional Lean compilation of the pruned outputs ----------------------

def compile_section(d: Data, args, L: list[str], summary: dict) -> None:
    add = L.append
    add("5. COMPILATION OF THE PRUNED PROBLEMS' OUTPUTS")
    add("=" * 90)
    import lean_compile as lc                                       # imported lazily
    from lp_data import _header_lines
    out_dir = args.out_dir.parent / "compilation"      # shares run_validation.py's compile cache
    work = out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    cache = lc.Cache(out_dir / "compile_cache.jsonl")
    items = []
    for c in CONFIGS:
        for i in sorted(d.removed):
            rec = d.bk_formal[c][i]
            items.append({"study": "pruned", "model": c[0], "ptype": c[1], "index": i,
                          "preamble": _header_lines(rec.get("preamble", "")),
                          "statement": (rec.get("statement") or "").strip()})
    res = lc.compile_items(items, "as_written", args.lean_project, work, cache, args.jobs,
                           args.batch_size, args.timeout, min(args.timeout, 1800))
    pruned_pass = [res[lc.item_key(it)]["passed"] for it in items]
    add(f"pruned problems (110 x 4 outputs): compiles {fmt_pct(sum(pruned_pass), len(pruned_pass))}")
    kept_file = args.out_dir.parent / "compilation" / "compilation_results.jsonl"
    if kept_file.exists():
        kept_rows = [json.loads(l) for l in kept_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept_pass = [1.0 if r["passed_as_written"] else 0.0 for r in kept_rows if r["study"] == "automated"]
        add(f"kept problems   ( 890 x 4 outputs): compiles {fmt_pct(int(sum(kept_pass)), len(kept_pass))}")
        p = perm_test_mean_diff([1.0 if x else 0.0 for x in pruned_pass], kept_pass, n_perm=args.permutations)
        add(f"difference in compile rate (pruned - kept): "
            f"{100 * (mean([1.0 if x else 0.0 for x in pruned_pass]) - mean(kept_pass)):+.1f} points, permutation p = {fmt_p(p)}")
        summary["compile_pruned_vs_kept_p"] = p
    else:
        add("(run `run_validation.py compile` first to get the kept problems' rate for comparison)")
    add("")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ext-dir", type=Path, default=EXT_DIR)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "pruning")
    ap.add_argument("--permutations", type=int, default=5000)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--compile", action="store_true", help="also compile the pruned outputs with Lean")
    ap.add_argument("--lean-project", type=Path, default=HERE / "lean_env")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = Data(args.ext_dir)
    print(f"Loaded {len(d.all_idx)} problems ({len(d.removed)} pruned, {len(d.kept)} kept).")
    feats = build_features(d)

    L: list[str] = []
    summary: dict = {}
    L += ["CHARACTERISING THE 110 PRUNED PROBLEMS",
          "=" * 90,
          f"generated : {datetime.now().isoformat(timespec='seconds')}",
          f"rule      : {d.summary.get('rule')}",
          f"problems  : {len(d.all_idx)} before pruning, {len(d.removed)} removed, {len(d.kept)} kept",
          "",
          "Question: did pruning the problems on which the two LLM judges disagreed bias the results,",
          "e.g. by removing the hardest or most wording-sensitive problems?  Sections 1-4 use only data",
          "already on disk (no API calls).", ""]
    composition_section(feats, args.permutations, args.bootstrap, L, summary)
    anatomy_section(d, L, summary)
    difficulty_section(feats, L, summary, args.permutations, args.bootstrap)
    sensitivity_section(d, L, summary)
    if args.compile:
        compile_section(d, args, L, summary)

    # per-problem listing
    L += ["APPENDIX: the 110 pruned problems", "=" * 90,
          f"{'orig#':>6} {'origin':<11}{'domain':<28}{'split configs':<34}problem (first 70 chars)"]
    rows = []
    for i in sorted(d.removed):
        f = feats[i]
        split = [CONFIG_NAME[c] for c in CONFIGS if d.status(c, i) == "UNDECIDED"]
        problem = " ".join(d.dataset[i].get("source_problem", "").split())
        L.append(f"{i:>6} {f['origin'][:10]:<11}{f['domain'][:27]:<28}"
                 f"{','.join(s.replace('rigorous', 'r').replace('nonr', 'n') for s in split)[:33]:<34}{problem[:70]}")
        rows.append({**{k: v for k, v in f.items()}, "split_configs": split,
                     "judge_votes": {CONFIG_NAME[c]: {j: d.vote(c, i, j) for j in JUDGES} for c in CONFIGS},
                     "source_problem": d.dataset[i].get("source_problem", "")})
    L += ["", "Caveats", "-" * 90,
          "* Pruned problems are by construction ones on which two strong judges disagreed, so they are",
          "  expected to be harder or more ambiguous; this report measures how much, and whether the",
          "  headline conclusions depend on them.",
          "* The 'judge alone' scenarios are not human adjudication. Only a human (or a third, independent",
          "  judge) can say which side was right on the disputed problems.",
          "* Composition tests use the original 1000-problem backup; kept problems' output statistics use the",
          "  current (flatten-bug-repaired) files, pruned problems' use the pre-pruning backup."]
    report = "\n".join(L) + "\n"
    (args.out_dir / "pruning_report.txt").write_text(report, encoding="utf-8")
    (args.out_dir / "pruning_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                                 default=str), encoding="utf-8")
    (args.out_dir / "pruning_problems.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n", encoding="utf-8")
    print(report)
    print(f"Wrote {args.out_dir / 'pruning_report.txt'}")


if __name__ == "__main__":
    main()
