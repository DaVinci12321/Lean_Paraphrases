#!/usr/bin/env python3
"""Do the paper's two LLM judges judge the way the human author did?

The manual study (Manual/: 50 problems x 2 paraphrases, formalized by GPT 5.6 Sol
and Claude Opus 5) was checked BY HAND.  The automated study replaced that
checking with a dual-LLM judge.  This script runs the SAME dual judge (same
prompt, schema, models, decision rule and threshold as
Extension/check_autoformalizations.py) on the manual study's 200 formalizations
and compares its verdicts with the author's own labels.

Inputs (defaults are in Manual/):
  gpt_output.txt, claude_output.txt   the printed output of
                                      leanparaphrasescode_gpt.py / _anthropic.py
                                      -- the EXACT outputs the author labelled
  human_labels.csv                    the author's verdicts (see `template`)
  reference_formal.txt  (optional)    50 lines, line i = a known-good Lean
                                      statement for problem i, used as context
                                      by the production judge
  leanparaphrasesdataset.txt          the 100 natural-language problems (in repo)

Commands:
  template   write human_labels_template.csv to fill in (no network)
  generate   (rarely needed) call the two models to create the output files
  judge      run the dual judge on the 200 outputs  (API calls; resumable)
  analyze    compare judge verdicts with human_labels.csv -> report (no network)
  all        judge + analyze

  --dry-run  stub judge verdicts, no API calls and no keys needed

Output: results/judge_vs_human/manual_judge_verdicts.jsonl, manual_judge_report.txt,
        manual_judge_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE.parent / "Extension"))        # the production judge lives here

from lp_data import MANUAL_DIR, MODELS, parse_manual_output       # noqa: E402
from stats_utils import (bootstrap_kappa_ci, cohens_kappa, fmt_p, fmt_pct, mcnemar_exact_p,  # noqa: E402
                         mean, wilson_ci)

JUDGE_NAMES = ["claude_opus_5", "gpt_5_6_sol"]
PAPER_COUNTS = {("gpt", "rigorous"): 48, ("gpt", "nonrigorous"): 47,          # correct outputs in the paper
                ("claude", "rigorous"): 47, ("claude", "nonrigorous"): 46}


# --------------------------------------------------------------------------
# Loading the manual study
# --------------------------------------------------------------------------

def load_problems() -> dict[tuple[str, int], str]:
    """(ptype, problem number 1..50) -> the paraphrase text that was formalized."""
    lines = (MANUAL_DIR / "leanparaphrasesdataset.txt").read_text(encoding="utf-8").splitlines()
    lines = [l.strip() for l in lines if l.strip()]
    if len(lines) != 100:
        raise SystemExit(f"expected 100 problems in leanparaphrasesdataset.txt, found {len(lines)}")
    return {("rigorous" if i < 50 else "nonrigorous", (i % 50) + 1): lines[i] for i in range(100)}


def load_outputs(gpt_path: Path | None, claude_path: Path | None) -> list[dict]:
    items = []
    for model, path, default in (("gpt", gpt_path, MANUAL_DIR / "gpt_output.txt"),
                                 ("claude", claude_path, MANUAL_DIR / "claude_output.txt")):
        path = Path(path) if path else default
        if not path.exists():
            print(f"[missing] {path} -- the printed output of the {MODELS[model]} manual script. "
                  f"It must be the exact output you labelled (see README).")
            continue
        items.extend(parse_manual_output(path, model))
    return items


def item_key(it: dict) -> str:
    return f"{it['model']}/{it['ptype']}/{it['index']}"


def load_references() -> dict[int, str]:
    path = MANUAL_DIR / "reference_formal.txt"
    if not path.exists():
        return {}
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
    return {i + 1: l for i, l in enumerate(lines) if l}


# --------------------------------------------------------------------------
# Human labels
# --------------------------------------------------------------------------

CORRECT = {"correct", "c", "yes", "y", "1", "true", "right", "ok"}
INCORRECT = {"incorrect", "i", "no", "n", "0", "false", "wrong", "bad"}


def load_labels(path: Path, incorrect_only: bool) -> tuple[dict[str, dict], list[str]]:
    """key -> {'correct': bool, 'note': str}.  Returns (labels, warnings)."""
    warnings: list[str] = []
    labels: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(l for l in fh if not l.lstrip().startswith("#"))]
    for r in rows:
        model = (r.get("model") or "").strip().lower()
        ptype = (r.get("ptype") or "").strip().lower().replace("-", "").replace("_", "")
        try:
            problem = int(str(r.get("problem")).strip())
        except (TypeError, ValueError):
            warnings.append(f"bad problem number in row {r}")
            continue
        lab = (r.get("label") or "").strip().lower()
        key = f"{model}/{ptype}/{problem}"
        if incorrect_only:
            labels[key] = {"correct": False, "note": (r.get("note") or "").strip()}
        elif lab in CORRECT:
            labels[key] = {"correct": True, "note": (r.get("note") or "").strip()}
        elif lab in INCORRECT:
            labels[key] = {"correct": False, "note": (r.get("note") or "").strip()}
        elif lab:
            warnings.append(f"unrecognised label '{lab}' for {key}")
        # empty label: not labelled yet -> left out
    return labels, warnings


def write_template(path: Path) -> None:
    rows = [(m, t, i) for m in MODELS for t in ("rigorous", "nonrigorous") for i in range(1, 51)]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("# Fill the `label` column with: correct  or  incorrect   (your own judgement of the\n"
                 "# model's formalization against the natural-language paraphrase, as in the paper).\n"
                 "# `problem` is the pair number 1..50 (line i of rigorousparaphrases.txt / nonrigorousparaphrases.txt).\n"
                 "# `note` is optional (e.g. why it is wrong); it is shown next to disagreements in the report.\n"
                 "# Lines starting with # are ignored.  The paper reports 95/100 (GPT) and 93/100 (Claude) correct.\n")
        w = csv.writer(fh)
        w.writerow(["model", "ptype", "problem", "label", "note"])
        for m, t, i in rows:
            w.writerow([m, t, i, "", ""])
    print(f"wrote {path} ({len(rows)} rows to fill in)")


# --------------------------------------------------------------------------
# Running the production judge
# --------------------------------------------------------------------------

def load_judge():
    """Import the production judge pieces (kept in Extension/)."""
    import check_autoformalizations as ca                 # noqa: F401
    import lp_common as lc                                  # noqa: F401
    return ca, lc


def make_prompt(ca, lc, problem: str, candidate: str, reference: str | None) -> str:
    if reference:
        return ca.judge_prompt(problem, candidate, reference)
    # reference-free variant of the production prompt
    return "\n".join([
        "THE PROBLEM (natural language)", problem, "",
        "THE CANDIDATE (Lean 4 formalization under judgement)",
        lc.rebuild_lean("", candidate), "",
        "Does the candidate state the same mathematics as the problem?"])


def candidate_text(lc, it: dict) -> str:
    block = "\n".join(list(it.get("preamble") or []) + [it["statement"]])
    flat = lc.flatten_lean(block)
    return flat or it["statement"]


def is_stub(rec: dict) -> bool:
    """True for placeholder verdicts written by --dry-run (never real judge output)."""
    return bool(rec.get("dry_run")) or any(
        (v or {}).get("analysis") == "dry run" for v in (rec.get("verdicts") or {}).values())


def fake_verdicts(ca, key: str) -> dict:
    n = sum(ord(ch) for ch in key)
    return {ca.JUDGE_ANTHROPIC: ca.fake_verdict(n), ca.JUDGE_OPENAI: ca.fake_verdict(n + 1)}


def run_judges(items: list[dict], problems: dict, refs: dict, out_path: Path, args) -> None:
    ca, lc = load_judge()
    wanted = {"gpt": [ca.JUDGE_OPENAI], "claude": [ca.JUDGE_ANTHROPIC]}.get(
        getattr(args, "only", None), [ca.JUDGE_ANTHROPIC, ca.JUDGE_OPENAI])
    have = load_verdicts(out_path, args.dry_run)       # merged per output; errored verdicts do not count
    def missing(key: str) -> bool:
        got = {n for n, v in (have.get(key, {}).get("verdicts") or {}).items() if "error" not in (v or {})}
        return any(w not in got for w in wanted)
    todo = [it for it in items if missing(item_key(it))]
    done = [it for it in items if not missing(item_key(it))]
    print(f"{len(items)} outputs, {len(done)} already judged, {len(todo)} to judge "
          f"({'dry run' if args.dry_run else f'live API calls: {len(wanted)} per output'})")
    clients = None if args.dry_run else lc.Clients(effort=args.effort)
    if not args.dry_run and not refs:
        print("[note] no reference_formal.txt: judging WITHOUT a reference statement (the production "
              "run showed the judges a reference; see README).")

    def work(it: dict) -> dict:
        problem = problems[(it["ptype"], it["index"])]
        cand = candidate_text(lc, it)
        rec = {"key": item_key(it), "model": it["model"], "ptype": it["ptype"], "problem": it["index"],
               "paraphrase": problem, "candidate": cand, "used_reference": bool(refs.get(it["index"]))}
        if args.dry_run:
            rec["verdicts"] = fake_verdicts(ca, rec["key"])
            rec["dry_run"] = True
            return rec
        prompt = make_prompt(ca, lc, problem, cand, refs.get(it["index"]))
        verdicts: dict = {}

        def run(name, fn):
            try:
                verdicts[name] = fn()
            except Exception as exc:                      # noqa: BLE001
                verdicts[name] = {"error": f"{type(exc).__name__}: {exc}"}

        calls = {ca.JUDGE_ANTHROPIC: lambda: clients.anthropic_json(
                     ca.JUDGE_SYSTEM, prompt, ca.JUDGE_SCHEMA, "verdict", model=ca.ANTHROPIC_MODEL),
                 ca.JUDGE_OPENAI: lambda: clients.openai_json(
                     ca.JUDGE_SYSTEM, prompt, ca.JUDGE_SCHEMA, "verdict", model=ca.OPENAI_MODEL)}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(run, name, calls[name]) for name in wanted]
            for f in futs:
                f.result()
        rec["verdicts"] = verdicts
        return rec

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out_path, "a", encoding="utf-8") as fh:
        for n, rec in enumerate(pool.map(work, todo), 1):
            errs = [str((v or {}).get("error", "")) for v in rec["verdicts"].values()]
            if errs and all(errs) and any(k in e for e in errs for k in
                                          ("AuthenticationError", "PermissionDenied", "401", "403")):
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit("\nSTOPPED: the API rejected the key(s) (authentication error). Nothing was "
                         "saved for this output. Check that OPENAI_API_KEY and ANTHROPIC_API_KEY are set "
                         "to valid keys in THIS shell (e.g. `echo ${#OPENAI_API_KEY} ${#ANTHROPIC_API_KEY}` "
                         "prints their lengths without showing them), then run the command again.\n"
                         f"First error: {' | '.join(errs)[:300]}")
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  judged {n}/{len(todo)}  elapsed {el:.0f}s  ETA ~{el / n * (len(todo) - n):.0f}s", flush=True)


def load_verdicts(path: Path, allow_stubs: bool = False) -> dict[str, dict]:
    """Verdict records merged per output: several lines may each carry one judge's verdict."""
    out: dict[str, dict] = {}
    stubs = 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if is_stub(rec) and not allow_stubs:
                stubs += 1
                continue
            cur = out.setdefault(rec["key"], {**rec, "verdicts": {}})
            for name, v in (rec.get("verdicts") or {}).items():
                old = cur["verdicts"].get(name)
                if old is None or "error" in old or "error" not in (v or {}):
                    cur["verdicts"][name] = v
    if stubs:
        print(f"[warning] ignored {stubs} placeholder verdicts from a --dry-run in {path.name}; "
              f"run `judge` (without --dry-run) to get real ones.")
    return out


# --------------------------------------------------------------------------
# Judging with Claude Code instead of the Anthropic API
# --------------------------------------------------------------------------

BATCH = 20


def export_claude(items: list[dict], problems: dict, refs: dict, out_dir: Path) -> None:
    """Write the exact production judge prompts so that Claude Code can act as the Claude judge."""
    ca, lc = load_judge()
    d = out_dir / "claude_tasks"
    d.mkdir(parents=True, exist_ok=True)
    (d / "system_prompt.txt").write_text(ca.JUDGE_SYSTEM, encoding="utf-8")
    (d / "answer_format.json").write_text(json.dumps(ca.JUDGE_SCHEMA, indent=2), encoding="utf-8")
    tasks = []
    for it in items:
        problem = problems[(it["ptype"], it["index"])]
        tasks.append({"key": item_key(it), "prompt": make_prompt(
            ca, lc, problem, candidate_text(lc, it), refs.get(it["index"]))})
    for n in range(0, len(tasks), BATCH):
        (d / f"batch_{n // BATCH + 1:02d}.json").write_text(
            json.dumps(tasks[n:n + BATCH], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(tasks)} judge prompts in {-(-len(tasks) // BATCH)} batches to {d}")


def import_claude(items: list[dict], out_dir: Path, verdict_path: Path, model_note: str) -> None:
    """Merge verdicts written by Claude Code (claude_verdicts/batch_NN.json) into the verdict file."""
    ca, _ = load_judge()
    d = out_dir / "claude_verdicts"
    got: dict[str, dict] = {}
    for f in sorted(d.glob("batch_*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            ok = (isinstance(r.get("equivalent"), bool) and isinstance(r.get("confidence"), (int, float))
                  and isinstance(r.get("analysis"), str) and isinstance(r.get("differences"), list))
            if not ok:
                sys.exit(f"{f.name}: malformed verdict for {r.get('key')}")
            got[r["key"]] = {"analysis": r["analysis"], "differences": r["differences"],
                             "equivalent": r["equivalent"],
                             "confidence": max(0.0, min(1.0, float(r["confidence"]))),
                             "via": model_note}
    keys = [item_key(it) for it in items]
    missing = [k for k in keys if k not in got]
    if missing:
        sys.exit(f"{len(missing)} outputs have no Claude verdict yet (first: {missing[:3]}).")
    with open(verdict_path, "a", encoding="utf-8") as fh:
        for k in keys:
            fh.write(json.dumps({"key": k, "verdicts": {ca.JUDGE_ANTHROPIC: got[k]}}, ensure_ascii=False) + "\n")
    print(f"imported {len(keys)} Claude verdicts into {verdict_path}")


# --------------------------------------------------------------------------
# Optional: produce the output files by calling the two models (rarely wanted)
# --------------------------------------------------------------------------

def generate_outputs(problems: dict, force: bool) -> None:
    _, lc = load_judge()
    prompt_head = ("Formalize this natural language problem into Lean 4 language. Only create the prompt, "
                   "and use 'sorry' as the proof. Your response should only include the final formalized "
                   "Lean 4 statement.\n")
    clients = lc.Clients()
    order = [("rigorous", i) for i in range(1, 51)] + [("nonrigorous", i) for i in range(1, 51)]
    for model, path in (("gpt", MANUAL_DIR / "gpt_output.txt"), ("claude", MANUAL_DIR / "claude_output.txt")):
        if path.exists() and not force:
            print(f"{path} exists; not overwriting (use --force). Outputs you already labelled must not change.")
            continue
        chunks = []
        for ptype, i in order:
            message = prompt_head + problems[(ptype, i)] + "\n"
            ans = clients.openai_text(message, model=lc.OPENAI_MODEL) if model == "gpt" else \
                clients.anthropic_text(message, model=lc.ANTHROPIC_MODEL)
            chunks.append(f"{message}\n\n{ans}\n--------------------\n")
            print(f"  {model} {ptype} {i} done", flush=True)
        path.write_text("".join(chunks), encoding="utf-8")
        print(f"wrote {path}")
    print("NOTE: freshly generated outputs differ from the ones labelled earlier; label them again.")


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def vote(rec: dict, judge: str):
    v = (rec.get("verdicts") or {}).get(judge) or {}
    if not v or "error" in v:
        return None
    return bool(v.get("equivalent"))


def conf(rec: dict, judge: str):
    try:
        return max(0.0, min(1.0, float(((rec.get("verdicts") or {}).get(judge) or {}).get("confidence"))))
    except (TypeError, ValueError):
        return None


def rater_stats(human_correct: list[bool], pred_correct: list, label: str, add, undecided_note: str = "") -> dict:
    """Agreement statistics for one rater against the human labels.
    pred_correct entries: True / False / None (None = no decision)."""
    decided = [(h, p) for h, p in zip(human_correct, pred_correct) if p is not None]
    n_undec = len(pred_correct) - len(decided)
    hs = [h for h, _ in decided]
    ps = [p for _, p in decided]
    n = len(decided)
    agree = sum(1 for h, p in decided if h == p)
    tp = sum(1 for h, p in decided if (not h) and (not p))      # human incorrect, judge incorrect
    fn = sum(1 for h, p in decided if (not h) and p)            # human incorrect, judge says correct
    fp = sum(1 for h, p in decided if h and (not p))            # human correct, judge says incorrect
    tn = sum(1 for h, p in decided if h and p)
    kappa = cohens_kappa(hs, ps) if n else float("nan")
    lo, hi = bootstrap_kappa_ci(hs, ps) if n else (float("nan"), float("nan"))
    add(f"{label}   (n decided = {n}" + (f", undecided = {n_undec}{undecided_note}" if n_undec else "") + ")")
    add(f"  agreement with human          : {fmt_pct(agree, n)}")
    add(f"  Cohen's kappa                 : {kappa:.3f}  (95% bootstrap CI {lo:.3f} to {hi:.3f})")
    add(f"  confusion (rows = human, cols = judge):")
    add(f"                     judge: correct   judge: incorrect")
    add(f"    human correct         {tn:>8}          {fp:>8}")
    add(f"    human incorrect       {fn:>8}          {tp:>8}")
    add(f"  error detection (positive = output is incorrect):")
    add(f"    sensitivity (human-incorrect caught) : {fmt_pct(tp, tp + fn)}")
    add(f"    specificity (human-correct passed)   : {fmt_pct(tn, tn + fp)}")
    add(f"    precision (judge-flagged truly wrong): {fmt_pct(tp, tp + fp)}")
    return {"n": n, "undecided": n_undec, "agree": agree, "kappa": kappa, "kappa_ci": [lo, hi],
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def analyze(items: list[dict], labels: dict, verdicts: dict, threshold: float, out_dir: Path,
            label_warnings: list[str], n_boot_unused: int = 0) -> None:
    ca, _ = load_judge()
    n_err = sum(1 for r in verdicts.values() if any("error" in (v or {}) for v in r.get("verdicts", {}).values()))
    if verdicts and n_err > 0.2 * len(verdicts):
        sys.exit(f"{n_err} of {len(verdicts)} saved verdicts contain API errors, so no report was written. "
                 f"Delete results/judge_vs_human/manual_judge_verdicts.jsonl and run `judge` again "
                 f"(outputs with errors are re-judged automatically).")
    rows = []
    for it in items:
        k = item_key(it)
        if k in labels and k in verdicts:
            rec = verdicts[k]
            status, reason = ca.decide(rec["verdicts"], threshold)
            rows.append({"key": k, "model": it["model"], "ptype": it["ptype"], "problem": it["index"],
                         "human_correct": labels[k]["correct"], "note": labels[k]["note"],
                         "rec": rec, "status": status, "reason": reason,
                         "claude": vote(rec, JUDGE_NAMES[0]), "gpt": vote(rec, JUDGE_NAMES[1])})
    L: list[str] = []
    add = L.append
    summary: dict = {}
    add("DO THE LLM JUDGES JUDGE LIKE THE HUMAN AUTHOR?  (manual study, 50 problems x 2 wordings x 2 models)")
    add("=" * 96)
    add(f"generated : {datetime.now().isoformat(timespec='seconds')}")
    add(f"judges    : claude-opus-5 and gpt-5.6-sol, production prompt and decision rule, threshold {threshold:.2f}")
    vias = sorted({(r["rec"]["verdicts"].get(ca.JUDGE_ANTHROPIC) or {}).get("via") for r in rows} - {None})
    if vias:
        add(f"            NOTE: the Claude judge's verdicts were produced inside Claude Code ({', '.join(vias)}), "
            f"not through the Anthropic API.")
    refs_used = sum(1 for r in rows if r["rec"].get("used_reference"))
    add(f"reference statements shown to the judges: {refs_used} of {len(rows)} outputs"
        f"{'' if refs_used else '  (judged WITHOUT a reference; the production run used one)'}")
    add(f"compared  : {len(rows)} outputs that have both a human label and judge verdicts")
    for w in label_warnings:
        add(f"[label warning] {w}")
    add("")
    if not rows:
        add("Nothing to compare yet: need human_labels.csv and judged outputs.")
        (out_dir / "manual_judge_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return

    # sanity check against the paper
    add("Sanity check: the human labels versus the numbers reported in the paper")
    add("-" * 96)
    for (m, t), expected in PAPER_COUNTS.items():
        sub = [r for r in rows if r["model"] == m and r["ptype"] == t]
        if sub:
            got = sum(1 for r in sub if r["human_correct"])
            flag = "" if (got == expected and len(sub) == 50) else "   <-- differs from the paper"
            add(f"  {MODELS[m]:<14}{t:<12} human-correct {got}/{len(sub)}   (paper: {expected}/50){flag}")
    add("")

    human = [r["human_correct"] for r in rows]
    add("1. AGREEMENT WITH THE HUMAN LABELS")
    add("=" * 96)
    add("Each rater is compared with the author's labels. 'Correct' = the formalization states the same")
    add("mathematics as the paraphrase. The two LLM judges are scored individually and as the production")
    add("rule that combines them (judges must agree; at least one must reach the confidence threshold;")
    add("otherwise the output is UNDECIDED and would have needed a human, or been pruned).")
    add("")
    summary["raters"] = {}
    for label, preds in (("CLAUDE OPUS 5 as judge", [r["claude"] for r in rows]),
                         ("GPT 5.6 SOL as judge", [r["gpt"] for r in rows]),
                         ("COMBINED production rule", [True if r["status"] == "EQUIVALENT" else
                                                       False if r["status"] == "NOT_EQUIVALENT" else None
                                                       for r in rows])):
        summary["raters"][label] = rater_stats(human, preds, label, add)
        add("")
    comb = [True if r["status"] == "EQUIVALENT" else False if r["status"] == "NOT_EQUIVALENT" else None
            for r in rows]
    n_und = sum(1 for p in comb if p is None)
    if n_und:
        add(f"Undecided outputs under the production rule: {n_und}. How the combined rule fares if they are")
        add("counted instead of dropped:")
        for name, fill in (("counted as 'incorrect' (sent to a human)", False), ("counted as 'correct'", True)):
            preds = [fill if p is None else p for p in comb]
            summary["raters"][f"COMBINED, undecided {name}"] = rater_stats(
                human, preds, f"COMBINED, undecided {name}", add)
            add("")

    # per model / wording
    add("2. AGREEMENT BY MODEL AND WORDING (combined rule; decided outputs only)")
    add("=" * 96)
    for m in MODELS:
        for t in ("rigorous", "nonrigorous", "both"):
            sub = [r for r in rows if r["model"] == m and (t == "both" or r["ptype"] == t)
                   and r["status"] != "UNDECIDED"]
            if sub:
                agree = sum(1 for r in sub if (r["status"] == "EQUIVALENT") == r["human_correct"])
                add(f"  {MODELS[m]:<14}{t:<12} agreement {fmt_pct(agree, len(sub))}")
    add("")

    # confidence
    add("3. DO THE JUDGES KNOW WHEN THEY ARE WRONG?  (confidence vs agreement with the human)")
    add("=" * 96)
    for name, key in (("Claude judge", JUDGE_NAMES[0]), ("GPT judge", JUDGE_NAMES[1])):
        ag, dis, brier = [], [], []
        for r in rows:
            v = vote(r["rec"], key)
            c = conf(r["rec"], key)
            if v is None or c is None:
                continue
            (ag if v == r["human_correct"] else dis).append(c)
            p_correct = c if v else 1 - c
            brier.append((p_correct - (1.0 if r["human_correct"] else 0.0)) ** 2)
        add(f"  {name:<13} mean confidence when it agrees with the human: {mean(ag):.3f} (n={len(ag)});"
            f" when it disagrees: {mean(dis) if dis else float('nan'):.3f} (n={len(dis)});"
            f" Brier score {mean(brier):.3f} (0 = perfect)")
    add("")

    # wording flips
    add("4. WORDING-INDUCED FLIPS: human vs judge (same model, same problem, correct on one wording only)")
    add("=" * 96)
    by: dict = {}
    for r in rows:
        by.setdefault((r["model"], r["problem"]), {})[r["ptype"]] = r
    both = h_only = j_only = neither = 0
    detail = []
    for (m, p), d in sorted(by.items()):
        if len(d) < 2 or d["rigorous"]["status"] == "UNDECIDED" or d["nonrigorous"]["status"] == "UNDECIDED":
            continue
        hf = d["rigorous"]["human_correct"] != d["nonrigorous"]["human_correct"]
        jf = d["rigorous"]["status"] != d["nonrigorous"]["status"]
        if hf and jf:
            both += 1
        elif hf:
            h_only += 1
        elif jf:
            j_only += 1
        else:
            neither += 1
        if hf or jf:
            detail.append(f"    {MODELS[m]} problem {p}: human flip={hf}, judge flip={jf}")
    add(f"  pairs compared (both wordings decided): {both + h_only + j_only + neither}")
    add(f"  flip according to both human and judges: {both};  human only: {h_only};  judges only: {j_only};  neither: {neither}")
    add(f"  McNemar exact p (judges flag flips the human does not, or vice versa) = {fmt_p(mcnemar_exact_p(h_only, j_only))}")
    L.extend(detail)
    add("")

    # disagreement list
    add("5. EVERY DISAGREEMENT BETWEEN THE HUMAN AND AT LEAST ONE JUDGE (for you to adjudicate)")
    add("=" * 96)
    add("For each: who is right?  Entries where the human said 'incorrect' and the judges said 'correct'")
    add("are potential judge misses; the reverse are potential judge false alarms OR human slips.")
    shown = 0
    for r in rows:
        votes = {"claude": r["claude"], "gpt": r["gpt"]}
        comb_ok = (r["status"] == "EQUIVALENT") if r["status"] != "UNDECIDED" else None
        if any(v is not None and v != r["human_correct"] for v in votes.values()) or \
                (comb_ok is None):
            shown += 1
            add("")
            add(f"[{r['key']}]  human: {'CORRECT' if r['human_correct'] else 'INCORRECT'}"
                f"   combined judge: {r['status']}   ({r['reason']})")
            if r["note"]:
                add(f"  human note: {r['note']}")
            add(f"  paraphrase: {' '.join(r['rec']['paraphrase'].split())[:380]}")
            add(f"  output    : {' '.join(r['rec']['candidate'].split())[:420]}")
            for jn, jk in (("Claude judge", JUDGE_NAMES[0]), ("GPT judge", JUDGE_NAMES[1])):
                v = (r["rec"].get("verdicts") or {}).get(jk) or {}
                if "error" in v:
                    add(f"  {jn}: ERROR {v['error'][:100]}")
                    continue
                diffs = "; ".join(" ".join(str(x).split())[:160] for x in (v.get("differences") or [])[:3])
                add(f"  {jn}: {'equivalent' if v.get('equivalent') else 'NOT equivalent'} "
                    f"(conf {conf(r['rec'], jk):.2f})" + (f" -- {diffs}" if diffs else ""))
    if not shown:
        add("  (none: the judges agree with every human label)")
    summary["n_disagreement_entries"] = shown
    add("")

    # paraphrase side: free, from the calibration file the pipeline already produced
    cal_path = HERE.parent / "Extension" / "dataset" / "calibration.jsonl"
    if cal_path.exists():
        cal = [json.loads(l) for l in cal_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        add("6. PARAPHRASE SIDE (already computed by the pipeline's --calibrate run; no new calls)")
        add("=" * 96)
        add(f"The same judges were asked to verify your {len(cal)} hand-written paraphrase pairs.")
        add("You wrote and checked those pairs, so each claim should come out true.")
        claims = [("rigorous_equivalent", "rigorous paraphrase equivalent to the original"),
                  ("nonrigorous_equivalent", "non-rigorous paraphrase equivalent to the original"),
                  ("paraphrases_mutually_equivalent", "the two paraphrases equivalent to each other"),
                  ("rigor_contrast_ok", "genuine rigorous / non-rigorous contrast")]
        for jn in ("claude_opus_5", "gpt_5_6_sol"):
            for key, title in claims:
                vs = [(c["verdicts"].get(jn) or {}).get(key) for c in cal]
                vs = [v for v in vs if v is not None]
                add(f"  {jn:<14}{title:<56}{fmt_pct(sum(1 for v in vs if v), len(vs))}")
        rejected = [c for c in cal if c.get("objections")]
        add(f"  pairs with at least one judge objection: {len(rejected)} of {len(cal)}")
        for c in rejected[:10]:
            add(f"    #{c['index']}: {' '.join(c['nonrigorous'].split())[:90]}")
            for o in c["objections"][:2]:
                add(f"       - {' '.join(str(o).split())[:150]}")
        add("")

    add("Caveats")
    add("-" * 96)
    add("* Only ~12 of the 200 outputs are human-incorrect (95/100 and 93/100 correct), so sensitivity,")
    add("  precision and kappa have wide intervals; read the CIs, and the individual cases in section 5.")
    add("* The human author is a single rater with no second annotator, so 'agreement with the human' is")
    add("  agreement with one person's judgement, not with ground truth. Disagreements may be human slips.")
    add("* If no reference statement was shown, the judges worked from the problem text alone, unlike in the")
    add("  production run.")
    report = "\n".join(L) + "\n"
    (out_dir / "manual_judge_report.txt").write_text(report, encoding="utf-8")
    (out_dir / "manual_judge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                                 default=str), encoding="utf-8")
    print(report)
    print(f"Wrote {out_dir / 'manual_judge_report.txt'}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["template", "generate", "judge", "analyze", "all", "export-claude", "import-claude"])
    ap.add_argument("--manual-gpt", type=Path, default=None)
    ap.add_argument("--manual-claude", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=MANUAL_DIR / "human_labels.csv")
    ap.add_argument("--incorrect-only", action="store_true",
                    help="the labels file lists ONLY the outputs you judged incorrect; all others are taken as correct")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "judge_vs_human")
    ap.add_argument("--threshold", type=float, default=0.80, help="production confidence threshold")
    ap.add_argument("--effort", default="medium", help="reasoning effort for the judges (production default: medium)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="stub judges, no API calls")
    ap.add_argument("--only", choices=["gpt", "claude"], default=None,
                    help="(judge) run just one of the two judges, e.g. when only one API key is available")
    ap.add_argument("--claude-note", default="claude_code_subagent",
                    help="(import-claude) text recorded as the source of the imported Claude verdicts")
    ap.add_argument("--force", action="store_true", help="(generate) overwrite existing output files")
    args = ap.parse_args()

    problems = load_problems()
    if args.command == "template":
        write_template(MANUAL_DIR / "human_labels_template.csv")
        return
    if args.command == "generate":
        generate_outputs(problems, args.force)
        return

    items = load_outputs(args.manual_gpt, args.manual_claude)
    if not items:
        sys.exit("No manual-study outputs found (gpt_output.txt / claude_output.txt).")
    if args.dry_run:                       # never mix stub output with real results
        args.out_dir = args.out_dir / "dryrun"
        print(f"[dry run] stub verdicts only; everything goes to {args.out_dir} and means nothing")
    verdict_path = args.out_dir / "manual_judge_verdicts.jsonl"
    if args.command == "export-claude":
        export_claude(items, problems, load_references(), args.out_dir)
        return
    if args.command == "import-claude":
        import_claude(items, args.out_dir, verdict_path, args.claude_note)
        return
    if args.command in ("judge", "all"):
        run_judges(items, problems, load_references(), verdict_path, args)
    if args.command in ("analyze", "all"):
        if not args.labels.exists():
            sys.exit(f"No labels file at {args.labels}. Run `template`, fill it in, save it as that path "
                     f"(or pass --labels).")
        labels, warnings = load_labels(args.labels, args.incorrect_only)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        analyze(items, labels, load_verdicts(verdict_path, args.dry_run), args.threshold, args.out_dir, warnings)


if __name__ == "__main__":
    main()
