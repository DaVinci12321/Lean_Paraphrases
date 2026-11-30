#!/usr/bin/env python3
"""Convert the author's annotated manual-study PDFs into the text files the
analysis scripts read.

Inputs (in Manual/annotated_pdfs/):
  NCMC Paper Dataset - GPT 5.6 Sol.pdf      table: [formalization of paraphrase 1 | of paraphrase 2 | | reference]
  NCMC Paper Dataset - Claude Opus 5.pdf    same layout
  NCMC Paper Dataset - NL+Formal Pairs.pdf  table: [paraphrase 1 | paraphrase 2 | reference]
In the model PDFs a cell's background colour is the author's judgement:
  green = judged CORRECT, red = judged INCORRECT (compilation was not checked).

Outputs (in Manual/):
  gpt_output.txt, claude_output.txt  the model outputs in the format printed by
                                     leanparaphrasescode_{gpt,anthropic}.py
  human_labels.csv                   model,ptype,problem,label,note  (200 rows)
  reference_formal.txt               50 lines, the known-good Lean statements
and a validation report on stdout (row counts, text cross-checks, label counts
against the numbers reported in the paper).

Needs PyMuPDF (pip install pymupdf).  Run:  python import_manual_pdfs.py
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:                                    # pragma: no cover
    sys.exit("This importer needs PyMuPDF:  pip install pymupdf")

HERE = Path(__file__).resolve().parent
MANUAL = HERE.parent / "Manual"
ROOT = MANUAL / "annotated_pdfs"   # the three annotated PDFs live here

PROMPT = ("Formalize this natural language problem into Lean 4 language. Only create the prompt, "
          "and use 'sorry' as the proof. Your response should only include the final formalized "
          "Lean 4 statement.")
DASHES = "--------------------"
PAPER_CORRECT = {("gpt", "rigorous"): 48, ("gpt", "nonrigorous"): 47,
                 ("claude", "rigorous"): 47, ("claude", "nonrigorous"): 46}


# --------------------------------------------------------------------------
# Table geometry
# --------------------------------------------------------------------------

def border_lines(page) -> tuple[list[float], list[float]]:
    """Merged y-positions of horizontal borders and x-positions of vertical borders."""
    ys, xs = [], []
    for dr in page.get_drawings():
        for it in dr["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 0.2 and abs(a.x - b.x) > 20:
                    ys.append((a.y + b.y) / 2)
                elif abs(a.x - b.x) < 0.2 and abs(a.y - b.y) > 5:
                    xs.append((a.x + b.x) / 2)
            elif it[0] == "re":
                r = it[1]
                if r.height < 2 and r.width > 20:
                    ys.append((r.y0 + r.y1) / 2)
                elif r.width < 2 and r.height > 5:
                    xs.append((r.x0 + r.x1) / 2)

    def merge(vals: list[float], gap: float = 1.5) -> list[float]:
        out: list[float] = []
        for v in sorted(vals):
            if out and v - out[-1][-1] < gap:
                out[-1].append(v)
            else:
                out.append([v])
        return [sum(g) / len(g) for g in out]

    return merge(ys), merge(xs)


def colored_rects(page) -> list[tuple[str, pymupdf.Rect]]:
    out = []
    for dr in page.get_drawings():
        f = dr.get("fill")
        if f == (0.0, 1.0, 0.0) or (f and f[1] > 0.8 and f[0] < 0.3 and f[2] < 0.3):
            out.append(("green", dr["rect"]))
        elif f and f[0] > 0.8 and f[1] < 0.3 and f[2] < 0.3:
            out.append(("red", dr["rect"]))
    return out


def lines_of(page) -> list[dict]:
    """Every text line with its bbox, text (leading indentation kept) and a sort key."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            text = "".join(s["text"] for s in ln["spans"])
            if text.strip():
                out.append({"bbox": pymupdf.Rect(ln["bbox"]), "text": text.rstrip(), "x0": ln["bbox"][0]})
    return out


def read_table(path: Path, n_cols_expected: int) -> list[dict]:
    """Rows of a 3/4-column table: [{'cells': [text,...], 'colors': [color|None,...]}]."""
    doc = pymupdf.open(path)
    rows = []
    for pn, page in enumerate(doc):
        ys, xs = border_lines(page)
        if len(xs) != n_cols_expected + 1:
            raise SystemExit(f"{path.name} page {pn + 1}: expected {n_cols_expected + 1} vertical borders, "
                             f"found {len(xs)} ({[round(x) for x in xs]})")
        colors = colored_rects(page)
        lns = lines_of(page)
        for top, bot in zip(ys, ys[1:]):
            if bot - top < 8:
                continue
            cells, cols = [], []
            for left, right in zip(xs, xs[1:]):
                cell_rect = pymupdf.Rect(left, top, right, bot)
                centre = ((left + right) / 2, (top + bot) / 2)
                inside = [l for l in lns
                          if left - 1 <= (l["bbox"].x0 + l["bbox"].x1) / 2 <= right + 1
                          and top - 1 <= (l["bbox"].y0 + l["bbox"].y1) / 2 <= bot + 1]
                inside.sort(key=lambda l: (round(l["bbox"].y0, 0), l["bbox"].x0))
                cells.append("\n".join(l["text"] for l in inside))
                hit = [(c, r) for c, r in colors if r.contains(pymupdf.Point(*centre))]
                hit.sort(key=lambda cr: cr[1].width * cr[1].height)
                cols.append(hit[0][0] if hit else None)
            if any(c.strip() for c in cells):
                rows.append({"cells": cells, "colors": cols, "page": pn + 1})
    # drop the header row(s)
    return [r for r in rows if not r["cells"][0].startswith("Paraphrase 1")]


def squash(text: str) -> str:
    """Whitespace-insensitive form for comparisons."""
    return re.sub(r"\s+", "", text)


def one_line(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="folder holding the three PDFs")
    ap.add_argument("--manual-dir", type=Path, default=MANUAL, help="where to write the text files")
    ap.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = ap.parse_args()

    pdfs = {"gpt": args.root / "NCMC Paper Dataset - GPT 5.6 Sol.pdf",
            "claude": args.root / "NCMC Paper Dataset - Claude Opus 5.pdf"}
    pairs_pdf = args.root / "NCMC Paper Dataset - NL+Formal Pairs.pdf"
    for p in list(pdfs.values()) + [pairs_pdf]:
        if not p.exists():
            sys.exit(f"missing {p}")

    problems = [l.strip() for l in (args.manual_dir / "leanparaphrasesdataset.txt").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    if len(problems) != 100:
        sys.exit(f"expected 100 lines in leanparaphrasesdataset.txt, found {len(problems)}")

    problems_ok = True
    report: list[str] = []

    # --- the NL + reference table --------------------------------------------------
    pair_rows = read_table(pairs_pdf, 4)
    report.append(f"NL+Formal Pairs PDF: {len(pair_rows)} rows (expected 50)")
    if len(pair_rows) != 50:
        problems_ok = False
    refs: list[str] = []
    mism = 0
    for i, row in enumerate(pair_rows[:50]):
        p1, p2, _gap, ref = row["cells"]
        refs.append(one_line(ref))
        if squash(p1) != squash(problems[i]) or squash(p2) != squash(problems[50 + i]):
            mism += 1
            report.append(f"  paraphrase text of row {i + 1} differs from leanparaphrasesdataset.txt")
    report.append(f"  paraphrase texts matching leanparaphrasesdataset.txt: {len(pair_rows[:50]) - mism}/{len(pair_rows[:50])}")
    if mism:
        problems_ok = False

    # --- the two model tables --------------------------------------------------------
    outputs: dict[str, list[tuple[str, str]]] = {}
    labels: list[dict] = []
    for model, path in pdfs.items():
        rows = read_table(path, 4)
        report.append(f"{path.name}: {len(rows)} rows (expected 50)")
        if len(rows) != 50:
            problems_ok = False
        outs = []
        ref_mismatch = 0
        unlabeled = 0
        for i, row in enumerate(rows[:50]):
            c1, c2, _gap, c4 = row["cells"]
            col1, col2, _g, _c = row["colors"]
            outs.append((c1.strip("\n"), c2.strip("\n")))
            if i < len(refs) and squash(c4) != squash(refs[i]):
                ref_mismatch += 1
            for ptype, color in (("rigorous", col1), ("nonrigorous", col2)):
                if color is None:
                    unlabeled += 1
                labels.append({"model": model, "ptype": ptype, "problem": i + 1,
                               "label": {"green": "correct", "red": "incorrect"}.get(color, ""),
                               "note": ""})
        outputs[model] = outs
        report.append(f"  reference column matches the NL+Formal Pairs PDF: {len(rows[:50]) - ref_mismatch}/{len(rows[:50])}")
        if ref_mismatch:
            problems_ok = False
        if unlabeled:
            report.append(f"  WARNING: {unlabeled} cells have neither a green nor a red background")
            problems_ok = False
        for ptype in ("rigorous", "nonrigorous"):
            sub = [l for l in labels if l["model"] == model and l["ptype"] == ptype]
            got = sum(1 for l in sub if l["label"] == "correct")
            exp = PAPER_CORRECT[(model, ptype)]
            flag = "" if got == exp else "   <-- DIFFERS from the paper"
            if got != exp:
                problems_ok = False
            report.append(f"  {model} {ptype}: green(correct) {got}/50, red(incorrect) "
                          f"{sum(1 for l in sub if l['label'] == 'incorrect')}/50   (paper: {exp}/50 correct){flag}")

    print("\n".join(report))
    if not problems_ok:
        print("\nValidation found problems (above); nothing was written. Fix them or re-run with --force "
              "after checking the PDFs.")
        if not args.force:
            sys.exit(1)

    # --- write files ---------------------------------------------------------------------
    args.manual_dir.mkdir(exist_ok=True)

    def guard(path: Path) -> bool:
        if path.exists() and not args.force:
            print(f"exists, not overwritten (use --force): {path}")
            return False
        return True

    for model, fname in (("gpt", "gpt_output.txt"), ("claude", "claude_output.txt")):
        path = args.manual_dir / fname
        if not guard(path):
            continue
        chunks = []
        for i in range(100):
            ptype_idx, k = (0, i) if i < 50 else (1, i - 50)
            answer = outputs[model][k][ptype_idx]
            chunks.append(f"{PROMPT}\n{problems[i]}\n\n\n{answer}\n{DASHES}\n")
        path.write_text("".join(chunks), encoding="utf-8")
        print(f"wrote {path}")

    path = args.manual_dir / "human_labels.csv"
    if guard(path):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write("# Author's own judgements of the manual study (from the annotated PDFs): green = correct, "
                     "red = incorrect.\n# Compilation was not checked when these were made.\n")
            w = csv.DictWriter(fh, fieldnames=["model", "ptype", "problem", "label", "note"])
            w.writeheader()
            w.writerows(labels)
        print(f"wrote {path}")

    path = args.manual_dir / "reference_formal.txt"
    if guard(path):
        path.write_text("\n".join(refs) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
