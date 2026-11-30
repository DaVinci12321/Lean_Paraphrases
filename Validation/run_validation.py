#!/usr/bin/env python3
"""Validation of the Lean Paraphrases formalizations.

Two independent analyses, run together by `all` or one at a time:

  compile    do the formalizations compile in Lean 4 + Mathlib?
             -> results/compilation/compilation_report.txt   (+ .json / per-item .jsonl)

  structure  how much does rewording change the *structure* of the output?
             -> results/structure/structure_report.txt     (+ .json / per-pair .jsonl)

Nothing here calls an LLM API.  `structure` needs only Python; `compile` needs a
Lean + Mathlib project (see setup_lean_project.sh and README.md).

Examples
--------
  python run_validation.py check-env                 # is Lean/Mathlib set up?
  python run_validation.py compile --dry-run         # show what would be compiled
  python run_validation.py all --limit 20            # tiny pilot of both analyses
  python run_validation.py all                       # the full run
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))

from lp_data import EXT_DIR, MANUAL_DIR, MODELS, load_extension, load_manual  # noqa: E402


def default_jobs() -> int:
    try:
        ram_gb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (ValueError, OSError, AttributeError):
        ram_gb = 8
    return 1 if ram_gb <= 16 else max(1, min(4, (os.cpu_count() or 2) // 2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["check-env", "compile", "structure", "all"])
    p.add_argument("--study", choices=["automated", "manual", "both"], default="both",
                   help="which formalizations to analyse (default: both)")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N problems of each study (pilot runs)")
    p.add_argument("--ext-dir", type=Path, default=EXT_DIR, help="Extension/ directory")
    p.add_argument("--manual-gpt", type=Path, default=None,
                   help=f"saved stdout of Manual/leanparaphrasescode_gpt.py (default {MANUAL_DIR}/gpt_output.txt)")
    p.add_argument("--manual-claude", type=Path, default=None,
                   help=f"saved stdout of Manual/leanparaphrasescode_anthropic.py (default {MANUAL_DIR}/claude_output.txt)")
    p.add_argument("--out-dir", type=Path, default=HERE / "results")

    c = p.add_argument_group("compile options")
    c.add_argument("--lean-project", type=Path, default=HERE / "lean_env",
                   help="Lake project that has Mathlib (created by setup_lean_project.sh)")
    c.add_argument("--jobs", type=int, default=default_jobs(),
                   help="parallel Lean processes (each needs several GB of RAM with Mathlib loaded; "
                        "default 1 on machines with <= 16 GB)")
    c.add_argument("--batch-size", type=int, default=100,
                   help="statements per Lean file (1 = no batching; each file pays one Mathlib import)")
    c.add_argument("--confirm-failures", action="store_true",
                   help="re-run every failing statement alone as a cross-check (slow)")
    c.add_argument("--timeout", type=int, default=3600, help="seconds allowed per batch file")
    c.add_argument("--no-std-opens", action="store_true",
                   help="skip the retry of failures with `open BigOperators Real Nat Topology Rat`")
    c.add_argument("--check-no-autoimplicit", action="store_true",
                   help="also re-check everything with `set_option autoImplicit false`")
    c.add_argument("--fresh", action="store_true", help="ignore/delete the compile cache")
    c.add_argument("--dry-run", action="store_true", help="build the files but do not run Lean")

    s = p.add_argument_group("structure options")
    s.add_argument("--tree-edit", action="store_true",
                   help="also compute tree edit distance (needs `pip install zss`; slow)")
    s.add_argument("--bootstrap", type=int, default=5000, help="bootstrap resamples for CIs")
    s.add_argument("--permutations", type=int, default=10000, help="sign-flip permutations for p-values")
    return p


def load_items(args) -> list[dict]:
    items: list[dict] = []
    if args.study in ("automated", "both"):
        items += load_extension(args.ext_dir, models=args.models, limit=args.limit)
    if args.study in ("manual", "both"):
        items += [it for it in load_manual(args.manual_gpt, args.manual_claude, limit=args.limit)
                  if it["model"] in args.models]
    return items


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "check-env":
        from lean_compile import check_environment
        sys.exit(0 if check_environment(args.lean_project) else 1)

    items = load_items(args)
    if not items:
        sys.exit("No formalizations found. Check --ext-dir / the manual output files.")
    print(f"Loaded {len(items)} formalizations "
          f"({sum(i['study'] == 'automated' for i in items)} automated, "
          f"{sum(i['study'] == 'manual' for i in items)} manual).")

    if args.command in ("compile", "all"):
        from lean_compile import run_compile
        run_compile(items, args.out_dir / "compilation", args.lean_project, args.jobs, args.batch_size, args.timeout,
                    std_opens=not args.no_std_opens, no_autoimplicit=args.check_no_autoimplicit,
                    fresh=args.fresh, dry_run=args.dry_run, ext_dir=args.ext_dir,
                    confirm=args.confirm_failures)

    if args.command in ("structure", "all"):
        from structure import run_structure
        run_structure(items, args.out_dir / "structure", tree_edit=args.tree_edit, n_boot=args.bootstrap,
                      n_perm=args.permutations, ext_dir=args.ext_dir)


if __name__ == "__main__":
    main()
