# Validation: compilation, structure, pruning and judge checks

Four analyses on top of the two studies in `Manual/` and `Extension/`:

| | question | output |
|---|---|---|
| **compile** | Do the models' Lean statements compile (Lean 4 + Mathlib), and how does that relate to being semantically correct? | `results/compilation/compilation_report.txt` |
| **structure** | Can "wording changes the *structure* of the output" be measured? | `results/structure/structure_report.txt` |
| **pruning** | Did dropping the 110 problems the judges disagreed on bias the results? | `results/pruning/pruning_report.txt` |
| **judge vs human** | Do the two LLM judges judge the manual study like the author did? | `results/judge_vs_human/manual_judge_report.txt` |

Every report also has a `.json` summary and a per-item `.jsonl` with the raw numbers.
Only `judge_vs_human.py judge` calls an LLM API (and `--dry-run` does not).

## Files

```
run_validation.py        entry point: compile + structure (check-env | compile | structure | all)
pruning_analysis.py      entry point: characterise the 110 pruned problems
judge_vs_human.py        entry point: LLM judges vs the author's manual labels
import_manual_pdfs.py    one-off: turns the annotated PDFs in Manual/annotated_pdfs/ into Manual/*.txt/csv
setup_lean_project.sh    one-time creation of a Lean + Mathlib project (./lean_env, git-ignored)
requirements.txt         pymupdf (PDF import) and zss (optional --tree-edit)
lib/
  lean_compile.py        builds Lean files, runs them in batches, classifies errors, writes the report
  structure.py           normalisation, distances, shape checks, statistics, writes the report
  lp_data.py             loads the formalizations, references, verdicts and human labels
  stats_utils.py         Wilson / bootstrap / McNemar / sign-flip helpers (stdlib only)
results/
  compilation/  structure/  pruning/  judge_vs_human/     one folder per analysis
```

## Setup (compile only; `structure` needs nothing)

```bash
./setup_lean_project.sh          # downloads Mathlib's toolchain + pre-built cache (several GB, once)
python run_validation.py check-env
```

`MATHLIB_REV=<tag-or-commit> ./setup_lean_project.sh` pins a Mathlib revision; the revision used
is written into the report, because statements written against another revision can fail on
renamed lemmas.

## Running

```bash
python run_validation.py all --limit 20      # small pilot of both analyses
python run_validation.py all                 # full run
python run_validation.py compile --dry-run   # show what would be compiled, run nothing
python run_validation.py structure           # structure analysis only (instant, no Lean)
```

Useful options: `--jobs N` (parallel Lean processes), `--batch-size N`, `--study automated|manual`,
`--models gpt claude`, `--check-no-autoimplicit`, `--confirm-failures`, `--tree-edit`, `--fresh` (ignore the compile cache).
Interrupted compile runs resume from `results/compilation/compile_cache.jsonl`.

## What is compiled, and with what header

Each statement is compiled exactly as the paper's judges saw it:

```lean
import Mathlib
<the model's own `open ...` / `set_option ...` lines>
<declaration ... := by sorry>
```

The `sorry` warning is expected; only Lean **errors** count as failure. Results are reported per tier:

* **as_written** (headline): nothing added beyond the model's own header. The models were never
  told to open namespaces, so e.g. an unqualified `pi` fails unless the model wrote `open Real`.
* **with_std_opens**: failures from the tier above are retried with
  `open BigOperators Real Nat Topology Rat`, the header most Lean-4 autoformalization benchmarks
  prepend. This separates "ill-formed statement" from "missing header".
* **no_autoimplicit** (optional): re-check with `set_option autoImplicit false`. Plain `lean`
  defaults to `autoImplicit true`, which silently turns an undeclared variable into a universally
  quantified one.

For speed, 100 statements are compiled per file (each in its own `namespace`, which also isolates
duplicate theorem names), because every `lean` process pays a full Mathlib import (minutes on an
8 GB machine; use `--jobs 1` there, which is the default). Lean recovers from a parse error at the
next command, so a bad statement does not affect its neighbours; statements that contain their own
`namespace`/`section`/`end` lines run alone. `--confirm-failures` re-runs every failing statement
alone as a cross-check (slow).
The report also gives pair-level results (both / only-rigorous / only-non-rigorous / neither,
exact McNemar test), a breakdown of error types, and how compilation relates to the dual-LLM
equivalence verdicts.

## The structure metric

Statements are first **normalised**: theorem name, comments, the proof, header lines, namespace
prefixes (`Real.sqrt` = `sqrt`), ASCII/Unicode spellings and the *names* of bound variables and
hypotheses (alpha-renaming) are erased. Two normalised statements are then compared with:

* **ned**: token edit distance / max length, in [0,1]; 0 = identical after normalisation.
  A pair with `ned > 0` is called *structurally different*. (An alpha-indexed variant, `v1, v2, ...`,
  is reported too.)
* **jaccard**: 1 − multiset-Jaccard similarity of the token bags (ignores order).
* **tree_ned** (`--tree-edit`): tree edit distance between bracket-structure trees.
* **8 shape checks**: number of hypotheses, kinds of hypotheses, number of variables, set of number
  systems used (ℝ/ℕ/ℤ/ℚ/ℂ; catches "assumed the numbers were naturals"), quantifier sequence,
  connectives, top-level form of the conclusion, numeric literals.

Analyses in the report:

* **A, paraphrase effect**: rigorous vs non-rigorous formalization, same model (both studies).
* **B, reference drift**: is the non-rigorous output farther from the original FormalMATH statement
  than the rigorous one? Paired difference, bootstrap CI, sign-flip permutation test.
* **C, model-choice control**: GPT vs Claude on the same paraphrase, to put A in context.
* **D, by correctness**: A split by the dual-LLM verdicts, testing the paper's claim that structure
  changes *even when both outputs are correct*.

All confidence intervals / p-values are seeded and reproducible.

## Manual study

`Manual/gpt_output.txt` and `Manual/claude_output.txt` hold the 100 formalizations per model that
were labelled by hand (`Manual/human_labels.csv`: green = correct, red = incorrect in the annotated
PDFs; compilation was not looked at when labelling). They were produced from the PDFs by
`import_manual_pdfs.py`, which also checks the label counts against the paper (95/100 and 93/100)
and writes `Manual/reference_formal.txt`. Both `compile` and `structure` include them by default
(`--study automated|manual|both`); the compilation report joins the compile result with the
human label. Pass `--manual-gpt` / `--manual-claude` to use other copies.

## Pruned problems (`pruning_analysis.py`)

Characterises the 110 problems dropped because the two LLM judges disagreed (no API calls):
composition vs the 890 kept (source, domain, lengths, formal-statement complexity, generation
effort; permutation tests), anatomy of the disagreements (which judge said what, confidences),
difficulty proxies on the models' outputs, and a sensitivity analysis of the headline numbers
(equivalence rates, wording-induced flips) if the 110 were included under different resolutions of
the disputes, with best/worst-case bounds. `--compile` additionally compiles the pruned outputs.

```bash
python pruning_analysis.py            # -> results/pruning/pruning_report.txt
python pruning_analysis.py --compile  # also Lean-checks the ~440 pruned outputs
```

## LLM judges vs the human labels (`judge_vs_human.py`)

Runs the production dual judge on the manual study's 200 formalizations and compares it with the
author's own labels: agreement, Cohen's kappa, error-detection sensitivity / specificity, confidence
calibration, wording-flip agreement, and every disagreement listed for adjudication. Needs
`Manual/gpt_output.txt`, `Manual/claude_output.txt` (the exact outputs that were labelled) and
`Manual/human_labels.csv`; optionally `Manual/reference_formal.txt` (all already in the repo).
**Run it yourself with your API keys** (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`); it costs roughly
$10-20. `--dry-run` writes stub verdicts into `results/judge_vs_human/dryrun/`, never into the
real results, and stub verdicts are ignored by `analyze`.

```bash
python judge_vs_human.py judge --dry-run     # stub judges, no API calls (check that it runs)
python judge_vs_human.py all                 # live judging (400 API calls) + report
python judge_vs_human.py analyze             # report only, from saved verdicts
```

## Caveats

* Compilation shows a statement is well-formed Lean, **not** that it means the same as the problem.
* Binder detection and alpha-renaming are token-level heuristics, not a Lean parser; the same
  procedure is applied to both members of every pair, so this adds noise rather than bias.
* Edit distance counts every difference equally (`a ≥ b` vs `b ≤ a` differ); the shape checks and
  split D help separate cosmetic from substantive change.
* Results depend on the Mathlib revision and the Lean version recorded in the report.
