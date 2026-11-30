"""Check which formalizations actually compile in Lean 4 + Mathlib.

How a file is built
-------------------
Every item becomes

    import Mathlib
    <the model's own `open ...` / `set_option ...` lines>
    <the declaration, ending in `:= by sorry`>

which is the same text the paper's judges were shown.  A `sorry` warning is
expected and counts as success; only Lean *errors* count as failure.

Tiers (each one is reported separately)
---------------------------------------
as_written   The headline number.  Only `import Mathlib` plus whatever `open`
             lines the model itself wrote.  The models were never told to add
             namespaces, so a statement that needs `open Real` to resolve `pi`
             and did not write it fails here.
std_opens    The statements that failed `as_written` are retried with the
             namespaces most Lean-4 autoformalization benchmarks prepend:
             `open BigOperators Real Nat Topology Rat`.  This separates "the
             statement is ill-formed" from "the statement just needed a header".
             (Opening Nat *and* Real can itself cause ambiguity errors, which is
             why this tier is only a retry and never replaces `as_written`.)
no_autoimplicit (optional, --check-no-autoimplicit)
             Re-checks everything with `set_option autoImplicit false`.  Plain
             `lean` defaults to autoImplicit = true, which silently turns a
             misspelled or undeclared variable into a universally quantified
             one; this tier shows how many statements rely on that.

Speed
-----
Importing Mathlib costs seconds to minutes per `lean` process (minutes on a
machine with little RAM), so items are compiled in batches (default 100 per
file), each wrapped in its own `namespace`, which also isolates duplicate theorem
names and scoped `open`s.  Lean recovers from a parse error at the next command,
so one bad statement does not break its neighbours.  Statements whose own text
contains `namespace`/`section`/`end` lines would unbalance that wrapper and are
compiled alone.  `--confirm-failures` additionally re-runs every failing
statement alone (slow, one Mathlib import each) as a cross-check.
Results are cached on disk (keyed by file content), so an interrupted run
resumes where it stopped.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import re
import subprocess
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from lp_data import MODELS, item_key, load_evaluation, load_human_labels
from stats_utils import fmt_p, fmt_pct, mcnemar_exact_p

STD_OPENS = "open BigOperators Real Nat Topology Rat"

TIERS = {
    # name: (extra global `open` line, set autoImplicit false?)
    "as_written": (None, False),
    "std_opens": (STD_OPENS, False),
    "no_autoimplicit": (None, True),
}

MSG_RE = re.compile(r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+): (?P<sev>error|warning|info)"
                    r"(?:\((?P<code>[^)]*)\))?:?\s*(?P<msg>.*)$")

# Items whose own text opens/closes namespaces or sections cannot safely share a
# file with other items (they would unbalance the wrapper), so they run alone.
ISOLATE_RE = re.compile(r"(?m)^\s*(namespace|section|end|noncomputable\s+section)\b")


class LeanEnvError(RuntimeError):
    """The Lean/Mathlib environment itself is broken (not a bad statement)."""


# --------------------------------------------------------------------------
# Building files
# --------------------------------------------------------------------------

def item_body(it: dict) -> str:
    """Header lines (minus imports) + declaration, as one string."""
    parts = list(it.get("preamble") or [])
    stmt = (it.get("statement") or "").strip()
    if stmt:
        parts.append(stmt)
    return "\n".join(parts).strip()


def _prefix(tier: str) -> list[str]:
    extra_open, no_auto = TIERS[tier]
    lines = []
    if no_auto:
        lines.append("set_option autoImplicit false")
    if extra_open:
        lines.append(extra_open)
    return lines


def build_single(body: str, tier: str) -> str:
    return "\n".join(["import Mathlib"] + _prefix(tier) + [body]) + "\n"


def build_batch(bodies: list[str], tier: str) -> tuple[str, list[tuple[int, int]]]:
    """One file holding many items.  Returns (text, [(first_line, last_line)])
    with 1-based line numbers of each item's block, for attributing errors."""
    lines = ["import Mathlib"] + _prefix(tier)
    ranges = []
    for k, body in enumerate(bodies):
        lines.append(f"namespace LPItem{k}")
        start = len(lines) + 1
        lines.extend(body.split("\n"))
        end = len(lines)
        lines.append(f"end LPItem{k}")
        # the `end` line belongs to the item as well (an unclosed `section`
        # in the body is reported there)
        ranges.append((start, end + 1))
    return "\n".join(lines) + "\n", ranges


# --------------------------------------------------------------------------
# Running Lean
# --------------------------------------------------------------------------

def parse_messages(output: str) -> list[dict]:
    msgs: list[dict] = []
    for line in output.splitlines():
        m = MSG_RE.match(line)
        if m:
            msgs.append({"line": int(m["line"]), "sev": m["sev"], "code": m["code"] or "",
                         "msg": m["msg"].strip()})
        elif msgs and line.strip():
            msgs[-1]["msg"] += "\n" + line
    return msgs


def run_lean(path: Path, project: Path, timeout: int) -> tuple[str, bool, int]:
    """Compile one file inside the Mathlib project.
    Returns (combined output, timed_out, return code)."""
    try:
        proc = subprocess.run(["lake", "env", "lean", str(path)], cwd=str(project),
                              capture_output=True, text=True, timeout=timeout)
        return (proc.stdout or "") + (proc.stderr or ""), False, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"")
        out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        return out, True, -1


ERROR_CLASSES = [
    # order matters: first match wins
    ("outdated_syntax_in", re.compile(r"unexpected token 'in'", re.I)),   # `∑ x in s` was removed from recent Mathlib
    ("function_expected", re.compile(r"function expected|too many arguments|invalid field", re.I)),
    ("parse_error", re.compile(r"unexpected token|unterminated|unknown command|invalid \S*syntax|expected ['\"]", re.I)),
    ("unknown_identifier", re.compile(r"unknown (identifier|constant|namespace)|unknown universe|unknown attribute", re.I)),
    ("typeclass_synthesis", re.compile(r"failed to synthesize", re.I)),
    ("type_mismatch", re.compile(r"type mismatch|application type mismatch|has type|numerals are polymorphic", re.I)),
    ("ambiguous", re.compile(r"ambiguous|overloaded", re.I)),
    ("unresolved_placeholder", re.compile(r"don't know how to synthesize|typeclass instance problem is stuck|metavariable", re.I)),
    ("duplicate_declaration", re.compile(r"already been declared", re.I)),
    ("timeout_or_resource", re.compile(r"maximum recursion|deterministic.*timeout|maxHeartbeats", re.I)),
]


def classify_error(msg: str) -> str:
    for name, rx in ERROR_CLASSES:
        if rx.search(msg):
            return name
    return "other"


def _result(key: str, tier: str, passed: bool, status: str, errors: list[dict],
            mode: str, seconds: float) -> dict:
    first = " ".join(errors[0]["msg"].split())[:300] if errors else ""
    return {"key": key, "tier": tier, "passed": passed, "status": status,
            "n_errors": len(errors), "first_error": first,
            "error_class": classify_error(errors[0]["msg"]) if errors else "",
            "mode": mode, "seconds": round(seconds, 2)}


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------

class Cache:
    """Append-only jsonl cache keyed by sha1(tier + file content)."""

    def __init__(self, path: Path, fresh: bool = False):
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict] = {}
        if fresh and path.exists():
            path.unlink()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["ckey"]] = rec

    @staticmethod
    def ckey(tier: str, body: str) -> str:
        return hashlib.sha1(f"{tier}\n{body}".encode("utf-8")).hexdigest()

    def get(self, tier: str, body: str):
        return self.data.get(self.ckey(tier, body))

    def put(self, tier: str, body: str, rec: dict):
        ck = self.ckey(tier, body)
        rec = dict(rec, ckey=ck)
        with self.lock:
            self.data[ck] = rec
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Compiling a set of items under one tier
# --------------------------------------------------------------------------

def _compile_single(body: str, tier: str, project: Path, work: Path, timeout: int,
                    tag: str) -> dict:
    path = work / f"single_{tag}.lean"
    path.write_text(build_single(body, tier), encoding="utf-8")
    t0 = time.time()
    out, timed_out, rc = run_lean(path, project, timeout)
    secs = time.time() - t0
    try:
        path.unlink()
    except OSError:
        pass
    if timed_out:
        return _result("", tier, False, "timeout", [], "single", secs)
    msgs = parse_messages(out)
    errors = [m for m in msgs if m["sev"] == "error"]
    header_len = len(_prefix(tier)) + 1
    # An error on the import/header lines, or a non-zero exit with no Lean
    # error message at all, means the environment is broken, not the statement.
    if any(m["line"] <= header_len for m in errors):
        raise LeanEnvError(errors[0]["msg"])
    if rc != 0 and not errors:
        raise LeanEnvError(f"lean exited with code {rc} and no error message: {out.strip()[:300]}")
    return _result("", tier, not errors, "ok" if not errors else "error", errors, "single", secs)


def _compile_batch(batch: list[tuple[str, str]], tier: str, project: Path, work: Path,
                   timeout: int, single_timeout: int, tag: str, confirm: bool = False,
                   isolated: bool = False) -> dict[str, dict]:
    """batch = [(key, body)], returns {key: result}.

    isolated: skip batching, compile each item in its own file.
    confirm : re-run every item that failed inside the batch alone and record
              that stand-alone result instead (slow: one Mathlib import each).
    """
    if isolated:
        out_ = {}
        for key, body in batch:
            rec = _compile_single(body, tier, project, work, single_timeout,
                                  f"{tag}_{hashlib.sha1(key.encode()).hexdigest()[:8]}")
            rec["key"] = key
            out_[key] = rec
        return out_
    bodies = [b for _k, b in batch]
    text, ranges = build_batch(bodies, tier)
    path = work / f"batch_{tag}.lean"
    path.write_text(text, encoding="utf-8")
    t0 = time.time()
    out, timed_out, rc = run_lean(path, project, timeout)
    secs = time.time() - t0
    try:
        path.unlink()
    except OSError:
        pass

    results: dict[str, dict] = {}
    redo: list[tuple[str, str]] = []
    if timed_out:
        redo = list(batch)       # something in the batch hung: isolate each item
    else:
        msgs = parse_messages(out)
        errs = [m for m in msgs if m["sev"] == "error"]
        header_len = len(_prefix(tier)) + 1
        if any(m["line"] <= header_len for m in errs):
            raise LeanEnvError(errs[0]["msg"])
        if rc != 0 and not errs:
            raise LeanEnvError(f"lean exited with code {rc} and no error message: {out.strip()[:300]}")
        per_item: dict[int, list[dict]] = defaultdict(list)
        for m in errs:
            for k, (a, b) in enumerate(ranges):
                if a <= m["line"] <= b:
                    per_item[k].append(m)
                    break
        for k, (key, body) in enumerate(batch):
            if per_item.get(k):
                if confirm:
                    redo.append((key, body))  # confirm failures stand-alone
                else:
                    results[key] = _result(key, tier, False, "error", per_item[k], "batch",
                                           secs / len(batch))
            else:
                results[key] = _result(key, tier, True, "ok", [], "batch", secs / len(batch))
    for key, body in redo:
        rec = _compile_single(body, tier, project, work, single_timeout,
                              f"{tag}_{hashlib.sha1(key.encode()).hexdigest()[:8]}")
        rec["key"] = key
        results[key] = rec
    return results


def compile_items(items: list[dict], tier: str, project: Path, work: Path, cache: Cache,
                  jobs: int, batch_size: int, timeout: int, single_timeout: int,
                  label: str = "", confirm: bool = False) -> dict[str, dict]:
    """Compile every item under `tier`.  Returns {item_key: result}."""
    results: dict[str, dict] = {}
    todo: list[tuple[str, str]] = []
    for it in items:
        key, body = item_key(it), item_body(it)
        if not (it.get("statement") or "").strip():
            results[key] = _result(key, tier, False, "empty", [], "none", 0.0)
            continue
        hit = cache.get(tier, body)
        if hit:
            results[key] = dict(hit, key=key)
        else:
            todo.append((key, body))
    print(f"[compile:{tier}{label}] {len(items)} items, {len(items) - len(todo)} cached/empty, "
          f"{len(todo)} to run (batch={batch_size}, jobs={jobs})", flush=True)
    if not todo:
        return results

    # identical bodies compile identically: dedupe
    by_body: dict[str, list[str]] = defaultdict(list)
    for key, body in todo:
        by_body[body].append(key)
    unique = [(keys[0], body) for body, keys in by_body.items()]
    isolated = [u for u in unique if ISOLATE_RE.search(u[1])]
    regular = [u for u in unique if not ISOLATE_RE.search(u[1])]
    batches = [(regular[i:i + batch_size], False) for i in range(0, len(regular), batch_size)]
    batches += [([u], True) for u in isolated]
    if isolated:
        print(f"  ({len(isolated)} statements contain namespace/section/end lines and run alone)",
              flush=True)

    done = 0
    t_start = time.time()

    def fmt_dur(sec: float) -> str:
        sec = int(sec)
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"

    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(_compile_batch, b, tier, project, work, timeout, single_timeout,
                            f"{tier}_{n}", confirm, iso): b
                for n, (b, iso) in enumerate(batches)}
        pending = set(futs)
        while pending:
            finished, pending = cf.wait(pending, timeout=60, return_when=cf.FIRST_COMPLETED)
            for fut in finished:
                res = fut.result()           # LeanEnvError propagates and aborts the run
                for key, body in futs[fut]:
                    rec = res[key]
                    cache.put(tier, body, rec)
                    for other in by_body[body]:
                        results[other] = dict(rec, key=other)
                done += len(futs[fut])
            el = time.time() - t_start
            if done:
                eta = f"ETA ~{fmt_dur(el / done * (len(unique) - done))}"
            else:
                eta = "ETA unknown until the first batch finishes"
            print(f"  [{time.strftime('%H:%M:%S')}] {tier}{label}: {done}/{len(unique)} unique statements "
                  f"done | elapsed {fmt_dur(el)} | {eta}", flush=True)
    return results


# --------------------------------------------------------------------------
# Environment info / check
# --------------------------------------------------------------------------

def environment_info(project: Path) -> dict:
    info = {"project": project.name}   # folder name only: no local paths in reports
    try:
        info["lean"] = subprocess.run(["lake", "env", "lean", "--version"], cwd=str(project),
                                      capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception as exc:                      # noqa: BLE001
        info["lean"] = f"unavailable ({exc})"
    manifest = project / "lake-manifest.json"
    if manifest.exists():
        try:
            for pkg in json.loads(manifest.read_text()).get("packages", []):
                if pkg.get("name") == "mathlib":
                    info["mathlib_rev"] = pkg.get("rev")
        except Exception:                          # noqa: BLE001
            pass
    return info


def check_environment(project: Path) -> bool:
    """Compile a tiny file that imports Mathlib, to make sure the setup works."""
    if not project.exists():
        print(f"Lean project not found at {project}.\n"
              f"Run ./setup_lean_project.sh first (see README).")
        return False
    work = project / "_envcheck.lean"
    work.write_text("import Mathlib\nexample : (2 : ℝ) + 2 = 4 := by norm_num\n"
                    "#eval Lean.versionString\n", encoding="utf-8")
    try:
        out, timed_out, _rc = run_lean(work, project, 900)
    finally:
        work.unlink(missing_ok=True)
    print(out.strip() or "(no output)")
    if timed_out or any(m["sev"] == "error" for m in parse_messages(out)):
        print("Environment check FAILED.")
        return False
    print("Environment check OK.  ", environment_info(project))
    return True


# --------------------------------------------------------------------------
# Top-level driver + report
# --------------------------------------------------------------------------

def run_compile(items: list[dict], out_dir: Path, project: Path, jobs: int, batch_size: int,
                timeout: int, std_opens: bool, no_autoimplicit: bool, fresh: bool,
                dry_run: bool, ext_dir=None, confirm: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    work.mkdir(exist_ok=True)

    if dry_run:
        by = Counter((it["study"], it["model"], it["ptype"]) for it in items)
        print("[dry-run] would compile:")
        for k, v in sorted(by.items()):
            print("   ", k, v)
        sample = items[0] if items else None
        if sample:
            print("\n[dry-run] example file:\n" + build_single(item_body(sample), "as_written"))
        return

    if not project.exists():
        raise SystemExit(f"Lean project not found at {project}. Run ./setup_lean_project.sh first.")
    cache = Cache(out_dir / "compile_cache.jsonl", fresh=fresh)
    single_timeout = min(timeout, 1800)
    t0 = time.time()
    final: dict[str, dict] = {}

    r1 = compile_items(items, "as_written", project, work, cache, jobs, batch_size, timeout,
                       single_timeout, confirm=confirm)
    per_item = {k: {"as_written": v} for k, v in r1.items()}

    if std_opens:
        failed = [it for it in items if not r1[item_key(it)]["passed"]
                  and r1[item_key(it)]["status"] != "empty"]
        r2 = compile_items(failed, "std_opens", project, work, cache, jobs, batch_size, timeout,
                           single_timeout, label=" (retry of as_written failures)",
                           confirm=confirm)
        for k, v in r2.items():
            per_item[k]["std_opens"] = v
    if no_autoimplicit:
        r3 = compile_items(items, "no_autoimplicit", project, work, cache, jobs, batch_size,
                           timeout, single_timeout, confirm=confirm)
        for k, v in r3.items():
            per_item[k]["no_autoimplicit"] = v

    # flatten into one record per item (joined with the paper's judge verdicts)
    verdicts = load_evaluation(ext_dir) if ext_dir else load_evaluation()
    human = load_human_labels()
    rows = []
    for it in items:
        key = item_key(it)
        tiers = per_item[key]
        a = tiers["as_written"]
        s = tiers.get("std_opens")
        n = tiers.get("no_autoimplicit")
        rows.append({
            "key": key, "study": it["study"], "model": it["model"], "ptype": it["ptype"],
            "index": it["index"],
            "has_sorry": "sorry" in (it.get("statement") or ""),
            "verdict": verdicts.get((it["model"], it["ptype"], it["index"]), "") if it["study"] == "automated" else "",
            "human": human.get((it["model"], it["ptype"], it["index"]), "") if it["study"] == "manual" else "",
            "passed_as_written": a["passed"],
            "passed_with_std_opens": a["passed"] or bool(s and s["passed"]),
            "passed_no_autoimplicit": (n["passed"] if n else None),
            "status": a["status"], "error_class": a["error_class"],
            "first_error": a["first_error"],
            "std_opens_first_error": (s or {}).get("first_error", ""),
        })
        rows[-1]["human_valid_as_written"] = bool(rows[-1]["passed_as_written"] and rows[-1]["human"] == "correct")
        rows[-1]["human_valid_with_std_opens"] = bool(rows[-1]["passed_with_std_opens"] and rows[-1]["human"] == "correct")
        rows[-1]["valid_as_written"] = bool(rows[-1]["passed_as_written"] and rows[-1]["verdict"] == "EQUIVALENT")
        rows[-1]["valid_with_std_opens"] = bool(rows[-1]["passed_with_std_opens"] and rows[-1]["verdict"] == "EQUIVALENT")
    (out_dir / "compilation_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    env = environment_info(project)
    summary, report = build_report(rows, env, time.time() - t0, std_opens, no_autoimplicit,
                                   ext_dir)
    (out_dir / "compilation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "compilation_report.txt").write_text(report, encoding="utf-8")
    print(f"\nWrote {out_dir / 'compilation_report.txt'}")
    print(report)


def _rate_line(rows: list[dict], field: str) -> str:
    vals = [r[field] for r in rows if r[field] is not None]
    return fmt_pct(sum(1 for v in vals if v), len(vals))


def build_report(rows: list[dict], env: dict, seconds: float, std_opens: bool,
                 no_auto: bool, ext_dir) -> tuple[dict, str]:
    L: list[str] = []
    add = L.append
    summary: dict = {"environment": env, "groups": {}}

    add("COMPILATION CHECK -- do the formalizations compile in Lean 4 + Mathlib?")
    add("=" * 74)
    add(f"generated   : {datetime.now().isoformat(timespec='seconds')}  (took {seconds / 60:.1f} min)")
    add(f"lean        : {env.get('lean')}")
    add(f"mathlib rev : {env.get('mathlib_rev', 'unknown')}")
    add("")
    add("Definitions")
    add("-----------")
    add("A formalization 'compiles' when `lean` reports no *error* for the file")
    add("    import Mathlib / <model's own open/set_option lines> / <declaration := by sorry>")
    add("(the `sorry` warning is expected). This is the exact text the paper's judges saw.")
    add("  as_written      headline rate: nothing added beyond the model's own header")
    if std_opens:
        add("  with_std_opens  as_written OR passes after also adding")
        add(f"                  `{STD_OPENS}` (a retry of the failures only)")
    if no_auto:
        add("  no_autoimplicit passes with `set_option autoImplicit false` (no silent auto-bound variables)")
    add("Intervals are 95% Wilson score intervals. Pair tests are exact McNemar tests on the")
    add("pairs where exactly one of {rigorous, non-rigorous} compiles.")
    add("")

    studies = sorted({r["study"] for r in rows}, reverse=True)
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    for study in studies:
        add(f"{study.upper()} STUDY")
        add("-" * 74)
        sel_s = [r for r in rows if r["study"] == study]
        for scope in models + ["ALL MODELS"]:
            sel_m = sel_s if scope == "ALL MODELS" else [r for r in sel_s if r["model"] == scope]
            if not sel_m:
                continue
            title = MODELS.get(scope, scope)
            add(f"{title}")
            grp = {}
            for ptype in ("rigorous", "nonrigorous", "both"):
                sel = sel_m if ptype == "both" else [r for r in sel_m if r["ptype"] == ptype]
                if not sel:
                    continue
                label = {"rigorous": "rigorous paraphrase", "nonrigorous": "non-rigorous paraphrase",
                         "both": "all"}[ptype]
                add(f"  {label:<24} as_written     : {_rate_line(sel, 'passed_as_written')}")
                grp[f"{ptype}_as_written"] = [sum(1 for r in sel if r["passed_as_written"]), len(sel)]
                if std_opens:
                    add(f"  {'':<24} with_std_opens : {_rate_line(sel, 'passed_with_std_opens')}")
                    grp[f"{ptype}_with_std_opens"] = [sum(1 for r in sel if r["passed_with_std_opens"]),
                                                      len(sel)]
                if no_auto:
                    add(f"  {'':<24} no_autoimplicit: {_rate_line(sel, 'passed_no_autoimplicit')}")
            # pair analysis (only meaningful per model)
            if scope != "ALL MODELS":
                by_idx: dict[int, dict] = defaultdict(dict)
                for r in sel_m:
                    by_idx[r["index"]][r["ptype"]] = r
                both = only_r = only_n = neither = 0
                for d in by_idx.values():
                    if len(d) < 2:
                        continue
                    pr, pn = d["rigorous"]["passed_as_written"], d["nonrigorous"]["passed_as_written"]
                    if pr and pn:
                        both += 1
                    elif pr:
                        only_r += 1
                    elif pn:
                        only_n += 1
                    else:
                        neither += 1
                n_pairs = both + only_r + only_n + neither
                if n_pairs:
                    p = mcnemar_exact_p(only_r, only_n)
                    add(f"  pairs (as_written), n={n_pairs}: both compile {both}, only rigorous {only_r}, "
                        f"only non-rigorous {only_n}, neither {neither}")
                    add(f"  rigorous-vs-non-rigorous compile-rate difference: McNemar exact p = {fmt_p(p)}")
                    grp["pairs"] = {"both": both, "only_rigorous": only_r, "only_nonrigorous": only_n,
                                    "neither": neither, "mcnemar_p": p}
            summary["groups"][f"{study}/{scope}"] = grp
            add("")

        # error classes
        fails = [r for r in sel_s if not r["passed_as_written"]]
        add(f"Why do {study}-study statements fail (as_written)? n_fail = {len(fails)}")
        classes = Counter(r["error_class"] or r["status"] for r in fails)
        for cls, n in classes.most_common():
            add(f"   {cls:<26}{n:>6}  ({100 * n / max(1, len(fails)):.1f}% of failures)")
        if std_opens and fails:
            rescued = sum(1 for r in fails if r["passed_with_std_opens"])
            add(f"   -> {rescued} of these {len(fails)} compile once the standard opens are added "
                f"(i.e. only a missing header)")
        nosorry = sum(1 for r in sel_s if not r["has_sorry"])
        if nosorry:
            add(f"   note: {nosorry} {study}-study statements contain no `sorry` at all")
        summary["groups"][f"{study}/error_classes"] = dict(classes)
        add("")

    # relation to the paper's LLM-judge verdicts (automated study only)
    if "automated" in studies:
        auto = [r for r in rows if r["study"] == "automated" and r["verdict"]]
        if auto:
            add("COMPILATION x SEMANTIC CORRECTNESS (automated study)")
            add("=" * 74)
            add("Semantic correctness = the paper's dual-LLM judge verdict (EQUIVALENT / NOT_EQUIVALENT to")
            add("the paraphrase).  'valid' = compiles AND judged EQUIVALENT: the strictest end-to-end")
            add("notion of a correct formalization.")
            add("")
            add("1. 2x2 tables (as_written compilation)")
            add("-" * 74)
            for model in models + ["ALL"]:
                for ptype in ("rigorous", "nonrigorous", "both"):
                    sel = [r for r in auto if (model == "ALL" or r["model"] == model)
                           and (ptype == "both" or r["ptype"] == ptype)]
                    if not sel:
                        continue
                    ce = sum(1 for r in sel if r["passed_as_written"] and r["verdict"] == "EQUIVALENT")
                    cn = sum(1 for r in sel if r["passed_as_written"] and r["verdict"] == "NOT_EQUIVALENT")
                    ne = sum(1 for r in sel if not r["passed_as_written"] and r["verdict"] == "EQUIVALENT")
                    nn = sum(1 for r in sel if not r["passed_as_written"] and r["verdict"] == "NOT_EQUIVALENT")
                    name = "both models" if model == "ALL" else MODELS[model]
                    pl = {"rigorous": "rigorous", "nonrigorous": "non-rigorous", "both": "all"}[ptype]
                    add(f"{name} / {pl} (n={len(sel)})")
                    add(f"                    judged EQUIVALENT   judged NOT_EQUIVALENT")
                    add(f"   compiles            {ce:>8}              {cn:>8}")
                    add(f"   does not compile    {ne:>8}              {nn:>8}")
                    summary.setdefault("two_by_two", {})[f"{model}/{ptype}"] = {
                        "compiles_equivalent": ce, "compiles_not_equivalent": cn,
                        "fails_equivalent": ne, "fails_not_equivalent": nn}
                add("")
            add("2. Rates (95% Wilson intervals)")
            add("-" * 74)
            for model in models + ["ALL"]:
                for ptype in ("rigorous", "nonrigorous", "both"):
                    sel = [r for r in auto if (model == "ALL" or r["model"] == model)
                           and (ptype == "both" or r["ptype"] == ptype)]
                    if not sel:
                        continue
                    eq = [r for r in sel if r["verdict"] == "EQUIVALENT"]
                    ne = [r for r in sel if r["verdict"] == "NOT_EQUIVALENT"]
                    comp = [r for r in sel if r["passed_as_written"]]
                    name = "both models" if model == "ALL" else MODELS[model]
                    pl = {"rigorous": "rigorous", "nonrigorous": "non-rigorous", "both": "all"}[ptype]
                    add(f"{name} / {pl}")
                    add(f"   judged EQUIVALENT (semantically right)        : {fmt_pct(len(eq), len(sel))}")
                    add(f"   compiles                                      : {fmt_pct(len(comp), len(sel))}")
                    add(f"   valid = compiles AND equivalent  (as_written) : "
                        f"{fmt_pct(sum(1 for r in sel if r['valid_as_written']), len(sel))}")
                    if std_opens:
                        add(f"   valid, with standard opens                    : "
                            f"{fmt_pct(sum(1 for r in sel if r['valid_with_std_opens']), len(sel))}")
                    add(f"   P(compiles | judged equivalent)               : "
                        f"{fmt_pct(sum(1 for r in eq if r['passed_as_written']), len(eq))}")
                    add(f"   P(compiles | judged NOT equivalent)           : "
                        f"{fmt_pct(sum(1 for r in ne if r['passed_as_written']), len(ne))}")
                    add(f"   P(judged equivalent | compiles)               : "
                        f"{fmt_pct(sum(1 for r in comp if r['verdict'] == 'EQUIVALENT'), len(comp))}")
            add("")
            add("3. Do the judges' 'equivalent' verdicts hide non-compiling statements?")
            add("-" * 74)
            eq_all = [r for r in auto if r["verdict"] == "EQUIVALENT"]
            bad = [r for r in eq_all if not r["passed_as_written"]]
            add(f"judged EQUIVALENT but does not compile: {fmt_pct(len(bad), len(eq_all))}")
            if std_opens:
                still = [r for r in bad if not r["passed_with_std_opens"]]
                add(f"   ...and still does not compile with the standard opens: {fmt_pct(len(still), len(eq_all))}")
            add("   error types among these judged-correct failures:")
            for cls, n in Counter(r["error_class"] or r["status"] for r in bad).most_common():
                add(f"      {cls:<26}{n:>6}")
            summary["equivalent_but_not_compiling"] = [len(bad), len(eq_all)]
            add("")
            add("4. End-to-end validity across the two paraphrases of one problem (as_written)")
            add("-" * 74)
            add("Per problem and model: is the formalization valid (compiles AND equivalent) for each wording?")
            for model in models + ["ALL"]:
                by: dict = defaultdict(dict)
                for r in auto:
                    if model == "ALL" or r["model"] == model:
                        by[(r["model"], r["index"])][r["ptype"]] = r
                both = only_r = only_n = neither = 0
                for d in by.values():
                    if len(d) < 2:
                        continue
                    vr, vn = d["rigorous"]["valid_as_written"], d["nonrigorous"]["valid_as_written"]
                    if vr and vn:
                        both += 1
                    elif vr:
                        only_r += 1
                    elif vn:
                        only_n += 1
                    else:
                        neither += 1
                n_pairs = both + only_r + only_n + neither
                if n_pairs:
                    name = "both models" if model == "ALL" else MODELS[model]
                    add(f"{name}: n={n_pairs} problems | valid on both {both} | only rigorous {only_r} | "
                        f"only non-rigorous {only_n} | neither {neither} | "
                        f"McNemar exact p = {fmt_p(mcnemar_exact_p(only_r, only_n))}")
                    summary.setdefault("validity_pairs", {})[model] = {
                        "both": both, "only_rigorous": only_r, "only_nonrigorous": only_n,
                        "neither": neither, "mcnemar_p": mcnemar_exact_p(only_r, only_n)}
            add("")
            add("5. Compile rate by problem difficulty class (judge verdict pattern of the pair)")
            add("-" * 74)
            by_pair: dict = defaultdict(dict)
            for r in auto:
                by_pair[(r["model"], r["index"])][r["ptype"]] = r
            classes = defaultdict(list)
            for d in by_pair.values():
                if len(d) < 2:
                    continue
                vs = {d["rigorous"]["verdict"], d["nonrigorous"]["verdict"]}
                cls = ("both_equivalent" if vs == {"EQUIVALENT"} else
                       "both_not_equivalent" if vs == {"NOT_EQUIVALENT"} else
                       "verdict_flip" if vs == {"EQUIVALENT", "NOT_EQUIVALENT"} else "other")
                classes[cls].extend(d.values())
            for cls in ("both_equivalent", "verdict_flip", "both_not_equivalent"):
                sub = classes.get(cls, [])
                if sub:
                    add(f"   {cls:<22} statements={len(sub):>5}  compile: "
                        f"{fmt_pct(sum(1 for r in sub if r['passed_as_written']), len(sub))}")
            add("")
            add("Examples of judged-EQUIVALENT statements that do not compile (first 15):")
            for r in bad[:15]:
                add(f"  {r['key']}: [{r['error_class']}] {r['first_error'][:140]}")
            add("")

    # relation to the author's own judgements (manual study only)
    man = [r for r in rows if r["study"] == "manual" and r.get("human")]
    if man:
        add("COMPILATION x HUMAN JUDGEMENT (manual study)")
        add("=" * 74)
        add("Human judgement = the author's own label (correct / incorrect) made BEFORE compilation was")
        add("checked.  'valid' = compiles AND judged correct by the human.")
        add("")
        for model in models + ["ALL"]:
            for ptype in ("rigorous", "nonrigorous", "both"):
                sel = [r for r in man if (model == "ALL" or r["model"] == model)
                       and (ptype == "both" or r["ptype"] == ptype)]
                if not sel:
                    continue
                name = "both models" if model == "ALL" else MODELS[model]
                pl = {"rigorous": "rigorous", "nonrigorous": "non-rigorous", "both": "all"}[ptype]
                cc = sum(1 for r in sel if r["passed_as_written"] and r["human"] == "correct")
                ci = sum(1 for r in sel if r["passed_as_written"] and r["human"] == "incorrect")
                nc = sum(1 for r in sel if not r["passed_as_written"] and r["human"] == "correct")
                ni = sum(1 for r in sel if not r["passed_as_written"] and r["human"] == "incorrect")
                add(f"{name} / {pl} (n={len(sel)})")
                add(f"   human-correct                      : {fmt_pct(cc + nc, len(sel))}")
                add(f"   compiles (as_written)              : {fmt_pct(cc + ci, len(sel))}")
                add(f"   valid = compiles AND human-correct : {fmt_pct(cc, len(sel))}")
                if std_opens:
                    add(f"   valid, with standard opens         : "
                        f"{fmt_pct(sum(1 for r in sel if r['human_valid_with_std_opens']), len(sel))}")
                add(f"                    human correct   human incorrect")
                add(f"   compiles            {cc:>8}          {ci:>8}")
                add(f"   does not compile    {nc:>8}          {ni:>8}")
                summary.setdefault("manual_two_by_two", {})[f"{model}/{ptype}"] = {
                    "compiles_correct": cc, "compiles_incorrect": ci,
                    "fails_correct": nc, "fails_incorrect": ni}
            add("")
        bad_m = [r for r in man if r["human"] == "correct" and not r["passed_as_written"]]
        add(f"human-correct but does not compile: {fmt_pct(len(bad_m), sum(1 for r in man if r['human'] == 'correct'))}")
        for cls, n in Counter(r["error_class"] or r["status"] for r in bad_m).most_common():
            add(f"      {cls:<26}{n:>6}")
        for r in bad_m:
            add(f"  {r['key']}: [{r['error_class']}] {r['first_error'][:140]}")
        add("")

    add("Examples of compile failures (first 15 as_written failures across all groups):")
    for r in [r for r in rows if not r["passed_as_written"]][:15]:
        add(f"  {r['key']}: [{r['error_class'] or r['status']}] {r['first_error'][:140]}")
    add("")
    add("Caveats")
    add("-------")
    add("* Compilation checks that a statement is well-formed Lean, NOT that it means the same as")
    add("  the problem; the judge verdicts (and the structure analysis) cover that side.")
    add("* Results depend on the Mathlib revision recorded above. Statements written against an")
    add("  older/newer Mathlib may fail on renamed lemmas; error_class 'unknown_identifier' flags this.")
    add("* A tiny number of timeouts are counted as failures (status 'timeout').")
    return summary, "\n".join(L) + "\n"
