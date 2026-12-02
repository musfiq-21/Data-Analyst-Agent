"""Run all 20 tasks x 3 fresh trials on the local model, grade them, and summarise.

    python -m lecture03.evaluate                          # qwen2.5:3b, 60 attempts
    python -m lecture03.evaluate --only t01,t20 --trials 1
    python -m lecture03.evaluate --regrade runs/lecture03/qwen2.5-3b   # re-grade, no model

Each trial gets a new conversation, a new OllamaChat (empty ledger) and a fresh copy of
the corpus. Output in runs/lecture03/<tag>/: runs.jsonl (one line per attempt, with its
verdict), summary.json and summary.md.

Cost policy: Ollama reports input and output tokens for every call, so cost is priced
with the Lecture 2 teaching rates ($2 per million input, $8 per million output; notional,
local inference has no bill). If a reply did not report usage, tokens and cost are null
for that attempt, never 0.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from lecture03.graders import grade
from lecture03.loop import SYSTEM, ollama_model, run_task
from lecture03.notices import corpus_version, load_corpus, make_tools
from sqlagent import DEFAULT_MODEL, PROJECT_ROOT, safe_console
from sqlagent.evaluate import pass_at_1, pass_at_k, pass_hat_k
from sqlagent.llm import RATES_PER_MILLION, OllamaChat

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks.json"


def load_tasks(path=TASKS):
    return json.loads(Path(path).read_text())


def percentile(values, p):
    """Nearest-rank percentile (p in 0..100)."""
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)] if s else None


def summarize(records, meta, tasks):
    results = defaultdict(list)
    for r in records:
        results[r["task_id"]].append(r["passed"])
    k = meta["trials"]
    times = [r["wall_clock_ms"] for r in records]
    costs = [r["cost_usd"] for r in records]
    known = [c for c in costs if c is not None]
    cats = {t["id"]: t["category"] for t in tasks}
    by_cat = defaultdict(list)
    for r in records:
        by_cat[cats[r["task_id"]]].append(r["passed"])
    return {
        **meta,
        "tasks": len(results), "attempts": len(records),
        f"pass@{k}": round(pass_at_k(results, k), 4),
        f"pass^{k}": round(pass_hat_k(results), 4),
        "per_trial_pass_rate": round(sum(r["passed"] for r in records) / len(records), 4),
        "per_trial_pass_rate_check": round(pass_at_1(results), 4),
        "statuses": dict(Counter(r["status"] for r in records)),
        "failure_reasons": dict(Counter(r["reason"] for r in records if not r["passed"])
                                .most_common()),
        "wall_clock_ms": {"median": statistics.median(times), "p95": percentile(times, 95)},
        "cost_usd": {"total": round(sum(known), 6) if known else None,
                     "per_attempt_mean": round(sum(known) / len(known), 6) if known else None,
                     "attempts_without_usage": len(costs) - len(known)},
        "tokens_total": sum(r["tokens"]["total"] or 0 for r in records),
        "mean_steps": round(statistics.mean(r["steps"] for r in records), 2),
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in records), 2),
        "retries": sum(r["retries"] for r in records),
        "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(by_cat.items())},
        "per_task": {tid: "".join("P" if p else "F" for p in v)
                     for tid, v in sorted(results.items())},
    }


def render(s, tasks):
    k = s["trials"]
    prompts = {t["id"]: t for t in tasks}
    lines = [
        f"# Lecture 3 evaluation: {s['model']}", "",
        f"{s['tasks']} tasks x {k} trials = {s['attempts']} attempts. "
        f"Corpus `{s['corpus_version']}`, prompt `{s['prompt_sha256'][:12]}`, "
        f"temperature {s['settings']['temperature']}, max_steps {s['settings']['max_steps']}.",
        "",
        "| Metric | Value |", "|---|---|",
        f"| pass@{k} (tasks with at least one pass / {s['tasks']}) | **{s[f'pass@{k}']:.3f}** |",
        f"| pass^{k} (tasks passing all {k} trials / {s['tasks']}) | **{s[f'pass^{k}']:.3f}** |",
        f"| per-trial pass rate (passing attempts / {s['attempts']}) | "
        f"**{s['per_trial_pass_rate']:.3f}** |",
        f"| median / p95 wall clock | {s['wall_clock_ms']['median'] / 1000:.1f} s / "
        f"{s['wall_clock_ms']['p95'] / 1000:.1f} s |",
        f"| notional cost, total (per attempt) | "
        + (f"${s['cost_usd']['total']:.4f} (${s['cost_usd']['per_attempt_mean']:.5f})"
           if s['cost_usd']['total'] is not None else "n/a") + " |",
        f"| tokens, mean steps, mean tool calls | {s['tokens_total']}, {s['mean_steps']}, "
        f"{s['mean_tool_calls']} |",
        f"| statuses | {s['statuses']} |",
        f"| model retries | {s['retries']} |",
        "", "## Common failure reasons", "", "| reason | attempts |", "|---|---|"]
    lines += [f"| {r} | {n} |" for r, n in s["failure_reasons"].items()] or ["| none | 0 |"]
    lines += ["", "## Per task", "", "| task | category | trials | prompt |", "|---|---|---|---|"]
    for tid, marks in s["per_task"].items():
        lines.append(f"| {tid} | {prompts[tid]['category']} | {marks} | "
                     f"{prompts[tid]['prompt']} |")
    return "\n".join(lines) + "\n"


def write(out_dir, records, summary, tasks):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "summary.md").write_text(render(summary, tasks))
    print(render(summary, tasks).split("## Per task")[0])
    print(f"log: {out_dir / 'runs.jsonl'}")


def regrade(run_dir):
    run_dir = Path(run_dir)
    tasks = {t["id"]: t for t in load_tasks()}
    records = [json.loads(l) for l in (run_dir / "runs.jsonl").read_text().splitlines() if l]
    for r in records:
        r["passed"], r["reason"] = grade(tasks[r["task_id"]], r)
    (run_dir / "runs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                for r in records))
    meta = {k: v for k, v in json.loads((run_dir / "summary.json").read_text()).items()
            if k in ("model", "trials", "corpus_version", "prompt_sha256", "settings",
                     "command", "started")}
    write(run_dir, records, summarize(records, meta, list(tasks.values())),
          list(tasks.values()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--cost-cap", type=float, default=None, help="USD per attempt")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--only", help="comma-separated task ids")
    ap.add_argument("--tag", help="folder under runs/lecture03/ (default: model name)")
    ap.add_argument("--regrade", metavar="RUN_DIR", help="re-grade a saved run, no model calls")
    args = ap.parse_args(argv)
    safe_console()
    if args.regrade:
        return regrade(args.regrade)

    tasks = load_tasks()
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    settings = {"temperature": args.temperature, "num_ctx": 4096, "num_predict": 512,
                "seed": "trial number (1..k)", "max_steps": args.max_steps,
                "cost_cap_usd": args.cost_cap, "max_retries": args.max_retries,
                "rates_per_million": RATES_PER_MILLION}
    meta = {"model": args.model, "trials": args.trials, "corpus_version": corpus_version(),
            "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
            "system_prompt": SYSTEM, "settings": settings,
            "command": "python -m lecture03.evaluate " + " ".join(argv or sys.argv[1:]),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out_dir = Path(PROJECT_ROOT) / "runs" / "lecture03" / (args.tag or args.model.replace(":", "-"))
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with open(out_dir / "runs.jsonl", "w", encoding="utf-8") as log:
        for task in tasks:
            for trial in range(1, args.trials + 1):
                llm = OllamaChat(args.model, temperature=args.temperature, seed=trial,
                                 num_ctx=settings["num_ctx"],
                                 num_predict=settings["num_predict"])
                run_id = f"{task['id']}-t{trial}-{os.urandom(3).hex()}"
                try:
                    rec = run_task(ollama_model(llm), task["prompt"], make_tools(load_corpus()),
                                   task_id=task["id"], run_id=run_id,
                                   max_steps=args.max_steps, cost_cap_usd=args.cost_cap,
                                   max_retries=args.max_retries)
                except Exception as e:  # a bug must still leave a record
                    rec = {"task_id": task["id"], "run_id": run_id, "status": "crashed",
                           "final_answer": None, "answer": None, "steps": 0,
                           "tool_calls": 0, "retries": 0, "trace": [],
                           "error": f"{type(e).__name__}: {e}", "cost_usd": None,
                           "tokens": {"input": None, "output": None, "total": None},
                           "wall_clock_ms": 0}
                rec.update({"trial": trial, "model": args.model})
                rec["passed"], rec["reason"] = grade(task, rec)
                records.append(rec)
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
                print(f"{task['id']} t{trial} {rec['status']:15s} "
                      f"{'PASS' if rec['passed'] else 'FAIL'} {rec['steps']} steps "
                      f"{rec['wall_clock_ms'] / 1000:5.1f}s | {rec['answer']!s:28.28} "
                      f"| {rec['reason']}")
    write(out_dir, records, summarize(records, meta, tasks), tasks)


if __name__ == "__main__":
    main()
