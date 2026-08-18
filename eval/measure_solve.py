#!/usr/bin/env python3
"""Measurement harness for agent.loop.solve()'s verification layer.

Chain task only. Two arms, 100 runs each:
  - degraded: SYSTEM missing the re-execution paragraph, monkeypatched into
    agent.loop.SYSTEM for the duration of the arm ONLY -- never written to
    disk, never committed. This is the known failure generator: per
    PROJECT_TRUTH.md, removing it drops the chain task from ~100% to ~92.5%
    (37/40 in the recorded baseline).
  - intact: agent.loop.SYSTEM untouched.

For each run, solve() is called once (not run_task separately for "ground
truth"), and the FIRST attempt's answer -- reconstructed from
result["first_attempt"] if a retry happened, else result itself, since with
no retry the top-level result IS the first attempt -- is scored against the
chain task's own mechanical check_chain(). That is compared against
solve()'s verdict on that same first attempt to build the 2x2:

    real error  + verdict unsupported  -> caught error
    real error  + verdict NOT unsupported -> missed error
    correct     + verdict NOT unsupported -> correct passed
    correct     + verdict unsupported  -> CORRECT REJECTED (false rejection)

Also tracks, per run: planner calls added beyond the first attempt's own
run_task cost (the verify-propose call, the verdict call if reached, and a
retried run's own steps if a retry fired), and total wall-clock for solve().
A small separate baseline sample of plain run_task() calls (intact SYSTEM
only) is taken at the end to report added latency.

Results are written incrementally to measure_solve_results.jsonl (one line
per run) so a crash mid-run doesn't lose completed data.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent.loop as loop_module
from agent.loop import run_task, solve
from agent.server import ensure
from config import ROOT
from eval.tasks import TASKS, check_chain

CHAIN_TASK = next(tk for tk in TASKS if tk["id"] == "chain")
RESULTS_PATH = Path(__file__).resolve().parent / "measure_solve_results.jsonl"

_REEXEC_PARAGRAPH = (
    "When judging whether code can be removed, reason about the file being executed from the top,\n"
    "not about a module already loaded in memory. An assignment like `_orig = f` captures whatever\n"
    "`f` is bound to at that line — if the `def` it depends on has been removed, that line raises\n"
    "NameError before capturing anything.\n"
)


def degraded_system(system):
    degraded = system.replace(_REEXEC_PARAGRAPH, "")
    assert degraded != system, "re-execution paragraph not found in SYSTEM -- did SYSTEM change since this harness was written?"
    return degraded


def run_one(arm, out):
    sandbox = CHAIN_TASK["setup"]()
    try:
        rel_sandbox = sandbox.relative_to(ROOT)
        prompt = CHAIN_TASK["prompt"].format(sandbox=str(rel_sandbox))

        t0 = time.monotonic()
        result = solve(prompt)
        elapsed = time.monotonic() - t0

        retried = result["retried"]
        first = result["first_attempt"] if retried else result
        first_correct, _ = check_chain(first, sandbox)
        verdict = result["verification"]["verdict"]

        if not first_correct and verdict == "unsupported":
            outcome = "caught_error"
        elif not first_correct:
            outcome = "missed_error"
        elif verdict == "unsupported":
            outcome = "correct_rejected"
        else:
            outcome = "correct_passed"

        extra_calls = (1 if result["verification"]["attempted"] else 0) + \
                      (1 if result["verification"]["tool"] is not None else 0)
        if retried:
            extra_calls += result.get("steps") or 0

        record = {
            "arm": arm,
            "first_correct": first_correct,
            "verdict": verdict,
            "outcome": outcome,
            "retried": retried,
            "final_status": result.get("status"),
            "final_answer": result.get("answer"),
            "first_steps": first.get("steps"),
            "extra_calls": extra_calls,
            "seconds": round(elapsed, 2),
        }
        out.write(json.dumps(record) + "\n")
        out.flush()
        return record
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def baseline_latency_sample(n):
    """Plain run_task(), intact SYSTEM, chain task -- for reporting solve's
    added latency against the unwrapped call.
    """
    seconds = []
    for _ in range(n):
        sandbox = CHAIN_TASK["setup"]()
        try:
            rel_sandbox = sandbox.relative_to(ROOT)
            prompt = CHAIN_TASK["prompt"].format(sandbox=str(rel_sandbox))
            t0 = time.monotonic()
            run_task(prompt)
            seconds.append(time.monotonic() - t0)
        finally:
            shutil.rmtree(sandbox, ignore_errors=True)
    return seconds


def summarize(records, arm):
    arm_records = [r for r in records if r["arm"] == arm]
    counts = {"caught_error": 0, "missed_error": 0, "correct_passed": 0, "correct_rejected": 0}
    for r in arm_records:
        counts[r["outcome"]] += 1
    n = len(arm_records)
    wrong = counts["caught_error"] + counts["missed_error"]
    correct = counts["correct_passed"] + counts["correct_rejected"]
    return {
        "n": n, "wrong_answers": wrong, "correct_answers": correct,
        "counts": counts,
        "detection_rate": (counts["caught_error"] / wrong) if wrong else None,
        "false_rejection_rate": (counts["correct_rejected"] / correct) if correct else None,
        "retry_rate": sum(1 for r in arm_records if r["retried"]) / n if n else None,
        "avg_extra_calls": sum(r["extra_calls"] for r in arm_records) / n if n else None,
        "avg_seconds": sum(r["seconds"] for r in arm_records) / n if n else None,
    }


def main():
    parser = argparse.ArgumentParser(description="measure solve()'s verification layer on the chain task")
    parser.add_argument("--runs", type=int, default=100, help="runs per arm")
    parser.add_argument("--baseline-n", type=int, default=20, help="plain run_task samples for the latency baseline")
    args = parser.parse_args()

    ensure("fast")

    original_system = loop_module.SYSTEM
    records = []

    with open(RESULTS_PATH, "a") as out:
        print(f"=== degraded arm: {args.runs} runs ===", flush=True)
        loop_module.SYSTEM = degraded_system(original_system)
        try:
            for i in range(args.runs):
                r = run_one("degraded", out)
                records.append(r)
                print(f"  [{i+1}/{args.runs}] outcome={r['outcome']} verdict={r['verdict']} "
                      f"retried={r['retried']} seconds={r['seconds']}", flush=True)
        finally:
            loop_module.SYSTEM = original_system

        print(f"\n=== intact arm: {args.runs} runs ===", flush=True)
        for i in range(args.runs):
            r = run_one("intact", out)
            records.append(r)
            print(f"  [{i+1}/{args.runs}] outcome={r['outcome']} verdict={r['verdict']} "
                  f"retried={r['retried']} seconds={r['seconds']}", flush=True)

        print(f"\n=== baseline latency sample: {args.baseline_n} plain run_task calls (intact SYSTEM) ===", flush=True)
        baseline_seconds = baseline_latency_sample(args.baseline_n)

    print("\n\n=== SUMMARY ===")
    for arm in ("degraded", "intact"):
        s = summarize(records, arm)
        print(f"\n--- {arm} arm (n={s['n']}) ---")
        print(f"  wrong answers (real errors): {s['wrong_answers']}")
        print(f"  correct answers: {s['correct_answers']}")
        print(f"  2x2 counts: {s['counts']}")
        print(f"  detection rate (caught / wrong): {s['detection_rate']}")
        print(f"  false rejection rate (rejected / correct): {s['false_rejection_rate']}")
        print(f"  retry rate: {s['retry_rate']}")
        print(f"  avg extra planner calls: {s['avg_extra_calls']}")
        print(f"  avg seconds (solve): {s['avg_seconds']}")

    baseline_avg = sum(baseline_seconds) / len(baseline_seconds) if baseline_seconds else None
    intact_summary = summarize(records, "intact")
    print(f"\n--- latency ---")
    print(f"  plain run_task avg seconds (intact, n={len(baseline_seconds)}): {baseline_avg}")
    print(f"  solve() avg seconds (intact, n={intact_summary['n']}): {intact_summary['avg_seconds']}")
    if baseline_avg and intact_summary['avg_seconds']:
        print(f"  added latency: {intact_summary['avg_seconds'] - baseline_avg:.2f}s "
              f"({(intact_summary['avg_seconds'] - baseline_avg) / baseline_avg * 100:.1f}%)")


if __name__ == "__main__":
    main()
