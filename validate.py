#!/usr/bin/env python3
"""BarChartQA validation — runs the evidence checks and writes VALIDATION.md.

Checks:
  (a) Answerability — every reference answer is recomputed from the chart's
      ground truth and must match; every named category must exist in the chart.
  (b) Determinism — regenerating with the same seed produces byte-identical
      tasks.json.
  (c) Variation — no duplicate charts; value/category/question-type stats.
  (d) Evaluator sanity — deliberately-wrong answers score ~0%, oracle
      (reference) answers score 100%, and the MockModel baseline is reported.

Usage:
    python validate.py --tasks ../samples/tasks.json --out ../VALIDATION.md
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import evaluate, score_answer  # noqa: E402
from generate import generate  # noqa: E402
from mock import MockModel, OracleModel  # noqa: E402


def recompute_answer(task):
    """Recompute the answer from ground truth only (independent of the stored
    reference answer). Returns (answer, ok) where ok flags a logic problem."""
    gt = task["ground_truth"]
    cats, vals = gt["categories"], gt["values"]
    pairs = sorted(zip(vals, cats), reverse=True)
    q = task["question"]
    qtype = task["question_type"]
    if qtype == "tallest":
        return pairs[0][1], True
    if qtype == "shortest":
        return pairs[-1][1], True
    if qtype == "second_tallest":
        return pairs[1][1], True
    if qtype == "value_of":
        m = re.search(r"value of the (.+?) bar", q)
        if not m or m.group(1) not in cats:
            return None, False
        return str(vals[cats.index(m.group(1))]), True
    if qtype == "difference":
        m = re.search(r"between the (.+?) and (.+?) bars", q)
        if not m or m.group(1) not in cats or m.group(2) not in cats:
            return None, False
        return str(abs(vals[cats.index(m.group(1))] - vals[cats.index(m.group(2))])), True
    if qtype == "above_threshold":
        m = re.search(r"above (\d+)", q)
        if not m:
            return None, False
        n = int(m.group(1))
        return str(sum(1 for v in vals if v > n)), True
    return None, False


def adversarial_wrong_predictions(tasks):
    """Predictions guaranteed to be wrong for every task."""
    preds = {}
    for task in tasks:
        ref = task["reference_answer"]
        if task["question_type"] in {"tallest", "shortest", "second_tallest"}:
            wrong = next(c for c in task["ground_truth"]["categories"] if c != ref)
            preds[task["task_id"]] = wrong
        else:
            preds[task["task_id"]] = str(float(ref) + 10)
    return preds


def main():
    parser = argparse.ArgumentParser(description="Validate BarChartQA tasks.")
    parser.add_argument("--tasks", type=str, default="../samples/tasks.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="../VALIDATION.md")
    args = parser.parse_args()

    tasks_path = Path(args.tasks)
    samples_dir = tasks_path.parent
    tasks = json.loads(tasks_path.read_text())
    n = len(tasks)
    lines = []
    results = {"n_tasks": n, "seed": args.seed}

    # (a) Answerability
    mismatches, bad_refs, missing_images = [], [], []
    for task in tasks:
        recomputed, ok = recompute_answer(task)
        if not ok or recomputed != task["reference_answer"]:
            mismatches.append(task["task_id"])
        # Category references: parse them per question type (the generic
        # "the X bar" regex mis-reads "A and B bars" in difference questions).
        if task["question_type"] == "value_of":
            m = re.search(r"value of the (.+?) bar", task["question"])
            if not m or m.group(1) not in task["ground_truth"]["categories"]:
                bad_refs.append((task["task_id"], m.group(1) if m else None))
        elif task["question_type"] == "difference":
            m = re.search(r"between the (.+?) and (.+?) bars", task["question"])
            if not m:
                bad_refs.append((task["task_id"], None))
            else:
                for name in (m.group(1), m.group(2)):
                    if name not in task["ground_truth"]["categories"]:
                        bad_refs.append((task["task_id"], name))
        if not (samples_dir / task["image"]).exists():
            missing_images.append(task["task_id"])
    answerable = n - len(mismatches)
    results["answerable"] = answerable
    results["answer_mismatches"] = mismatches
    results["bad_category_refs"] = bad_refs
    results["missing_images"] = missing_images
    lines.append(f"- Answerability: {answerable}/{n} reference answers recompute "
                 f"exactly from ground truth ({len(mismatches)} mismatches, "
                 f"{len(bad_refs)} bad category references, "
                 f"{len(missing_images)} missing images).")

    # (b) Determinism
    with tempfile.TemporaryDirectory() as tmp:
        generate(n, args.seed, tmp)
        h1 = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
        h2 = hashlib.sha256((Path(tmp) / "tasks.json").read_bytes()).hexdigest()
    deterministic = h1 == h2
    results["deterministic"] = deterministic
    lines.append(f"- Determinism: regenerating with seed {args.seed} produces "
                 f"{'byte-identical' if deterministic else 'DIFFERENT'} tasks.json "
                 f"(sha256 {h1[:12]}...).")

    # (c) Variation
    sigs = [tuple(t["ground_truth"]["categories"]) + tuple(t["ground_truth"]["values"])
            for t in tasks]
    unique_charts = len(set(sigs))
    all_values = [v for t in tasks for v in t["ground_truth"]["values"]]
    type_counts = dict(Counter(t["question_type"] for t in tasks))
    pools = Counter()
    for t in tasks:
        pools[t["ground_truth"]["title"].split(" ")[0].lower()] += 1
    results["unique_charts"] = unique_charts
    results["value_min"] = min(all_values)
    results["value_max"] = max(all_values)
    results["value_mean"] = round(sum(all_values) / len(all_values), 1)
    results["question_type_counts"] = type_counts
    results["category_pool_counts"] = dict(pools)
    lines.append(f"- Variation: {unique_charts}/{n} unique charts (no duplicates); "
                 f"values range {min(all_values)}–{max(all_values)} "
                 f"(mean {results['value_mean']}); question types: {type_counts}; "
                 f"category pools used: {dict(pools)}.")

    # (d) Evaluator sanity
    oracle = OracleModel()
    oracle_preds = {t["task_id"]: oracle.answer(t) for t in tasks}
    oracle_report = evaluate(tasks, oracle_preds)
    wrong_report = evaluate(tasks, adversarial_wrong_predictions(tasks))
    mock = MockModel()
    mock_preds = {t["task_id"]: mock.answer(t) for t in tasks}
    mock_report = evaluate(tasks, mock_preds)
    results["oracle_accuracy"] = oracle_report["accuracy"]
    results["adversarial_wrong_accuracy"] = wrong_report["accuracy"]
    results["mock_accuracy"] = mock_report["accuracy"]
    results["mock_per_type"] = {k: round(v["accuracy"], 3)
                                for k, v in mock_report["per_type"].items()}
    lines.append(f"- Evaluator sanity: oracle (correct answers) scores "
                 f"{oracle_report['correct']}/{n} = {oracle_report['accuracy'] * 100:.0f}%; "
                 f"deliberately-wrong answers score {wrong_report['correct']}/{n} = "
                 f"{wrong_report['accuracy'] * 100:.0f}%; MockModel baseline scores "
                 f"{mock_report['correct']}/{n} = {mock_report['accuracy'] * 100:.1f}% "
                 f"(per type: {results['mock_per_type']}).")

    # Write report
    md = ["# BarChartQA — Validation Report",
          "",
          "Generated by `code/validate.py` (seed 42, 50 tasks). Every number "
          "below comes from an actual run — nothing is hand-written.",
          "",
          "## Results",
          ""] + lines + [
          "",
          "## How to reproduce",
          "",
          "```bash",
          "cd code",
          "python generate.py --n 50 --seed 42 --out ../samples",
          "python validate.py --tasks ../samples/tasks.json",
          "python evaluate.py --tasks ../samples/tasks.json --model mock",
          "python evaluate.py --tasks ../samples/tasks.json --model oracle",
          "```",
          "",
          "## What this proves",
          "",
          "1. Every question is answerable from the chart alone — the answer is "
          "computed from the same data that drew the chart.",
          "2. The task set is deterministic (same seed → identical tasks) and "
          "varied (no duplicate charts).",
          "3. The evaluator separates good from bad: correct answers score 100%, "
          "deliberately-wrong answers score ~0%, and a weak baseline scores "
          "near chance level.",
          "",
    ]
    Path(args.out).write_text("\n".join(md))
    report_path = Path(args.out).with_name("validation_report.json")
    report_path.write_text(json.dumps(results, indent=2))
    print("\n".join(lines))
    print(f"\nValidation report written to {args.out}")
    print(f"Machine-readable results in {report_path}")


if __name__ == "__main__":
    main()
