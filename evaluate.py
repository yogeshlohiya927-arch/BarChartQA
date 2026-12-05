#!/usr/bin/env python3
"""BarChartQA evaluator — scores model answers against verified ground truth.

Scoring rules:
  * Name answers (tallest / shortest / second_tallest): case-insensitive
    exact match after stripping whitespace.
  * Numeric answers (value_of / difference / above_threshold): the first
    number in the prediction is parsed and compared with a tolerance of 0.5,
    so "87" and "87.0" both count.

Usage:
    # Score a predictions file {"task_id": "answer", ...}
    python evaluate.py --tasks ../samples/tasks.json --predictions preds.json
    # Or run a built-in model adapter over the tasks and score it
    python evaluate.py --tasks ../samples/tasks.json --model mock --output report.json
    python evaluate.py --tasks ../samples/tasks.json --model oracle
"""
import argparse
import json
import re
from pathlib import Path

NAME_TYPES = {"tallest", "shortest", "second_tallest"}
NUMERIC_TYPES = {"value_of", "difference", "above_threshold"}


def normalise_name(text):
    return " ".join(str(text).strip().lower().split())


def extract_number(text):
    """Return the first number found in text, or None."""
    m = re.search(r"-?\d+(?:\.\d+)?", str(text))
    return float(m.group(0)) if m else None


def score_answer(task, prediction):
    """Return True if the prediction matches the verified reference answer."""
    ref = task["reference_answer"]
    qtype = task["question_type"]
    if qtype in NAME_TYPES:
        return normalise_name(prediction) == normalise_name(ref)
    if qtype in NUMERIC_TYPES:
        num = extract_number(prediction)
        if num is None:
            return False
        return abs(num - float(ref)) <= 0.5
    raise ValueError(f"unknown question type: {qtype}")


def evaluate(tasks, predictions):
    per_type = {}
    correct = 0
    scored = 0
    details = []
    for task in tasks:
        pred = predictions.get(task["task_id"], "")
        ok = score_answer(task, pred)
        scored += 1
        correct += int(ok)
        t = task["question_type"]
        s = per_type.setdefault(t, {"total": 0, "correct": 0})
        s["total"] += 1
        s["correct"] += int(ok)
        details.append({
            "task_id": task["task_id"],
            "question_type": t,
            "question": task["question"],
            "reference_answer": task["reference_answer"],
            "prediction": pred,
            "correct": ok,
        })
    for t, s in per_type.items():
        s["accuracy"] = s["correct"] / s["total"] if s["total"] else 0.0
    return {
        "total": scored,
        "correct": correct,
        "accuracy": correct / scored if scored else 0.0,
        "per_type": per_type,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate BarChartQA predictions.")
    parser.add_argument("--tasks", type=str, required=True)
    parser.add_argument("--predictions", type=str, default=None)
    parser.add_argument("--model", type=str, default=None,
                        choices=["mock", "oracle", "gemini"])
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    tasks = json.loads(Path(args.tasks).read_text())
    if args.model:
        from base import get_model
        model = get_model(args.model)
        predictions = {}
        for task in tasks:
            try:
                predictions[task["task_id"]] = model.answer(task)
            except Exception as e:  # noqa: BLE001 - report adapter failure, keep going
                predictions[task["task_id"]] = ""
                print(f"[{model.name}] {task['task_id']} failed: {e}")
        print(f"Model: {model.name}")
    else:
        if not args.predictions:
            parser.error("give --predictions or --model")
        predictions = json.loads(Path(args.predictions).read_text())

    report = evaluate(tasks, predictions)
    print(f"Overall accuracy: {report['correct']}/{report['total']} = {report['accuracy'] * 100:.1f}%")
    print(f"{'question type':<16}{'correct':>8}{'total':>7}{'accuracy':>10}")
    for t, s in sorted(report["per_type"].items()):
        print(f"{t:<16}{s['correct']:>8}{s['total']:>7}{s['accuracy'] * 100:>9.1f}%")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
