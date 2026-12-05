#!/usr/bin/env python3
"""BarChartQA — synthetic bar-chart visual-QA task generator.

Generates bar charts with known ground truth plus questions whose reference
answers are computed from that ground truth (never from a model). Each task
is one image + one question + one verified reference answer, so it can be
used to evaluate any multimodal model.

Usage:
    python generate.py --n 50 --seed 42 --out ../samples
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CATEGORY_POOLS = {
    "fruits": ["Mango", "Apple", "Banana", "Orange", "Grapes", "Kiwi", "Papaya", "Guava"],
    "cities": ["Delhi", "Mumbai", "Jaipur", "Indore", "Bhopal", "Lucknow", "Kanpur", "Agra"],
    "months": ["January", "February", "March", "April", "May", "June", "July", "August"],
    "subjects": ["Physics", "Chemistry", "Maths", "Biology", "English", "History", "Geography", "Hindi"],
    "sports": ["Cricket", "Football", "Hockey", "Tennis", "Badminton", "Kabaddi", "Chess", "Boxing"],
    "snacks": ["Samosa", "Pizza", "Burger", "Dosa", "Pasta", "Momos", "Sandwich", "Rolls"],
}

METRICS = [
    ("sales", "units sold"),
    ("score", "marks"),
    ("visitors", "visitors"),
    ("production", "tonnes"),
    ("revenue", "Rs. thousand"),
]

PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]

QUESTION_TYPES = ["tallest", "shortest", "value_of", "difference", "above_threshold", "second_tallest"]


def make_chart(rng, task_id):
    """Draw one random bar chart; return (image_path_parts, ground_truth)."""
    pool_name = rng.choice(list(CATEGORY_POOLS))
    pool = CATEGORY_POOLS[pool_name]
    n_bars = rng.randint(3, 7)
    categories = rng.sample(pool, n_bars)
    # Distinct values so tallest/shortest/second-tallest are unambiguous.
    values = rng.sample(range(10, 96), n_bars)
    metric, unit = rng.choice(METRICS)
    title = f"{pool_name.capitalize()} {metric} ({unit})"
    colors = rng.sample(PALETTE, n_bars)
    return {
        "pool": pool_name,
        "categories": categories,
        "values": values,
        "title": title,
        "x_label": pool_name.capitalize(),
        "y_label": unit,
        "colors": colors,
    }


def draw_chart(gt, path):
    """Render the ground truth as a PNG bar chart."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    bars = ax.bar(gt["categories"], gt["values"], color=gt["colors"], width=0.62)
    ax.set_title(gt["title"], fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(gt["x_label"], fontsize=11)
    ax.set_ylabel(gt["y_label"], fontsize=11)
    ax.set_ylim(0, max(gt["values"]) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, gt["values"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                str(value), ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_question(rng, qtype, gt):
    """Build one question + verified reference answer from ground truth."""
    cats = gt["categories"]
    vals = gt["values"]
    pairs = sorted(zip(vals, cats), reverse=True)  # (value, category), desc
    if qtype == "tallest":
        q = "Which bar is the tallest in this chart?"
        a = pairs[0][1]
    elif qtype == "shortest":
        q = "Which bar is the shortest in this chart?"
        a = pairs[-1][1]
    elif qtype == "second_tallest":
        q = "Which bar is the second tallest in this chart?"
        a = pairs[1][1]
    elif qtype == "value_of":
        i = rng.randrange(len(cats))
        q = f"What is the value of the {cats[i]} bar?"
        a = str(vals[i])
    elif qtype == "difference":
        i, j = rng.sample(range(len(cats)), 2)
        q = f"What is the difference in value between the {cats[i]} and {cats[j]} bars?"
        a = str(abs(vals[i] - vals[j]))
    elif qtype == "above_threshold":
        # Pick a threshold so the count is non-trivial (1 .. n-1).
        lo, hi = min(vals) + 1, max(vals) - 1
        n = rng.randint(lo, hi)
        # Round to a nearby multiple of 5 for a natural-looking question.
        n = int(round(n / 5.0) * 5)
        n = max(min(vals) + 1, min(n, max(vals) - 1))
        count = sum(1 for v in vals if v > n)
        if count in (0, len(vals)):  # fall back to a safe threshold
            n = (min(vals) + max(vals)) // 2
            count = sum(1 for v in vals if v > n)
        q = f"How many bars have a value above {n}?"
        a = str(count)
    else:
        raise ValueError(f"unknown question type: {qtype}")
    return q, a


def generate(n, seed, out_dir):
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    # Cycle question types so the set is balanced across types.
    type_cycle = [QUESTION_TYPES[i % len(QUESTION_TYPES)] for i in range(n)]
    rng.shuffle(type_cycle)
    for i in range(n):
        task_id = f"bq_{i + 1:03d}"
        gt = make_chart(rng, task_id)
        qtype = type_cycle[i]
        question, answer = make_question(rng, qtype, gt)
        image_name = f"chart_{i + 1:03d}.png"
        draw_chart(gt, charts_dir / image_name)
        tasks.append({
            "task_id": task_id,
            "image": f"charts/{image_name}",
            "question": question,
            "question_type": qtype,
            "reference_answer": answer,
            "ground_truth": {
                "title": gt["title"],
                "x_label": gt["x_label"],
                "y_label": gt["y_label"],
                "categories": gt["categories"],
                "values": gt["values"],
            },
        })

    (out_dir / "tasks.json").write_text(json.dumps(tasks, indent=2))
    meta = {
        "n_tasks": n,
        "seed": seed,
        "question_types": {t: sum(1 for x in tasks if x["question_type"] == t) for t in QUESTION_TYPES},
        "generator": "BarChartQA generate.py",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Generated {n} tasks in {out_dir} (seed={seed})")
    print("Question types:", meta["question_types"])
    return tasks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate BarChartQA tasks.")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="../samples")
    args = parser.parse_args()
    generate(args.n, args.seed, args.out)
