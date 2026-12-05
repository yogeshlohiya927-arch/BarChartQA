# BarChartQA — Visual Task Factory

A synthetic visual-question-answering pipeline for evaluating frontier
multimodal AI models. It generates random bar charts with known ground truth,
writes questions whose answers are computed from that ground truth, and scores
any model against the verified answers.

Built for the **Innodata AI Hackathon (Visual Task Factory track)** — solo
entry by Yogesh Lohiya.

## What it does

1. **Chart generator** (`generate.py`) — random bar charts (3–7 bars,
   categories from fruits / cities / months / subjects / sports / snacks,
   distinct random values, random colours, title + axis labels). Saves a PNG
   and ground-truth JSON per task.
2. **Question generator** — six question types, all answered from ground
   truth: tallest bar, shortest bar, second tallest, value of a bar,
   difference between two bars, how many bars are above a threshold.
3. **Evaluator** (`evaluate.py`) — scores a model's answers JSON against the
   verified reference answers (exact match for names, ±0.5 tolerance for
   numbers) and reports overall + per-question-type accuracy.
4. **Model adapters** — a common `BaseModel.answer(task)` interface (`base.py`, `mock.py`, `gemini.py`):
   - `MockModel` — deterministic weak baseline (first category / "50").
   - `OracleModel` — returns the reference answer (evaluator sanity check).
   - `GeminiModel` — real multimodal model via the Gemini REST API; needs
     `GEMINI_API_KEY` in the environment. Not tested in this sandbox (no key
     and no outbound network here); the code is complete and runs as-is on a
     machine with a key.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.9+, matplotlib, numpy, Pillow. The Gemini adapter uses only
the standard library (no extra dependency).

## Usage

```bash
# 1. Generate 50 tasks (charts + questions + verified answers)
python generate.py --n 50 --seed 42 --out ../samples

# 2. Run the validation checks (writes ../VALIDATION.md)
python validate.py --tasks ../samples/tasks.json

# 3. Score the weak baseline and the oracle
python evaluate.py --tasks ../samples/tasks.json --model mock
python evaluate.py --tasks ../samples/tasks.json --model oracle

# 4. Score any model's answers (JSON: {"task_id": "answer", ...})
python evaluate.py --tasks ../samples/tasks.json --predictions preds.json --output report.json

# 5. Score Gemini (needs a key)
export GEMINI_API_KEY="your-key-here"
python evaluate.py --tasks ../samples/tasks.json --model gemini
```

## Project structure

```
  generate.py      chart + question generation
  evaluate.py      scoring CLI
  validate.py      validation checks -> ../VALIDATION.md
  base.py          adapter interface + get_model()
  mock.py          MockModel (weak baseline) + OracleModel (sanity check)
  gemini.py        GeminiModel (real multimodal model, env key)
  requirements.txt
  README.md        this file
  samples/         (optional) 50 tasks + 50 chart PNGs; regenerate with step 1
```

## Validation (real numbers, seed 42, 50 tasks)

See `../VALIDATION.md` — every number comes from an actual run:
- 50/50 reference answers recompute exactly from ground truth.
- Regenerating with the same seed gives byte-identical tasks.
- 50/50 unique charts; deliberately-wrong answers score ~0%, oracle 100%.

## Honest limitations

- Bar charts only — no line, pie, scatter or grouped charts yet.
- Six question types only; no multi-step reasoning questions.
- Value labels are printed on the bars, so "value of a bar" tests reading +
  grounding rather than pure visual estimation.
- The Gemini adapter has not been run live (no key in this environment).
- Charts are synthetic and clean — real-world charts are messier.
