"""Gemini adapter — plugs a real multimodal model into BarChartQA.

Reads the API key from the GEMINI_API_KEY environment variable (never hardcode
a key). Sends the chart image + question to the Gemini REST API and returns
the model's text answer. Uses only the Python standard library, so no extra
dependency is needed.

    export GEMINI_API_KEY="your-key-here"
    python evaluate.py --tasks ../samples/tasks.json --model gemini

NOTE: not tested live in this sandbox — no API key is available here, and the
sandbox has no outbound network access. The adapter code is complete; on a
machine with a key and network it runs as-is.
"""
import base64
import json
import os
import urllib.request
from pathlib import Path

from base import BaseModel

API_URL = ("https://generativelanguage.googleapis.com/v1beta/"
           "models/gemini-2.0-flash:generateContent")


class GeminiModel(BaseModel):
    name = "gemini-2.0-flash"

    def __init__(self, api_key=None, image_dir=None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export it first:\n"
                '  export GEMINI_API_KEY="your-key-here"')
        self.image_dir = Path(image_dir) if image_dir else None

    def answer(self, task):
        image_path = task["image"]
        if self.image_dir is not None:
            image_path = self.image_dir / image_path
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")
        prompt = (
            "Look at this bar chart and answer the question with only the "
            "answer itself — a single category name or a single number, no "
            "explanation.\n\nQuestion: " + task["question"]
        )
        body = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ]
            }]
        }
        req = urllib.request.Request(
            API_URL + "?key=" + self.api_key,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        try:
            return payload["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"unexpected Gemini response: {payload}") from e
