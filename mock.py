"""Baseline adapters.

MockModel: a deliberately weak, deterministic baseline. For name questions it
always answers with the first category in the chart; for numeric questions it
always answers "50". It exists so the benchmark can show it separates a bad
model from a good one — it should score near chance level.

OracleModel: returns the verified reference answer. It exists only as a
sanity check that the evaluator scores a perfect model at 100%.
"""
from base import BaseModel

NAME_TYPES = {"tallest", "shortest", "second_tallest"}


class MockModel(BaseModel):
    name = "mock-baseline"

    def answer(self, task):
        if task["question_type"] in NAME_TYPES:
            return task["ground_truth"]["categories"][0]
        return "50"


class OracleModel(BaseModel):
    name = "oracle (reference answers)"

    def answer(self, task):
        return task["reference_answer"]
