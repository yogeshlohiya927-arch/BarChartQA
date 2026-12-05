"""Adapter interface for BarChartQA models."""


class BaseModel:
    name = "base"

    def answer(self, task):
        """Return a plain-text answer to task["question"] for the chart at
        task["image"] (path relative to the tasks.json directory)."""
        raise NotImplementedError


def get_model(name):
    """Return a model adapter by name: mock, oracle or gemini."""
    if name == "mock":
        from mock import MockModel
        return MockModel()
    if name == "oracle":
        from mock import OracleModel
        return OracleModel()
    if name == "gemini":
        from gemini import GeminiModel
        return GeminiModel()
    raise ValueError(f"unknown model: {name}")
