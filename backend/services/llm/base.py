from abc import ABC, abstractmethod


class LLMError(Exception):
    """kind: auth | rate_limit | bad_request | unavailable | unknown"""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind
        self.message = message

    def __str__(self):
        return f"[{self.kind}] {self.message}"


class LLMProvider(ABC):
    name = "base"

    def __init__(self, model):
        self.model = model

    @abstractmethod
    def complete(self, system, user, max_tokens=1500, json_schema=None):
        """Single-turn completion at temperature 0. Returns the reply text.
        If json_schema is given the adapter asks the provider for JSON output."""

    def check(self):
        return None

    def describe(self):
        return f"{self.name} / {self.model}"
