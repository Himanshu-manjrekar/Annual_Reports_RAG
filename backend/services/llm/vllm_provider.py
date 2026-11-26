from .base import LLMError
from .openai_provider import OpenAIProvider, map_openai_error


class VLLMProvider(OpenAIProvider):
    """vLLM's OpenAI-compatible server. Tries guided JSON (json_schema), then json_object, then plain prompt."""

    name = "vllm"
    token_param = "max_tokens"

    def __init__(self, model, api_key, base_url, timeout=300):
        super().__init__(model, api_key, base_url=base_url, timeout=timeout)
        self.base_url = base_url
        self.working_format = None
        self.max_context = None

    def response_formats(self, json_schema):
        if not json_schema:
            return [None]
        if self.working_format is not None:
            return [self.working_format]
        schema = {"type": "json_schema", "json_schema": {"name": "answer", "schema": json_schema, "strict": True}}
        return [schema, {"type": "json_object"}, None]

    def on_format_ok(self, fmt):
        self.working_format = fmt

    def check(self):
        import openai

        try:
            models = self.client.models.list().data
            served = [m.id for m in models]
            for m in models:
                if m.id == self.model:
                    extra = getattr(m, "model_extra", None) or {}
                    self.max_context = extra.get("max_model_len")
        except openai.NotFoundError:
            return  # some gateways do not expose /models; the first completion will reveal a wrong model name
        except openai.OpenAIError as e:
            raise LLMError("unavailable", f"vLLM at {self.base_url} is not reachable: {map_openai_error(e).message}")
        if self.model not in served:
            raise LLMError("bad_request", f"model {self.model!r} is not served by vLLM at {self.base_url}. "
                                          f"Served models: {', '.join(served) or 'none'}")
