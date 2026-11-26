from .base import LLMError, LLMProvider


def map_openai_error(e):
    import openai

    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return LLMError("auth", f"authentication failed: {e}")
    if isinstance(e, openai.RateLimitError):
        return LLMError("rate_limit", str(e))
    if isinstance(e, openai.BadRequestError):
        return LLMError("bad_request", str(e))
    if isinstance(e, (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)):
        return LLMError("unavailable", f"cannot reach the server: {e}")
    return LLMError("unknown", str(e))


class OpenAIProvider(LLMProvider):
    name = "openai"
    token_param = "max_completion_tokens"

    def __init__(self, model, api_key, base_url=None, timeout=120):
        super().__init__(model)
        import openai

        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def response_formats(self, json_schema):
        return [{"type": "json_object"}] if json_schema else [None]

    def complete(self, system, user, max_tokens=1500, json_schema=None):
        import openai

        last = None
        for fmt in self.response_formats(json_schema):
            kwargs = {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0,
                self.token_param: max_tokens,
            }
            if fmt:
                kwargs["response_format"] = fmt
            try:
                resp = self.client.chat.completions.create(**kwargs)
                self.on_format_ok(fmt)
                return resp.choices[0].message.content or ""
            except openai.BadRequestError as e:
                last = e
                if fmt is None or "context" in str(e).lower() and "length" in str(e).lower():
                    break
                continue
            except openai.OpenAIError as e:
                raise map_openai_error(e)
        raise map_openai_error(last)

    def on_format_ok(self, fmt):
        pass
