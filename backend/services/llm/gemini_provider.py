import time

from .base import LLMError, LLMProvider

THINKING_HEADROOM = 2048  # Gemini counts hidden thinking tokens against the output limit
OVERLOAD_RETRIES = 2


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model, api_key, base_url=None, timeout=None):
        super().__init__(model)
        from google import genai
        from google.genai import types

        opts = {}
        if base_url:
            opts["base_url"] = base_url
        if timeout:
            opts["timeout"] = int(timeout * 1000)  # milliseconds
        options = types.HttpOptions(**opts) if opts else None
        self.client = genai.Client(api_key=api_key, http_options=options)

    def complete(self, system, user, max_tokens=1500, json_schema=None):
        from google.genai import errors, types

        cfg = {"system_instruction": system, "temperature": 0, "max_output_tokens": max_tokens + THINKING_HEADROOM}
        if json_schema:
            cfg["response_mime_type"] = "application/json"
        for attempt in range(OVERLOAD_RETRIES + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=user, config=types.GenerateContentConfig(**cfg))
                return resp.text or ""
            except errors.APIError as e:
                code = getattr(e, "code", 0) or 0
                if code == 503 and attempt < OVERLOAD_RETRIES:  # "model is overloaded" is usually brief
                    time.sleep(3 * (attempt + 1))
                    continue
                kind = ("auth" if code in (401, 403) else "rate_limit" if code == 429
                        else "bad_request" if 400 <= code < 500 else "unavailable" if code >= 500 else "unknown")
                raise LLMError(kind, str(e))
            except Exception as e:
                raise LLMError("unavailable", str(e))
