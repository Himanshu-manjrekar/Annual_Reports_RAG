from .base import LLMError, LLMProvider


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model, api_key, base_url=None, timeout=None):
        super().__init__(model)
        import anthropic

        extra = {"timeout": timeout} if timeout else {}
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url, **extra)

    def complete(self, system, user, max_tokens=1500, json_schema=None):
        import anthropic

        # The installed SDK has no temperature argument, so it is sent in the request body.
        # If the model rejects it, retry without (the model's default is then used).
        try:
            kwargs = dict(model=self.model, max_tokens=max_tokens, system=system,
                          messages=[{"role": "user", "content": user}])
            try:
                resp = self.client.messages.create(**kwargs, extra_body={"temperature": 0})
            except anthropic.BadRequestError as e:
                if "temperature" not in str(e).lower():
                    raise
                resp = self.client.messages.create(**kwargs)
            return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMError("auth", str(e))
        except anthropic.RateLimitError as e:
            raise LLMError("rate_limit", str(e))
        except anthropic.BadRequestError as e:
            raise LLMError("bad_request", str(e))
        except (anthropic.APIConnectionError, anthropic.APITimeoutError, anthropic.InternalServerError) as e:
            raise LLMError("unavailable", str(e))
        except anthropic.APIError as e:
            raise LLMError("unknown", str(e))
