from .base import LLMProvider


def get_provider(settings) -> LLMProvider:
    name, model = settings.llm_provider, settings.llm_model
    if name == "vllm":
        from .vllm_provider import VLLMProvider
        return VLLMProvider(model, settings.key("VLLM_API_KEY"), settings.vllm_base_url, timeout=settings.llm_timeout)
    if name == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(model, settings.key("OPENAI_API_KEY"), base_url=settings.base_urls.get("openai") or None,
                              timeout=settings.llm_timeout)
    if name == "gemini":
        from .gemini_provider import GeminiProvider
        return GeminiProvider(model, settings.key("GEMINI_API_KEY"), base_url=settings.base_urls.get("gemini") or None,
                              timeout=settings.llm_timeout)
    if name == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(model, settings.key("ANTHROPIC_API_KEY"), base_url=settings.base_urls.get("anthropic") or None,
                                 timeout=settings.llm_timeout)
    raise ValueError(f"unknown LLM_PROVIDER {name!r}")
