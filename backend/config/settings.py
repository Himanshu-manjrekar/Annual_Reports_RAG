import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = ("vllm", "openai", "gemini", "anthropic")
# order shown in the page; vLLM is listed only when configured
CLOUD_PROVIDERS = ("openai", "anthropic", "gemini")
LABELS = {"openai": "OpenAI", "anthropic": "Anthropic (Claude)", "gemini": "Google (Gemini)", "vllm": "vLLM (evaluation)"}
KEY_NAMES = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY",
             "vllm": "VLLM_BASE_URL and VLLM_API_KEY"}
# fallback model names; set OPENAI_MODEL / ANTHROPIC_MODEL / GEMINI_MODEL in .env if one is rejected
DEFAULT_MODELS = {"openai": "gpt-5.6", "anthropic": "claude-sonnet-5-5", "gemini": "gemini-3.8-flash"}
EMBEDDING_BACKENDS = ("vllm", "local")


class ConfigError(Exception):
    pass


def _get(name, default=""):
    return os.environ.get(name, "").strip() or default


URL_SUFFIXES = {
    "openai": ("/chat/completions", "/completions", "/embeddings", "/models"),
    "anthropic": ("/v1/messages", "/messages", "/v1"),
    "gemini": ("/v1beta", "/v1"),
}


def _clean_base_url(url, provider="openai"):
    """Accepts a pasted endpoint too: each SDK appends its own path, so that part is cut off."""
    url = url.strip().rstrip("/")
    for suffix in URL_SUFFIXES[provider]:
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url


def _num(name, default, cast):
    raw = _get(name, str(default))
    try:
        return cast(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}")


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_max_context: int
    vllm_base_url: str
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    embedding_base_url: str
    pinecone_index: str
    pinecone_cloud: str
    pinecone_region: str
    top_k: int
    min_score: float
    chunk_tokens: int
    table_chunk_tokens: int
    context_tokens: int
    table_boost: float
    query_rewrite: bool
    max_upload_mb: int
    data_dir: Path
    keys: dict = field(default_factory=dict, repr=False)
    app_port: int = 8000
    models: dict = field(default_factory=dict, repr=False)
    base_urls: dict = field(default_factory=dict, repr=False)
    app_host: str = "127.0.0.1"
    llm_max_tokens: int = 1500
    llm_timeout: int = 300
    embedding_batch_size: int = 0
    chunk_overlap_tokens: int = 80
    bm25_gate_score: float = 15.0
    statement_boost: float = 1.4
    scope_boost: float = 1.3
    extract_stall_seconds: int = 240
    extract_max_attempts: int = 14
    question_max_chars: int = 2000

    def model_for(self, provider):
        return self.models.get(provider) or (self.llm_model if provider == self.llm_provider else "") \
            or DEFAULT_MODELS.get(provider, "")

    def has_key(self, provider):
        if provider == "vllm":
            return bool(self.vllm_base_url and self.key("VLLM_API_KEY"))
        return bool(self.key(KEY_NAMES[provider]))

    def usable_providers(self):
        return [p for p in PROVIDERS if self.has_key(p)]

    def default_provider(self):
        if self.has_key(self.llm_provider):
            return self.llm_provider
        usable = self.usable_providers()
        return usable[0] if usable else self.llm_provider

    def provider_options(self):
        names = list(CLOUD_PROVIDERS) + (["vllm"] if self.has_key("vllm") else [])
        return [{"name": n, "label": LABELS[n], "model": self.model_for(n), "has_key": self.has_key(n)} for n in names]

    def key(self, name):
        return self.keys.get(name, "")


def load_settings(env_file=None, validate=True):
    load_dotenv(env_file or ROOT / ".env", override=True)
    s = Settings(
        llm_provider=_get("LLM_PROVIDER", "openai").lower(),
        llm_model=_get("LLM_MODEL"),
        llm_max_context=8192,  # replaced by the vLLM server's real limit at startup
        vllm_base_url=_clean_base_url(_get("VLLM_BASE_URL")),
        embedding_backend=_get("EMBEDDING_BACKEND", "local").lower(),
        embedding_model=_get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        embedding_dim=_num("EMBEDDING_DIM", 384, int),
        embedding_base_url=_get("EMBEDDING_BASE_URL"),
        pinecone_index=_get("PINECONE_INDEX", "annual-reports"),
        pinecone_cloud=_get("PINECONE_CLOUD", "aws"),
        pinecone_region=_get("PINECONE_REGION", "us-east-1"),
        top_k=_num("TOP_K", 8, int),
        min_score=_num("MIN_SCORE", 0.30, float),
        chunk_tokens=_num("CHUNK_TOKENS", 350, int),
        table_chunk_tokens=_num("TABLE_CHUNK_TOKENS", 400, int),
        context_tokens=_num("CONTEXT_TOKENS", 6000, int),
        table_boost=_num("TABLE_BOOST", 1.5, float),
        query_rewrite=_get("QUERY_REWRITE", "false").lower() == "true",
        max_upload_mb=_num("MAX_UPLOAD_MB", 100, int),
        data_dir=ROOT / _get("DATA_DIR", "data"),
        app_port=_num("APP_PORT", 8000, int),
        app_host=_get("APP_HOST", "127.0.0.1"),
        llm_max_tokens=_num("LLM_MAX_TOKENS", 1500, int),
        llm_timeout=_num("LLM_TIMEOUT_SECONDS", 300, int),
        embedding_batch_size=_num("EMBEDDING_BATCH_SIZE", 0, int),
        chunk_overlap_tokens=_num("CHUNK_OVERLAP_TOKENS", 80, int),
        bm25_gate_score=_num("BM25_GATE_SCORE", 15.0, float),
        statement_boost=_num("STATEMENT_BOOST", 1.4, float),
        scope_boost=_num("SCOPE_BOOST", 1.3, float),
        extract_stall_seconds=_num("EXTRACT_STALL_SECONDS", 240, int),
        extract_max_attempts=_num("EXTRACT_MAX_ATTEMPTS", 14, int),
        question_max_chars=_num("QUESTION_MAX_CHARS", 2000, int),
        base_urls={p: _clean_base_url(_get(f"{p.upper()}_BASE_URL"), p) for p in ("openai", "anthropic", "gemini")},
        models={"vllm": _get("VLLM_MODEL"), "openai": _get("OPENAI_MODEL"),
                "gemini": _get("GEMINI_MODEL"), "anthropic": _get("ANTHROPIC_MODEL")},
        keys={
            "VLLM_API_KEY": _get("VLLM_API_KEY"),
            "OPENAI_API_KEY": _get("OPENAI_API_KEY"),
            "GEMINI_API_KEY": _get("GEMINI_API_KEY"),
            "ANTHROPIC_API_KEY": _get("ANTHROPIC_API_KEY"),
            "EMBEDDING_API_KEY": _get("EMBEDDING_API_KEY"),
            "PINECONE_API_KEY": _get("PINECONE_API_KEY"),
        },
    )
    if validate:
        problems = check(s)
        if problems:
            raise ConfigError("Configuration problems:\n  - " + "\n  - ".join(problems))
    return s


def check(s):
    p = []
    if s.llm_provider not in PROVIDERS:
        p.append(f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)} (got {s.llm_provider!r})")
        return p
    if not s.usable_providers():
        p.append("No LLM API key found. Set at least one of OPENAI_API_KEY, ANTHROPIC_API_KEY or GEMINI_API_KEY "
                 "in .env (or, for a vLLM server, VLLM_BASE_URL + VLLM_API_KEY + LLM_MODEL)")
    elif s.has_key("vllm") and s.default_provider() == "vllm" and not s.llm_model:
        p.append("LLM_MODEL is empty (the model name served by your vLLM server)")
    must_be_positive = {
        "MAX_UPLOAD_MB": s.max_upload_mb, "TOP_K": s.top_k, "APP_PORT": s.app_port,
        "LLM_MAX_TOKENS": s.llm_max_tokens, "LLM_TIMEOUT_SECONDS": s.llm_timeout,
        "EXTRACT_STALL_SECONDS": s.extract_stall_seconds, "EXTRACT_MAX_ATTEMPTS": s.extract_max_attempts,
        "QUESTION_MAX_CHARS": s.question_max_chars, "CONTEXT_TOKENS": s.context_tokens,
    }
    for name, value in must_be_positive.items():
        if value <= 0:
            p.append(f"{name} must be greater than 0 (got {value})")
    if s.embedding_batch_size < 0 or s.chunk_overlap_tokens < 0:
        p.append("EMBEDDING_BATCH_SIZE and CHUNK_OVERLAP_TOKENS cannot be negative")
    for name, url in s.base_urls.items():
        if url and not url.startswith(("http://", "https://")):
            p.append(f"{name.upper()}_BASE_URL must start with http:// or https:// (got {url!r})")
    if s.embedding_backend not in EMBEDDING_BACKENDS:
        p.append(f"EMBEDDING_BACKEND must be one of {', '.join(EMBEDDING_BACKENDS)}")
    elif s.embedding_backend == "vllm":
        if not s.embedding_base_url:
            p.append("EMBEDDING_BASE_URL is empty but EMBEDDING_BACKEND=vllm")
        if not s.key("EMBEDDING_API_KEY"):
            p.append("EMBEDDING_API_KEY is empty but EMBEDDING_BACKEND=vllm")
    if not s.key("PINECONE_API_KEY"):
        p.append("PINECONE_API_KEY is empty")
    if s.chunk_tokens < 100 or s.table_chunk_tokens < s.chunk_tokens:
        p.append("CHUNK_TOKENS must be >= 100 and TABLE_CHUNK_TOKENS >= CHUNK_TOKENS")
    if s.context_tokens > s.llm_max_context * 0.75:
        p.append(
            f"CONTEXT_TOKENS ({s.context_tokens}) exceeds 75% of LLM_MAX_CONTEXT "
            f"({s.llm_max_context}); lower it or raise LLM_MAX_CONTEXT"
        )
    return p
