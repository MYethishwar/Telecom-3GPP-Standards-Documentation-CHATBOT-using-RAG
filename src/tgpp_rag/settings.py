"""Central configuration.

Everything the app needs to know at startup lives here, loaded from
environment variables (and `.env` in local dev) via pydantic-settings.
Nested groups use the `TGPP_<GROUP>__<FIELD>` convention, e.g.
`TGPP_QDRANT__URL`. This is the only module allowed to call `os.environ`
directly — every other module receives a `Settings` instance instead of
reading the environment itself, so tests can override config without
monkeypatching globals.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Each nested settings group below is itself a `BaseSettings` subclass, not
# a plain `BaseModel` -- which matters more than it looks. `Settings`'s
# `env_nested_delimiter="__"` only resolves nested fields from *its own*
# env source (vars actually prefixed "TGPP_" with no group prefix), which
# never matches our "TGPP_<GROUP>__<FIELD>" naming. So every nested field
# instead falls through to its `default_factory`, which constructs that
# group's `BaseSettings` class fresh -- and a fresh `BaseSettings` always
# self-loads from *its own* `model_config`, independent of the parent.
# Without `env_file=_ENV_FILE` repeated on every one of them, a value that
# exists only in `.env` (not a real process env var) would silently never
# reach `LLMSettings`, `QdrantSettings`, etc. -- only true OS environment
# variables would. Docker's `env_file:` directive happens to hide this
# because it promotes `.env` into real process env vars before the app
# starts; running locally via `.env` directly does not.
_ENV_FILE = ".env"


class LLMProviderName(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TGPP_LLM__", env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    provider: LLMProviderName = LLMProviderName.ANTHROPIC
    model: str = "claude-opus-5"
    judge_model: str | None = None
    max_output_tokens: int = 2048
    request_timeout_s: float = 60.0
    # low | medium | high | xhigh | max. Grounded extractive QA doesn't need
    # the deepest reasoning tier -- "medium" is the documented cost/quality
    # balance point, and we'd rather spend the budget on cross-checking
    # (verification, below) than on generation depth.
    effort: str = "medium"

    # Claude Opus 5's safety classifiers can decline security-adjacent
    # questions outright (stop_reason="refusal") -- TS 33.501 key derivation
    # and AKA procedures are exactly the kind of content that occasionally
    # trips them even though the request is benign. When enabled, a refusal
    # is retried server-side against a fallback model in the same call.
    enable_refusal_fallback: bool = True
    refusal_fallback_model: str = "claude-opus-4-8"

    ollama_base_url: str = "http://localhost:11434"
    # CPU-bound local inference is a different latency regime from a hosted
    # API -- found by running this against a real 3B model on a CPU-only
    # machine, where the shared 60s `request_timeout_s` (tuned for
    # Anthropic/OpenAI) timed out on a single question before the model
    # finished generating. Ollama gets its own, more generous default
    # rather than raising the shared one, since the hosted providers don't
    # need it.
    ollama_request_timeout_s: float = 300.0


class QdrantSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TGPP_QDRANT__", env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    url: str = "http://localhost:6333"
    api_key: str | None = None
    collection: str = "tgpp_clauses"

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_env_value_means_unset(cls, value: str | None) -> str | None:
        # `TGPP_QDRANT__API_KEY=` in `.env` (present, empty) parses to `""`,
        # not the `None` default -- and `QdrantClient` warns about an
        # "insecure connection" for a falsy-but-not-None key. A local
        # Qdrant with no auth configured is the documented default setup
        # (see docker-compose.yml), so treat blank the same as absent.
        return value or None


class ModelSettings(BaseSettings):
    """Local model checkpoints. All three run on-device -- no API cost,
    reproducible, and the whole retrieval+verification path still works
    with zero LLM API keys configured."""

    model_config = SettingsConfigDict(
        env_prefix="TGPP_MODELS__", env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    embedding: str = "BAAI/bge-base-en-v1.5"
    reranker: str = "BAAI/bge-reranker-base"
    nli: str = "cross-encoder/nli-deberta-v3-base"
    device: str = "cpu"
    embedding_dim: int = 768  # bge-base-en-v1.5 output width


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TGPP_RETRIEVAL__", env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    candidates_per_arm: int = 24  # top-k pulled from each of dense/sparse before fusion
    rerank_top_k: int = 6  # chunks kept after cross-encoder rerank
    rrf_k: int = 60  # RRF damping constant (standard default from the TREC literature)
    min_rerank_score: float = 0.15  # below this, evidence is "weak" -> abstain
    min_evidence_chunks: int = 1  # need at least this many chunks above the score floor
    expand_to_parent_clause: bool = True


class VerifySettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TGPP_VERIFY__", env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    min_entailment: float = 0.5
    judge_enabled: bool = False
    judge_band_low: float = 0.35
    judge_band_high: float = 0.75


class APISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TGPP_API__", env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    default_top_k: int = 6


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    llm: LLMSettings = Field(default_factory=LLMSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    verify: VerifySettings = Field(default_factory=VerifySettings)
    api: APISettings = Field(default_factory=APISettings)

    log_level: str = "INFO"
    log_json: bool = True

    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")

    @field_validator("anthropic_api_key", "openai_api_key", mode="before")
    @classmethod
    def _blank_key_means_unset(cls, value: str | None) -> str | None:
        # `.env.example` ships both key variables present but empty, so a
        # bare `cp .env.example .env` parses them to `""`, not `None`.
        # Passing `api_key=""` to a provider SDK disables its normal
        # environment/credential-profile fallback -- blank must mean
        # "nothing configured here", not "use this empty string".
        return value or None


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton. `lru_cache` makes this cheap to call
    from anywhere instead of threading a `Settings` object through every
    function signature -- tests that need different config construct
    `Settings(...)` directly and pass it explicitly."""
    return Settings()
