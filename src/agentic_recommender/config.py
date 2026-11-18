from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REC_", env_file=".env", extra="ignore")

    category: str = "Sports_and_Outdoors"
    data_dir: str = "data"

    # LLMs (provider-agnostic via init_chat_model)
    strong_model: str = "anthropic:claude-sonnet-5-5"  # reranker, explainer
    fast_model: str = "anthropic:claude-haiku-5-5"  # parser, planner

    # Pipeline limits
    fusion_candidates: int = 100
    rerank_candidates: int = 30
    max_critic_attempts: int = 2
    clarify_threshold: float = 0.4


def get_settings() -> Settings:
    return Settings()
