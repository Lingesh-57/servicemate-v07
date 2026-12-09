import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


@dataclass
class Settings:
    provider_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    api_key: str = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY", "")
    primary_model: str = os.getenv("PRIMARY_MODEL", "llama-3.3-70b-versatile")
    alt_model: str = os.getenv("ALT_MODEL", "llama-3.1-8b-instant")
    prompt_path: str = os.getenv("PROMPT_PATH", "prompts/system_prompt_v1.txt")
    db_path: str = os.getenv("DB_PATH", "data/synthetic_db.json")
    memory_path: str = os.getenv("MEMORY_PATH", "data/long_term_memory.json")
    log_path: str = os.getenv("LOG_PATH", "logs/agent_trace.jsonl")
    max_context_tokens: int = int(os.getenv("MAX_CONTEXT_TOKENS", "3000"))
    reserved_reply_tokens: int = int(os.getenv("RESERVED_REPLY_TOKENS", "400"))
    max_react_steps: int = int(os.getenv("MAX_REACT_STEPS", "5"))
    default_temperature: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.2"))


def load_settings() -> Settings:
    return Settings()
