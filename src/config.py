from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
import os


BASE_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = BASE_DIR / ".env"


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_model: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str
    kg_json_path: Path
    student_profiles_path: Path
    clear_neo4j_before_import: bool
    openai_intent_classifier: bool


def get_settings() -> Settings:
    load_dotenv(ENV_PATH, override=True)
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
        kg_json_path=Path(os.getenv("KG_JSON_PATH", "data/kg_ai_uet_demo.json")),
        student_profiles_path=Path(os.getenv("STUDENT_PROFILES_PATH", "data/demo_student_profiles.json")),
        clear_neo4j_before_import=_bool_env("CLEAR_NEO4J_BEFORE_IMPORT", False),
        openai_intent_classifier=_bool_env("OPENAI_INTENT_CLASSIFIER", False),
    )
