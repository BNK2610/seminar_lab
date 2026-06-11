from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.config import get_settings
from src.context_builder import ContextBuilder
from src.json_loader import load_profiles
from src.neo4j_repository import Neo4jRepository
from src.prompt_builder import PromptBuilder
from src.schema import Intent


def main() -> None:
    settings = get_settings()
    profiles = load_profiles(settings.student_profiles_path)
    profile = profiles[0]
    course_id = profile["recommended_path"][0]

    repo = Neo4jRepository(settings)
    try:
        repo.verify()
        context = ContextBuilder(repo).build(course_id, Intent.ASK_REASON, student_profile=profile)
        prompt = PromptBuilder().build_user_prompt(
            "Vì sao em được khuyến nghị học học phần này?",
            context,
            history=[],
        )
        print(f"Course: {context.course.name}")
        print(f"Edges: {len(context.related_edges)}")
        print("Prompt preview:")
        print(prompt[:2000])
    finally:
        repo.close()


if __name__ == "__main__":
    main()
