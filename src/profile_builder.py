from __future__ import annotations

import json
from dataclasses import dataclass

from src.llm_client import OpenAIChatClient
from src.neo4j_repository import Neo4jRepository
from src.prompt_templates import load_prompt
from src.schema import KGNode


@dataclass(frozen=True)
class ProfileBuildResult:
    profile: dict
    raw_extraction: dict


class LearnerProfileBuilder:
    def __init__(self, repository: Neo4jRepository, llm_client: OpenAIChatClient | None = None):
        self.repository = repository
        self.llm_client = llm_client

    def build(self, learner_context: str) -> ProfileBuildResult:
        goals = self.repository.list_nodes_by_type("Goal")
        skills = self.repository.list_nodes_by_type("Skill")
        courses = self.repository.list_nodes_by_type("Course")
        if self.llm_client:
            extracted = self._extract_with_llm(learner_context, goals, skills, courses)
        else:
            extracted = self._extract_with_overlap(learner_context, goals, skills, courses)

        profile = {
            "id": "student_custom_context",
            "name": extracted.get("name") or "Sinh viên nhập ngữ cảnh",
            "persona": learner_context.strip(),
            "current_courses_completed": extracted.get("current_courses_completed", []),
            "known_skills": extracted.get("known_skills", []),
            "target_goals": extracted.get("target_goals", []),
            "recommended_path": [],
            "recommendation_rationale": extracted.get(
                "recommendation_rationale",
                "Hồ sơ được tạo từ ngữ cảnh người học nhập vào.",
            ),
            "source": "free_text_context",
        }
        return ProfileBuildResult(profile=profile, raw_extraction=extracted)

    def _extract_with_llm(
        self,
        learner_context: str,
        goals: list[KGNode],
        skills: list[KGNode],
        courses: list[KGNode],
    ) -> dict:
        prompt = load_prompt("profile_extraction.txt").format(
            goals=_format_options(goals),
            skills=_format_options(skills),
            courses=_format_options(courses),
            learner_context=learner_context,
        )
        raw = self.llm_client.complete_system_user(
            system="Bạn là bộ trích xuất learner profile. Chỉ trả về JSON hợp lệ.",
            user=prompt,
            temperature=0,
            max_tokens=700,
        )
        data = _json_object(raw)
        allowed_goals = {node.id for node in goals}
        allowed_skills = {node.id for node in skills}
        allowed_courses = {node.id for node in courses}
        return {
            "name": str(data.get("name") or "Sinh viên nhập ngữ cảnh"),
            "target_goals": _filter_ids(data.get("target_goals", []), allowed_goals),
            "known_skills": _filter_ids(data.get("known_skills", []), allowed_skills),
            "current_courses_completed": _filter_ids(data.get("current_courses_completed", []), allowed_courses),
            "recommendation_rationale": str(data.get("recommendation_rationale") or ""),
        }

    def _extract_with_overlap(
        self,
        learner_context: str,
        goals: list[KGNode],
        skills: list[KGNode],
        courses: list[KGNode],
    ) -> dict:
        text = _norm(learner_context)
        target_goals = [node.id for node in goals if _norm(node.name) in text]
        known_skills = [node.id for node in skills if _norm(node.name) in text]
        completed = [
            node.id
            for node in courses
            if _norm(node.name) in text and any(word in text for word in ["đã học", "biết", "hoàn thành", "học xong"])
        ]
        return {
            "name": "Sinh viên nhập ngữ cảnh",
            "target_goals": target_goals[:3],
            "known_skills": known_skills[:8],
            "current_courses_completed": completed[:5],
            "recommendation_rationale": "Hồ sơ được suy luận bằng đối sánh từ khóa vì chưa dùng OpenAI cho bước trích xuất.",
        }


def _format_options(nodes: list[KGNode]) -> str:
    return "\n".join(f"- {node.id}: {node.name}" for node in nodes)


def _json_object(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response")
    return json.loads(text[start : end + 1])


def _filter_ids(values: list[str], allowed: set[str]) -> list[str]:
    return [value for value in values if value in allowed]


def _norm(text: str) -> str:
    return " ".join(str(text).strip().lower().split())
