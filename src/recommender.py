from __future__ import annotations

from dataclasses import dataclass

from src.neo4j_repository import Neo4jRepository
from src.schema import KGNode


@dataclass(frozen=True)
class RecommendationItem:
    course: KGNode
    score: float
    reasons: list[str]
    missing_prerequisites: list[KGNode]


class LearningPathRecommender:
    """A transparent KG-based recommender for demo purposes.

    This is deliberately simple and explainable: it scores courses from KG
    relations instead of hardcoding a path in app logic.
    """

    def __init__(self, repository: Neo4jRepository):
        self.repository = repository

    def recommend(self, profile: dict, limit: int = 6) -> list[RecommendationItem]:
        completed = set(profile.get("current_courses_completed", []))
        target_goals = set(profile.get("target_goals", []))
        known_skills = set(profile.get("known_skills", []))
        courses = [course for course in self.repository.list_nodes_by_type("Course") if course.id not in completed]
        items = [self._score_course(course, completed, target_goals, known_skills) for course in courses]
        useful = [item for item in items if item.score > 0]
        useful.sort(key=lambda item: (item.score, -len(item.missing_prerequisites)), reverse=True)
        return useful[:limit]

    def _score_course(
        self,
        course: KGNode,
        completed: set[str],
        target_goals: set[str],
        known_skills: set[str],
    ) -> RecommendationItem:
        reasons: list[str] = []
        score = 0.0

        supports = self.repository.get_related_edges(course.id, relations=["supports_goal"], direction="out")
        for edge in supports:
            if edge.target in target_goals:
                score += 4.0
                reasons.append(f"Hỗ trợ mục tiêu: {edge.target_name}")

        teaches = self.repository.get_related_edges(course.id, relations=["teaches"], direction="out")
        new_skills = [edge for edge in teaches if edge.target not in known_skills]
        if new_skills:
            score += min(len(new_skills), 4) * 0.6
            skill_names = ", ".join(edge.target_name for edge in new_skills[:4])
            reasons.append(f"Bổ sung kỹ năng mới: {skill_names}")

        prereq_edges = self.repository.get_related_edges(course.id, relations=["requires"], direction="out")
        missing_ids = [edge.target for edge in prereq_edges if edge.target not in completed]
        missing_prerequisites = self.repository.get_many_nodes(missing_ids)
        if prereq_edges:
            readiness = 1 - (len(missing_prerequisites) / len(prereq_edges))
            score += readiness * 2.0
            if readiness == 1:
                reasons.append("Các học phần tiên quyết chính đã được hoàn thành.")
            elif readiness > 0:
                missing = ", ".join(node.name for node in missing_prerequisites)
                reasons.append(f"Còn thiếu một phần tiên quyết: {missing}")
            else:
                missing = ", ".join(node.name for node in missing_prerequisites)
                reasons.append(f"Cần chuẩn bị tiên quyết trước: {missing}")
        else:
            score += 0.5
            reasons.append("Không có tiên quyết trực tiếp trong KG.")

        prepares = self.repository.get_related_edges(course.id, relations=["prepares_for"], direction="out")
        if prepares:
            score += min(len(prepares), 2) * 0.5
            next_courses = ", ".join(edge.target_name for edge in prepares[:2])
            reasons.append(f"Làm nền cho học phần tiếp theo: {next_courses}")

        if not reasons:
            reasons.append("Chưa có đủ quan hệ KG để khuyến nghị mạnh học phần này.")

        return RecommendationItem(course=course, score=round(score, 2), reasons=reasons, missing_prerequisites=missing_prerequisites)
