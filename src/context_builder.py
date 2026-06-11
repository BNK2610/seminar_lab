from __future__ import annotations

from src.neo4j_repository import Neo4jRepository
from src.schema import CourseContext, Intent, KGNode


INTENT_RELATIONS: dict[Intent, list[str]] = {
    Intent.ASK_REASON: ["requires", "teaches", "supports_goal", "prepares_for", "belongs_to_topic"],
    Intent.ASK_PAGE_CONTENT: ["belongs_to_topic", "teaches", "requires"],
    Intent.ASK_BENEFIT: ["teaches", "supports_goal", "contributes_to"],
    Intent.ASK_RELATION: ["similar_to", "prepares_for", "requires", "belongs_to_topic"],
    Intent.ASK_ADDITIONAL_INFO: ["belongs_to_topic", "teaches", "requires", "supports_goal"],
    Intent.ASK_STUDENT_CONTEXT_RELATION: ["supports_goal", "requires", "teaches", "prepares_for"],
    Intent.ASK_PREREQUISITE: ["requires"],
    Intent.OTHER: [],
}


class ContextBuilder:
    def __init__(self, repository: Neo4jRepository):
        self.repository = repository

    def build(
        self,
        course_id: str,
        intent: Intent,
        student_profile: dict | None = None,
    ) -> CourseContext:
        course = self.repository.get_node(course_id)
        if not course:
            raise ValueError(f"Course not found in Neo4j: {course_id}")

        relations = INTENT_RELATIONS.get(intent, [])
        related_edges = self.repository.get_related_edges(course_id, relations=relations, direction="both")
        recommended_path = self._recommended_path(student_profile)
        missing_prerequisites = self._missing_prerequisites(course_id, student_profile)
        return CourseContext(
            course=course,
            intent=intent,
            related_edges=related_edges,
            student_profile=student_profile,
            recommended_path=recommended_path,
            missing_prerequisites=missing_prerequisites,
        )

    def _recommended_path(self, student_profile: dict | None) -> list[KGNode]:
        if not student_profile:
            return []
        return self.repository.get_many_nodes(student_profile.get("recommended_path", []))

    def _missing_prerequisites(self, course_id: str, student_profile: dict | None) -> list[KGNode]:
        if not student_profile:
            return []
        completed = set(student_profile.get("current_courses_completed", []))
        prereq_edges = self.repository.get_related_edges(course_id, relations=["requires"], direction="out")
        missing_ids = [edge.target for edge in prereq_edges if edge.target not in completed]
        return self.repository.get_many_nodes(missing_ids)
