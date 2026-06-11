from __future__ import annotations

from collections import defaultdict

from src.prompt_templates import load_prompt
from src.schema import ChatTurn, CourseContext, Intent


INTENT_TASKS = {
    Intent.ASK_REASON: "Giải thích vì sao học phần này được khuyến nghị trong lộ trình học.",
    Intent.ASK_PAGE_CONTENT: "Giải thích nội dung học phần và vị trí của nó trong trang/lộ trình khuyến nghị.",
    Intent.ASK_BENEFIT: "Giải thích lợi ích và kỹ năng sinh viên có thể đạt được từ học phần.",
    Intent.ASK_RELATION: "Giải thích quan hệ giữa học phần này với các học phần/chủ đề liên quan.",
    Intent.ASK_ADDITIONAL_INFO: "Cung cấp thêm thông tin có kiểm soát về học phần.",
    Intent.ASK_STUDENT_CONTEXT_RELATION: "Giải thích học phần liên quan thế nào tới ngữ cảnh và mục tiêu của sinh viên.",
    Intent.ASK_PREREQUISITE: "Giải thích các học phần hoặc kỹ năng nên học trước.",
}


class PromptBuilder:
    def system_prompt(self) -> str:
        return load_prompt("chatbot_system.txt")

    def build_user_prompt(
        self,
        question: str,
        context: CourseContext,
        history: list[ChatTurn] | None = None,
    ) -> str:
        task = INTENT_TASKS.get(
            context.intent,
            "Trả lời câu hỏi trong phạm vi giải thích khuyến nghị học tập.",
        )
        return load_prompt("course_answer_user.txt").format(
            context=self._format_context(context),
            history=self._format_history(history or []),
            task=task,
            question=question,
        )

    def _format_context(self, context: CourseContext) -> str:
        course = context.course
        props = course.properties
        lines = [
            f"- Học phần đang xét: {course.name}",
            f"- Mã học phần: {props.get('code', 'không có')}",
            f"- Số tín chỉ: {props.get('credits', 'không có')}",
            f"- Học kỳ dự kiến: {props.get('semester', 'không có')}",
            f"- Loại học phần: {props.get('course_type', 'không có')}",
            f"- Mô tả: {props.get('description', 'không có')}",
        ]

        if context.student_profile:
            profile = context.student_profile
            lines.extend(
                [
                    "",
                    "Ngữ cảnh học tập:",
                    f"- Tên: {profile.get('name')}",
                    f"- Mô tả: {profile.get('persona')}",
                    f"- Lý do khuyến nghị tổng quát: {profile.get('recommendation_rationale')}",
                    f"- Target goals: {profile.get('target_goals', [])}",
                    f"- Known skills: {profile.get('known_skills', [])}",
                    f"- Completed courses: {profile.get('current_courses_completed', [])}",
                ]
            )
            if context.recommended_path:
                path = " -> ".join(node.name for node in context.recommended_path)
                lines.append(f"- Lộ trình được khuyến nghị: {path}")
            if context.missing_prerequisites:
                missing = ", ".join(node.name for node in context.missing_prerequisites)
                lines.append(f"- Tiên quyết còn thiếu với học phần này: {missing}")

        grouped: dict[str, list[str]] = defaultdict(list)
        for edge in context.related_edges:
            evidence = edge.properties.get("evidence", "")
            confidence = edge.properties.get("confidence", "")
            detail = f"{edge.source_name} --{edge.relation}--> {edge.target_name}"
            if evidence:
                detail += f" | bằng chứng: {evidence}"
            if confidence != "":
                detail += f" | confidence: {confidence}"
            grouped[edge.relation].append(detail)

        lines.append("")
        lines.append("Quan hệ từ Knowledge Graph:")
        if not grouped:
            lines.append("- Không tìm thấy quan hệ phù hợp với intent.")
        for relation, details in grouped.items():
            lines.append(f"- {relation}:")
            for detail in details[:12]:
                lines.append(f"  + {detail}")
        return "\n".join(lines)

    def _format_history(self, history: list[ChatTurn]) -> str:
        if not history:
            return "- Không có."
        return "\n".join(f"- {turn.role}: {turn.content}" for turn in history)
