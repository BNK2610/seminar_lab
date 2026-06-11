from __future__ import annotations

from dataclasses import dataclass

from src.schema import ClassifiedIntent, DialogueDecision, DialogueState, Intent


@dataclass
class DialogueSession:
    state: DialogueState = DialogueState.NORMAL
    unclear_turns: int = 0
    mentor_requested: bool = False


class DialogueManager:
    def decide(self, classified: ClassifiedIntent, session: DialogueSession) -> DialogueDecision:
        if session.mentor_requested:
            return DialogueDecision(
                state=DialogueState.GROUP_CHAT,
                should_answer=False,
                message="Mentor đã tham gia phiên hỗ trợ. Bạn có thể hỏi mentor hoặc gọi bot bằng @bot.",
                classified_intent=classified,
            )

        if classified.intent == Intent.OTHER:
            session.unclear_turns += 1
            if session.unclear_turns >= 3:
                session.state = DialogueState.MENTOR_SUGGESTED
                return DialogueDecision(
                    state=session.state,
                    should_answer=False,
                    message="Câu hỏi này nằm ngoài phạm vi giải thích khuyến nghị học tập. Mình đề xuất chuyển sang mentor.",
                    classified_intent=classified,
                )
            session.state = DialogueState.REPHRASE_REQUEST
            return DialogueDecision(
                state=session.state,
                should_answer=False,
                message="Mình chưa chắc câu hỏi thuộc phạm vi được hỗ trợ. Bạn có thể hỏi về lý do khuyến nghị, tiên quyết, kỹ năng đạt được hoặc quan hệ giữa các học phần.",
                classified_intent=classified,
            )

        if classified.needs_confirmation:
            session.state = DialogueState.CONFIRM_INTENT
            return DialogueDecision(
                state=session.state,
                should_answer=False,
                message=f"Mình hiểu bạn đang hỏi theo intent `{classified.intent.value}`. Bạn có thể diễn đạt rõ hơn học phần hoặc mục tiêu muốn hỏi không?",
                classified_intent=classified,
            )

        session.unclear_turns = 0
        session.state = DialogueState.ANSWERING
        return DialogueDecision(
            state=session.state,
            should_answer=True,
            message="Intent hợp lệ, chuyển sang truy xuất KG context.",
            classified_intent=classified,
        )

    def request_mentor(self, session: DialogueSession) -> None:
        session.mentor_requested = True
        session.state = DialogueState.MENTOR_REQUESTED
