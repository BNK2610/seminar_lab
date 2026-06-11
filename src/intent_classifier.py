from __future__ import annotations

import json
import re

from src.llm_client import OpenAIChatClient
from src.schema import ClassifiedIntent, Intent


INTENT_DESCRIPTIONS = {
    Intent.ASK_REASON: "Hỏi lý do vì sao học phần hoặc lộ trình được khuyến nghị.",
    Intent.ASK_PAGE_CONTENT: "Hỏi nội dung đang hiển thị trên trang khuyến nghị.",
    Intent.ASK_BENEFIT: "Hỏi lợi ích hoặc kỹ năng đạt được từ học phần.",
    Intent.ASK_RELATION: "Hỏi quan hệ, sự giống/khác hoặc liên kết giữa các học phần.",
    Intent.ASK_ADDITIONAL_INFO: "Hỏi thêm thông tin mô tả về học phần.",
    Intent.ASK_STUDENT_CONTEXT_RELATION: "Hỏi học phần liên quan thế nào tới mục tiêu/hồ sơ sinh viên.",
    Intent.ASK_PREREQUISITE: "Hỏi học phần cần học trước hoặc kiến thức nền.",
    Intent.OTHER: "Câu hỏi ngoài phạm vi giải thích khuyến nghị học tập.",
}


class IntentClassifier:
    def classify(self, question: str) -> ClassifiedIntent:
        normalized = _normalize(question)
        scores: dict[Intent, float] = {
            Intent.ASK_REASON: _score(normalized, ["vì sao", "tại sao", "lý do", "why", "khuyến nghị", "recommend"]),
            Intent.ASK_PREREQUISITE: _score(normalized, ["tiên quyết", "học trước", "cần học gì trước", "prerequisite", "nền tảng"]),
            Intent.ASK_BENEFIT: _score(normalized, ["giúp gì", "lợi ích", "đạt được", "kỹ năng", "học được gì", "benefit"]),
            Intent.ASK_RELATION: _score(normalized, ["liên quan", "giống", "khác", "so sánh", "quan hệ", "relation"]),
            Intent.ASK_STUDENT_CONTEXT_RELATION: _score(normalized, ["mục tiêu", "hồ sơ", "em", "của tôi", "phù hợp", "career", "goal"]),
            Intent.ASK_PAGE_CONTENT: _score(normalized, ["trang", "hiển thị", "lộ trình", "danh sách", "page"]),
            Intent.ASK_ADDITIONAL_INFO: _score(normalized, ["mô tả", "thông tin", "nói thêm", "giới thiệu", "about"]),
        }
        best_intent, best_score = max(scores.items(), key=lambda item: item[1])
        if best_score <= 0:
            return ClassifiedIntent(Intent.OTHER, 0.9, "Không khớp keyword của các intent được hỗ trợ.")
        needs_confirmation = 0 < best_score < 0.45
        return ClassifiedIntent(
            intent=best_intent,
            confidence=min(best_score, 0.95),
            reason=f"Matched local rule keywords for {best_intent.value}.",
            needs_confirmation=needs_confirmation,
        )


class OpenAIIntentClassifier:
    def __init__(self, llm_client: OpenAIChatClient):
        self.llm_client = llm_client

    def classify(self, question: str) -> ClassifiedIntent:
        labels = "\n".join(f"- {intent.value}: {desc}" for intent, desc in INTENT_DESCRIPTIONS.items())
        prompt = f"""
Phân loại câu hỏi của sinh viên vào đúng một intent.

Các intent:
{labels}

Chỉ trả về JSON hợp lệ:
{{"intent": "...", "confidence": 0.0, "reason": "...", "needs_confirmation": false}}

Câu hỏi: {question}
"""
        raw = self.llm_client.complete_system_user(
            system="Bạn là bộ phân loại intent nghiêm ngặt cho chatbot giải thích khuyến nghị học tập.",
            user=prompt,
            temperature=0,
        )
        try:
            data = json.loads(_json_object(raw))
            intent = Intent(data.get("intent", Intent.OTHER.value))
            return ClassifiedIntent(
                intent=intent,
                confidence=float(data.get("confidence", 0.5)),
                reason=str(data.get("reason", "OpenAI intent classifier")),
                needs_confirmation=bool(data.get("needs_confirmation", False)),
            )
        except Exception:
            return IntentClassifier().classify(question)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _score(text: str, keywords: list[str]) -> float:
    hits = sum(1 for keyword in keywords if keyword in text)
    if hits == 0:
        return 0.0
    return min(0.35 + hits * 0.2, 0.95)


def _json_object(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found")
    return text[start : end + 1]
