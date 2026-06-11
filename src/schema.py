from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Intent(str, Enum):
    ASK_REASON = "ask_reason"
    ASK_PAGE_CONTENT = "ask_page_content"
    ASK_BENEFIT = "ask_benefit"
    ASK_RELATION = "ask_relation"
    ASK_ADDITIONAL_INFO = "ask_additional_info"
    ASK_STUDENT_CONTEXT_RELATION = "ask_student_context_relation"
    ASK_PREREQUISITE = "ask_prerequisite"
    OTHER = "other"


class DialogueState(str, Enum):
    NORMAL = "normal"
    CONFIRM_INTENT = "confirm_intent"
    REPHRASE_REQUEST = "rephrase_request"
    ANSWERING = "answering"
    MENTOR_SUGGESTED = "mentor_suggested"
    MENTOR_REQUESTED = "mentor_requested"
    GROUP_CHAT = "group_chat"


@dataclass(frozen=True)
class ClassifiedIntent:
    intent: Intent
    confidence: float
    reason: str
    needs_confirmation: bool = False


@dataclass
class DialogueDecision:
    state: DialogueState
    should_answer: bool
    message: str
    classified_intent: ClassifiedIntent


@dataclass
class KGNode:
    id: str
    type: str
    name: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class KGEdge:
    source: str
    relation: str
    target: str
    source_name: str
    target_name: str
    target_type: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class CourseContext:
    course: KGNode
    intent: Intent
    related_edges: list[KGEdge]
    student_profile: dict[str, Any] | None = None
    recommended_path: list[KGNode] = field(default_factory=list)
    missing_prerequisites: list[KGNode] = field(default_factory=list)


@dataclass
class ChatTurn:
    role: str
    content: str
