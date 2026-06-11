# KG Design Notes for Seminar Demo

This mini knowledge graph is designed for a Vietnamese demo of an LLM chatbot with KG contextualization for learning recommendation explainability.

## Files

- `data/kg_ai_uet_demo.json`: main knowledge graph.
- `data/demo_student_profiles.json`: demo student profiles and recommended paths.

## Design Scope

The KG is intentionally compact but dense:

- Course backbone: UET AI curriculum.
- Semantic enrichment: curated skills, topics, career goals and PLO links.
- Main use case: explain why a course/path is recommended to a student.

The KG is not meant to be a full curriculum database. It is meant to support the core paper idea:

```text
user question -> intent -> KG context retrieval -> prompt context -> GPT-4o answer
```

## Node Types

- `Program`: the whole AI undergraduate program.
- `Course`: courses in the AI curriculum.
- `Skill`: technical or academic skills.
- `Topic`: domain area used for grouping courses.
- `Goal`: student/career learning goal.
- `PLO`: program learning outcome.

## Relation Types

- `contains_course`: program includes a course.
- `requires`: course has a prerequisite course.
- `belongs_to_topic`: course is part of a topic.
- `teaches`: course teaches a skill.
- `prepares_for`: course prepares for a later course.
- `similar_to`: course is semantically similar to another course.
- `supports_goal`: course supports a student/career goal.
- `contributes_to`: course contributes to a PLO.

## Intent-To-Relation Mapping

Use this mapping in your context builder:

| Intent | Useful Relations |
|---|---|
| `ask_reason` | `requires`, `teaches`, `supports_goal`, `prepares_for`, `belongs_to_topic` |
| `ask_prerequisite` | `requires` |
| `ask_benefit` | `teaches`, `supports_goal`, `contributes_to` |
| `ask_relation` | `similar_to`, `prepares_for`, `requires`, `belongs_to_topic` |
| `ask_additional_info` | Course metadata, `belongs_to_topic`, `teaches` |
| `ask_student_context_relation` | profile known skills, target goals, `supports_goal`, missing prerequisites |
| `other` | no KG answer; suggest mentor fallback |

## Recommended Demo Questions

Use these questions to show different parts of the KG:

```text
Vì sao em được khuyến nghị học Học máy?
Môn Mô hình ngôn ngữ lớn và ứng dụng cần học gì trước?
Xử lý ngôn ngữ tự nhiên giúp gì cho mục tiêu trở thành kỹ sư NLP?
Học sâu liên quan thế nào đến Trí tuệ nhân tạo tạo sinh?
Nếu em muốn xây dựng hệ thống RAG thì nên học các môn nào?
Hệ thống khuyến nghị giống hay khác Mô hình ngôn ngữ lớn và ứng dụng ở điểm nào?
Ngày mai thời tiết thế nào?
```

The last question should trigger the fallback/mentor path.

## Suggested Context Format

For GPT-4o, build a compact Vietnamese context like this:

```text
Vai trò:
Bạn là chatbot giải thích khuyến nghị học tập cho sinh viên ngành Trí tuệ nhân tạo.

Định nghĩa:
- Học phần tiên quyết: học phần nên hoàn thành trước học phần đang xét.
- Kỹ năng đạt được: kỹ năng mà học phần giúp sinh viên hình thành.
- Mục tiêu học tập: định hướng nghề nghiệp hoặc năng lực sinh viên muốn đạt.

Quy tắc:
- Chỉ dùng thông tin trong CONTEXT.
- Không bịa học phần, kỹ năng hoặc quan hệ.
- Nếu thiếu thông tin, nói chưa đủ dữ liệu và đề xuất hỏi mentor.
- Trả lời ngắn gọn, tiếng Việt, có tính gợi mở.

CONTEXT:
- Học phần: Mô hình ngôn ngữ lớn và ứng dụng
- Tiên quyết: Xử lý ngôn ngữ tự nhiên
- Kỹ năng: Kỹ thuật thiết kế prompt, Đánh giá LLM, Retrieval-Augmented Generation
- Hỗ trợ mục tiêu: Xây dựng ứng dụng LLM, Xây dựng hệ thống RAG

Nhiệm vụ:
Giải thích vì sao học phần này được khuyến nghị cho sinh viên.
```

## Implementation Tip

Keep relation IDs in English and display labels in Vietnamese. This makes code easier while keeping the demo Vietnamese.

Suggested Python helpers:

```python
def get_node(graph, node_id): ...
def outgoing(graph, node_id, relation=None): ...
def incoming(graph, node_id, relation=None): ...
def build_course_context(graph, course_id, intent): ...
def build_student_context(graph, profile, course_id): ...
```

## What To Say In The Presentation

This KG is small by design. The important point is not size, but control:

```text
GPT-4o is not used as an unrestricted knowledge source. It only verbalizes an explanation from curated KG facts, the student's profile, and the dialogue intent.
```
