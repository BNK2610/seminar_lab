from __future__ import annotations

import time
from typing import Any

import streamlit as st

from src.config import get_settings
from src.context_builder import ContextBuilder
from src.dialogue_manager import DialogueManager, DialogueSession
from src.intent_classifier import IntentClassifier, OpenAIIntentClassifier
from src.llm_client import OpenAIChatClient
from src.neo4j_repository import Neo4jRepository
from src.profile_builder import LearnerProfileBuilder
from src.prompt_templates import load_prompt
from src.prompt_builder import PromptBuilder
from src.recommender import LearningPathRecommender, RecommendationItem
from src.schema import ChatTurn, DialogueState, Intent


st.set_page_config(page_title="KG-contextualized Learning Chatbot", layout="wide")


def main() -> None:
    settings = get_settings()
    inject_ui_css()
    st.markdown("## KG-contextualized Learning Recommendation Chatbot")

    init_state()
    render_config_status(settings)

    try:
        repo = get_repo()
        repo.verify()
    except Exception as exc:
        st.error("Chưa kết nối được Neo4j. Hãy chạy Neo4j và import KG trước.")
        st.code("python scripts/import_kg_to_neo4j.py --clear\nstreamlit run app.py")
        st.exception(exc)
        return

    profile = st.session_state.learning_context_profile
    recommendations = LearningPathRecommender(repo).recommend(profile) if profile.get("target_goals") else []
    active_profile = dict(profile)
    if recommendations:
        active_profile["recommended_path"] = [item.course.id for item in recommendations]
        active_profile["recommendation_rationale"] = build_dynamic_rationale(recommendations)
        st.session_state.learning_context_profile = active_profile

    fallback_course_id = default_course_id(repo, recommendations)

    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        left_panel = st.container(height=760, border=False)
        with left_panel:
            render_learning_context(active_profile, repo, recommendations)
            render_mentor_controls()
            render_latest_debug()

    with right:
        render_chat(settings, repo, fallback_course_id, active_profile)


def inject_ui_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 0.5rem;
            max-width: 1500px;
        }
        h2 {
            margin-bottom: 0.6rem;
            line-height: 1.15;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }
        div[data-testid="stChatInput"] {
            margin-top: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    if "dialogue_session" not in st.session_state:
        st.session_state.dialogue_session = DialogueSession()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_debug" not in st.session_state:
        st.session_state.last_debug = {}
    if "learning_context_profile" not in st.session_state:
        st.session_state.learning_context_profile = empty_profile()
    if "learning_context_raw" not in st.session_state:
        st.session_state.learning_context_raw = {}


def empty_profile() -> dict[str, Any]:
    return {
        "id": "chat_context",
        "name": "Người học",
        "persona": "Chưa có ngữ cảnh. Hãy bắt đầu bằng cách nói mục tiêu học tập hoặc dự án bạn muốn làm.",
        "current_courses_completed": [],
        "known_skills": [],
        "target_goals": [],
        "recommended_path": [],
        "recommendation_rationale": "",
        "source": "chat",
    }


@st.cache_resource
def get_repo() -> Neo4jRepository:
    return Neo4jRepository(get_settings())


def render_config_status(settings) -> None:
    st.sidebar.caption(
        f"OpenAI: {'ready' if settings.openai_api_key else 'missing'} | "
        f"Model: {settings.openai_model} | Neo4j DB: {settings.neo4j_database}"
    )
    if st.sidebar.button("Reset phiên demo"):
        st.session_state.messages = []
        st.session_state.last_debug = {}
        st.session_state.learning_context_profile = empty_profile()
        st.session_state.learning_context_raw = {}
        st.session_state.dialogue_session = DialogueSession()
        st.rerun()


def default_course_id(repo: Neo4jRepository, recommendations: list[RecommendationItem]) -> str:
    if recommendations:
        return recommendations[0].course.id
    courses = repo.list_nodes_by_type("Course")
    return courses[0].id


def render_learning_context(profile: dict[str, Any], repo: Neo4jRepository, recommendations: list[RecommendationItem]) -> None:
    st.subheader("Ngữ cảnh học tập")
    st.caption("State ngữ cảnh được trích xuất từ hội thoại và dùng cho khuyến nghị.")
    if profile.get("target_goals"):
        st.caption(profile.get("recommendation_rationale", ""))
    else:
        st.info("Hãy nhập trong chat: bạn đã biết gì, muốn xây dự án gì, hoặc cần học để đạt mục tiêu nào.")

    raw = st.session_state.get("learning_context_raw", {})
    with st.expander("Dữ liệu ngữ cảnh được trích xuất", expanded=False):
        st.write("Goals:", node_names(repo, raw.get("merged_target_goals") or profile.get("target_goals", [])))
        st.write("Known skills:", node_names(repo, raw.get("merged_known_skills") or profile.get("known_skills", [])))
        st.write(
            "Completed courses:",
            node_names(repo, raw.get("merged_completed_courses") or profile.get("current_courses_completed", [])),
        )

    if recommendations:
        st.markdown("**Lộ trình khuyến nghị từ KG**")
        for idx, item in enumerate(recommendations, start=1):
            st.write(f"{idx}. {item.course.name} · score `{item.score}`")
            with st.expander(f"Lý do #{idx}", expanded=False):
                for reason in item.reasons:
                    st.write(f"- {reason}")
    else:
        st.warning("Chưa có lộ trình khuyến nghị. Hãy nhập ngữ cảnh học tập trong chat.")


def build_dynamic_rationale(recommendations: list[RecommendationItem]) -> str:
    top = recommendations[:3]
    if not top:
        return "Chưa có đủ dữ liệu KG để tạo lý do khuyến nghị."
    parts = []
    for item in top:
        reason = item.reasons[0] if item.reasons else "phù hợp với ngữ cảnh học tập"
        parts.append(f"{item.course.name}: {reason}")
    return "Lộ trình được tính động từ KG. " + " | ".join(parts)


def render_mentor_controls() -> None:
    st.subheader("Mentor fallback")
    session: DialogueSession = st.session_state.dialogue_session
    if session.state == DialogueState.MENTOR_SUGGESTED:
        st.warning("Bot đề xuất chuyển câu hỏi này cho mentor.")
    if st.button("Request mentor"):
        DialogueManager().request_mentor(session)
        append_assistant_message(
            "Mentor request sent. Prof. Mentor joined the session.",
            debug={"intent": "mentor_request", "state": DialogueState.MENTOR_REQUESTED.value},
        )
        st.rerun()


def render_latest_debug() -> None:
    st.subheader("Debug mới nhất")
    debug = st.session_state.last_debug
    if not debug:
        st.caption("Sau khi hỏi, intent, KG context và prompt sẽ hiện ở đây.")
        return
    render_debug_block(debug)


def render_chat(settings, repo: Neo4jRepository, fallback_course_id: str, profile: dict[str, Any]) -> None:
    st.subheader("Chatbot")
    chat_area = st.container(height=700, border=False)
    with chat_area:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("debug"):
                    with st.expander("Kiểm chứng KG context / prompt", expanded=False):
                        render_debug_block(message["debug"])

    question = st.chat_input("Ví dụ: Tôi biết Python cơ bản và muốn xây chatbot RAG tiếng Việt. Tôi nên học gì?")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.spinner("Đang xử lý... Vui lòng đợi."):
        response, debug = answer_question(settings, repo, fallback_course_id, profile, question)
    append_assistant_message(response, debug)
    st.rerun()


def append_assistant_message(content: str, debug: dict[str, Any] | None = None) -> None:
    st.session_state.messages.append({"role": "assistant", "content": content, "debug": debug or {}})


def answer_question(
    settings,
    repo: Neo4jRepository,
    fallback_course_id: str,
    profile: dict[str, Any],
    question: str,
) -> tuple[str, dict[str, Any]]:
    llm_client = build_llm_client(settings)
    session: DialogueSession = st.session_state.dialogue_session
    group_chat_bot_call = session.mentor_requested and "@bot" in question.lower()

    if session.mentor_requested and not group_chat_bot_call:
        debug = {"intent": "group_chat_message", "state": DialogueState.GROUP_CHAT.value}
        st.session_state.last_debug = debug
        return "Tin nhắn đã được gửi trong phiên mentor. Nếu muốn chatbot hỗ trợ, hãy bắt đầu bằng `@bot`.", debug

    clean_question = question.replace("@bot", "").replace("@Bot", "").strip() if group_chat_bot_call else question

    maybe_update_profile_from_chat(repo, llm_client, clean_question)
    profile = st.session_state.learning_context_profile
    mentioned_course_id = find_course_in_question(repo, clean_question)

    if is_learning_context_request(clean_question) and (mentioned_course_id is None or is_next_step_request(clean_question)):
        answer, debug = answer_learning_path_question(repo, llm_client, profile, clean_question)
        st.session_state.last_debug = debug
        return answer, debug

    if not has_enough_learning_context(profile) and mentioned_course_id is None:
        debug = {
            "intent": "clarify_learning_context",
            "state": DialogueState.REPHRASE_REQUEST.value,
            "kg_ms": 0,
            "llm_ms": 0,
            "profile": profile,
            "recommendations": [],
            "kg_facts": [],
            "prompt": "",
        }
        st.session_state.last_debug = debug
        return clarify_learning_context_message(), debug

    classifier = OpenAIIntentClassifier(llm_client) if settings.openai_intent_classifier and llm_client else IntentClassifier()
    classified = classifier.classify(clean_question)
    if is_learning_context_request(clean_question) and classified.intent == Intent.OTHER:
        classified = IntentClassifier().classify("vì sao khuyến nghị lộ trình học tập " + clean_question)
    if group_chat_bot_call and classified.intent == Intent.OTHER:
        classified = IntentClassifier().classify("thông tin khuyến nghị học tập " + clean_question)

    decision = DialogueManager().decide(classified, session)
    if group_chat_bot_call and not decision.should_answer and classified.intent != Intent.OTHER:
        decision.should_answer = True

    if not decision.should_answer:
        debug = {
            "intent": classified.intent.value,
            "state": decision.state.value,
            "kg_ms": 0,
            "llm_ms": 0,
            "kg_facts": [],
            "prompt": "",
        }
        st.session_state.last_debug = debug
        return decision.message, debug

    target_course_id = mentioned_course_id or fallback_course_id
    kg_start = time.perf_counter()
    context = ContextBuilder(repo).build(target_course_id, classified.intent, student_profile=profile)
    kg_ms = (time.perf_counter() - kg_start) * 1000

    prompt_builder = PromptBuilder()
    history = build_chat_history()
    system_prompt = prompt_builder.system_prompt()
    user_prompt = prompt_builder.build_user_prompt(clean_question, context, history=history)
    kg_facts = format_kg_facts(context)

    llm_start = time.perf_counter()
    if llm_client:
        try:
            answer = llm_client.complete_system_user(system_prompt, user_prompt)
        except Exception as exc:
            answer = fallback_answer(exc)
    else:
        answer = "Chưa có `OPENAI_API_KEY`, nên app chỉ mới truy xuất được KG context. Hãy điền key trong `.env` để GPT-4o mini sinh câu trả lời."
    llm_ms = (time.perf_counter() - llm_start) * 1000

    debug = {
        "intent": classified.intent.value,
        "state": decision.state.value,
        "course": context.course.name,
        "kg_ms": kg_ms,
        "llm_ms": llm_ms,
        "profile": profile,
        "kg_facts": kg_facts,
        "prompt": user_prompt,
    }
    st.session_state.last_debug = debug
    return answer, debug


def build_llm_client(settings) -> OpenAIChatClient | None:
    if not settings.openai_api_key:
        return None
    try:
        return OpenAIChatClient(settings)
    except Exception as exc:
        st.warning(f"OpenAI client chưa sẵn sàng: {exc}")
        return None


def maybe_update_profile_from_chat(repo: Neo4jRepository, llm_client: OpenAIChatClient | None, question: str) -> None:
    current = st.session_state.learning_context_profile
    if current.get("target_goals") and not is_learning_context_request(question):
        return
    if not is_learning_context_request(question):
        return
    try:
        result = LearnerProfileBuilder(repo, llm_client=llm_client).build(question)
    except Exception as exc:
        st.warning(f"Không trích xuất được ngữ cảnh học tập: {exc}")
        return
    st.session_state.learning_context_profile = result.profile
    st.session_state.learning_context_raw = result.raw_extraction


def is_learning_context_request(text: str) -> bool:
    lowered = text.lower()
    markers = [
        "tôi muốn",
        "em muốn",
        "mình muốn",
        "tôi đã biết",
        "em đã biết",
        "tôi cần",
        "em cần",
        "nên học gì",
        "lộ trình",
        "dự án",
        "xây dựng",
    ]
    return any(marker in lowered for marker in markers)


def is_learning_context_request(text: str) -> bool:
    lowered = text.lower()
    markers = [
        "tôi muốn",
        "em muốn",
        "mình muốn",
        "tôi đã biết",
        "em đã biết",
        "tôi cần",
        "em cần",
        "nên học gì",
        "lộ trình",
        "dự án",
        "xây dựng",
        "hoàn thành",
        "học xong",
        "đã học",
        "tiếp theo",
    ]
    return any(marker in lowered for marker in markers)


def is_progress_update(text: str) -> bool:
    lowered = text.lower()
    progress_markers = ["đã hoàn thành", "học xong", "đã học", "vừa học", "hoàn tất"]
    return any(marker in lowered for marker in progress_markers)


def is_next_step_request(text: str) -> bool:
    lowered = text.lower()
    markers = ["tiếp theo", "sau đó", "sau khi", "nên học gì", "học gì tiếp", "bước tiếp"]
    return any(marker in lowered for marker in markers)


def maybe_update_profile_from_chat(repo: Neo4jRepository, llm_client: OpenAIChatClient | None, question: str) -> None:
    current = st.session_state.learning_context_profile
    if not is_learning_context_request(question) and not is_progress_update(question):
        return
    try:
        result = LearnerProfileBuilder(repo, llm_client=llm_client).build(question)
    except Exception as exc:
        st.warning(f"Không trích xuất được ngữ cảnh học tập: {exc}")
        return

    merged = merge_profiles(current, result.profile)
    completed_from_text = extract_completed_courses(repo, question)
    if completed_from_text:
        merged["current_courses_completed"] = sorted(
            set(merged.get("current_courses_completed", [])) | set(completed_from_text)
        )
    st.session_state.learning_context_profile = merged
    st.session_state.learning_context_raw = {
        **result.raw_extraction,
        "merged_target_goals": merged.get("target_goals", []),
        "merged_known_skills": merged.get("known_skills", []),
        "merged_completed_courses": merged.get("current_courses_completed", []),
    }


def merge_profiles(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    merged = dict(old)
    merged["persona"] = merge_persona(old.get("persona", ""), new.get("persona", ""))
    merged["target_goals"] = sorted(set(clean_ids(old.get("target_goals", []))) | set(clean_ids(new.get("target_goals", []))))
    merged["known_skills"] = sorted(set(clean_ids(old.get("known_skills", []))) | set(clean_ids(new.get("known_skills", []))))
    merged["current_courses_completed"] = sorted(
        set(clean_ids(old.get("current_courses_completed", []))) | set(clean_ids(new.get("current_courses_completed", [])))
    )
    if new.get("recommendation_rationale"):
        merged["recommendation_rationale"] = new["recommendation_rationale"]
    merged["source"] = "chat_merged_context"
    return merged


def constrain_goals_to_user_text(profile: dict[str, Any], text: str) -> dict[str, Any]:
    direct_goals = infer_direct_goal_ids(text)
    if not direct_goals:
        return profile
    filtered = dict(profile)
    extracted = set(profile.get("target_goals", []))
    filtered["target_goals"] = sorted(extracted & direct_goals)
    filtered["_replace_target_goals"] = True
    return filtered


def infer_direct_goal_ids(text: str) -> set[str]:
    lowered = text.lower()
    goals: set[str] = set()
    if "rag" in lowered or "hỏi đáp tài liệu" in lowered or "truy hồi" in lowered:
        goals.add("goal_rag_system_builder")
    if "llm" in lowered or "mô hình ngôn ngữ lớn" in lowered or "chatbot" in lowered:
        goals.add("goal_llm_app_builder")
    if "kỹ sư nlp" in lowered or "nlp engineer" in lowered or "trở thành nlp" in lowered:
        goals.add("goal_nlp_engineer")
    if "xử lý ngôn ngữ tự nhiên" in lowered and ("mục tiêu" in lowered or "trở thành" in lowered):
        goals.add("goal_nlp_engineer")
    if "phân loại" in lowered or "chẩn đoán" in lowered or "dự đoán" in lowered or "ra quyết định" in lowered:
        goals.add("goal_data_decision")
    if "triển khai" in lowered or "sản phẩm ai" in lowered or "hệ thống ai" in lowered:
        goals.add("goal_ai_system_engineer")
    return goals


def merge_persona(old: str, new: str) -> str:
    if not old or old.startswith("Chưa có ngữ cảnh"):
        return new
    return old


def clean_ids(values: list[str]) -> list[str]:
    return [value for value in values if isinstance(value, str) and value.strip()]


def node_names(repo: Neo4jRepository, node_ids: list[str]) -> list[str]:
    ids = clean_ids(node_ids)
    if not ids:
        return []
    nodes = repo.get_many_nodes(ids)
    name_by_id = {node.id: node.name for node in nodes}
    return [name_by_id.get(node_id, node_id) for node_id in ids]


def extract_completed_courses(repo: Neo4jRepository, text: str) -> list[str]:
    if not is_progress_update(text):
        return []
    normalized_text = normalize_vi(text)
    completed = []
    for course in repo.list_nodes_by_type("Course"):
        name = normalize_vi(course.name)
        code = normalize_vi(str(course.properties.get("code", "")))
        if (name and name in normalized_text) or (code and code in normalized_text):
            completed.append(course.id)
    return completed


def build_chat_history(max_chars: int = 12000) -> list[ChatTurn]:
    turns: list[ChatTurn] = []
    total = 0
    for message in reversed(st.session_state.messages):
        content = message.get("content", "")
        total += len(content)
        if total > max_chars and turns:
            break
        turns.append(ChatTurn(role=message.get("role", "user"), content=content))
    return list(reversed(turns))


def render_debug_block(debug: dict[str, Any]) -> None:
    st.write(f"Intent: `{debug.get('intent', '')}`")
    st.write(f"Dialogue state: `{debug.get('state', '')}`")
    if debug.get("course"):
        st.write(f"Course context: **{debug['course']}**")
    if "kg_ms" in debug:
        st.write(f"KG retrieval time: `{debug.get('kg_ms', 0):.0f} ms`")
    if "llm_ms" in debug:
        st.write(f"LLM time: `{debug.get('llm_ms', 0):.0f} ms`")
    if debug.get("profile"):
        with st.expander("Profile/context data", expanded=False):
            st.json(debug["profile"])
    if debug.get("recommendations"):
        with st.expander("Recommendation data từ KG", expanded=True):
            st.json(debug["recommendations"])
    if debug.get("kg_facts"):
        with st.expander("KG facts được dùng", expanded=True):
            for fact in debug["kg_facts"]:
                st.write(f"- {fact}")
    if debug.get("prompt"):
        with st.expander("Prompt gửi tới GPT-4o mini", expanded=False):
            st.code(debug["prompt"], language="text")


def format_kg_facts(context) -> list[str]:
    facts = []
    for edge in context.related_edges:
        evidence = edge.properties.get("evidence", "")
        fact = f"{edge.source_name} --{edge.relation}--> {edge.target_name}"
        if evidence:
            fact += f" | {evidence}"
        facts.append(fact)
    return facts


def answer_learning_path_question(
    repo: Neo4jRepository,
    llm_client: OpenAIChatClient | None,
    profile: dict[str, Any],
    question: str,
) -> tuple[str, dict[str, Any]]:
    if not has_enough_learning_context(profile):
        debug = {
            "intent": "clarify_learning_context",
            "state": DialogueState.REPHRASE_REQUEST.value,
            "kg_ms": 0,
            "llm_ms": 0,
            "profile": profile,
            "recommendations": [],
            "kg_facts": [],
            "prompt": "",
        }
        return clarify_learning_context_message(), debug

    start = time.perf_counter()
    recommendations = LearningPathRecommender(repo).recommend(profile)
    kg_ms = (time.perf_counter() - start) * 1000
    st.session_state.learning_context_profile = {
        **profile,
        "recommended_path": [item.course.id for item in recommendations],
        "recommendation_rationale": build_dynamic_rationale(recommendations),
    }

    rec_data = [
        {
            "course": item.course.name,
            "code": item.course.properties.get("code"),
            "score": item.score,
            "reasons": item.reasons,
            "missing_prerequisites": [node.name for node in item.missing_prerequisites],
        }
        for item in recommendations
    ]
    prompt = build_recommendation_prompt(profile, rec_data, question)

    llm_start = time.perf_counter()
    if llm_client and recommendations:
        try:
            answer = llm_client.complete_system_user(
                system=(
                    "Bạn là chatbot giải thích khuyến nghị học tập. "
                    "Chỉ dùng dữ liệu lộ trình, lý do và ngữ cảnh được cung cấp."
                ),
                user=prompt,
                temperature=0.2,
                max_tokens=800,
            )
        except Exception as exc:
            answer = fallback_answer(exc)
    elif recommendations:
        answer = format_recommendation_answer(profile, rec_data)
    else:
        answer = (
            "Mình chưa trích xuất được mục tiêu hoặc kỹ năng đủ rõ để khuyến nghị lộ trình. "
            "Bạn có thể nói rõ hơn: bạn muốn xây dự án gì, đã biết kỹ năng nào, và muốn đạt mục tiêu nào?"
        )
    llm_ms = (time.perf_counter() - llm_start) * 1000

    debug = {
        "intent": "learning_path_recommendation",
        "state": DialogueState.ANSWERING.value,
        "kg_ms": kg_ms,
        "llm_ms": llm_ms,
        "profile": profile,
        "recommendations": rec_data,
        "kg_facts": recommendation_facts(rec_data),
        "prompt": prompt,
    }
    return answer, debug


def has_enough_learning_context(profile: dict[str, Any]) -> bool:
    return bool(
        profile.get("target_goals")
        or profile.get("known_skills")
        or profile.get("current_courses_completed")
    )


def clarify_learning_context_message() -> str:
    return (
        "Mình chưa đủ ngữ cảnh để khuyến nghị lộ trình. "
        "Bạn nói rõ hơn giúp mình theo mẫu: bạn đã biết gì, muốn xây dự án gì, và mục tiêu học tập là gì?\n\n"
        "Ví dụ: `Tôi đã biết Python cơ bản và cấu trúc dữ liệu. "
        "Tôi muốn xây chatbot hỏi đáp tài liệu tiếng Việt bằng RAG và LLM. Tôi nên học gì?`"
    )


def build_recommendation_prompt(profile: dict[str, Any], rec_data: list[dict[str, Any]], question: str) -> str:
    return f"""
NGỮ CẢNH NGƯỜI HỌC:
- Mô tả: {profile.get("persona", "")}
- Goals: {profile.get("target_goals", [])}
- Known skills: {profile.get("known_skills", [])}
- Completed courses: {profile.get("current_courses_completed", [])}

LỘ TRÌNH KHUYẾN NGHỊ TỪ KG:
{rec_data}

QUY TẮC:
- Chỉ dùng dữ liệu trên.
- Trả lời bằng tiếng Việt.
- Nêu 3-5 học phần đầu tiên, lý do ngắn gọn và học phần nên bắt đầu.
- Nếu còn thiếu tiên quyết, nói rõ cần chuẩn bị gì.

CÂU HỎI:
{question}
""".strip()


def format_recommendation_answer(profile: dict[str, Any], rec_data: list[dict[str, Any]]) -> str:
    lines = ["Dựa trên ngữ cảnh bạn cung cấp, lộ trình phù hợp là:"]
    for idx, item in enumerate(rec_data[:5], start=1):
        reason = item["reasons"][0] if item["reasons"] else "phù hợp với mục tiêu học tập"
        lines.append(f"{idx}. **{item['course']}** - {reason}")
    lines.append("Bạn có thể hỏi tiếp: `Vì sao tôi cần học Học máy?` để xem giải thích theo KG.")
    return "\n\n".join(lines)


def recommendation_facts(rec_data: list[dict[str, Any]]) -> list[str]:
    facts = []
    for item in rec_data:
        facts.append(f"{item['course']} | score={item['score']} | reasons={'; '.join(item['reasons'])}")
    return facts


def find_course_in_question(repo: Neo4jRepository, question: str) -> str | None:
    normalized_question = normalize_vi(question)
    candidates = repo.list_nodes_by_type("Course")
    exact_matches = []
    for course in candidates:
        name = normalize_vi(course.name)
        code = normalize_vi(str(course.properties.get("code", "")))
        if name and name in normalized_question:
            exact_matches.append((len(name), course.id))
        elif code and code in normalized_question:
            exact_matches.append((len(code), course.id))
    if not exact_matches:
        return None
    exact_matches.sort(reverse=True)
    return exact_matches[0][1]


def resolve_course_from_question(repo: Neo4jRepository, question: str, fallback_course_id: str) -> str:
    normalized_question = normalize_vi(question)
    candidates = repo.list_nodes_by_type("Course")
    exact_matches = []
    for course in candidates:
        name = normalize_vi(course.name)
        code = normalize_vi(str(course.properties.get("code", "")))
        if name and name in normalized_question:
            exact_matches.append((len(name), course.id))
        elif code and code in normalized_question:
            exact_matches.append((len(code), course.id))
    if not exact_matches:
        return fallback_course_id
    exact_matches.sort(reverse=True)
    return exact_matches[0][1]


def normalize_vi(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_recommendation_prompt(profile: dict[str, Any], rec_data: list[dict[str, Any]], question: str) -> str:
    return load_prompt("recommendation_answer.txt").format(
        persona=profile.get("persona", ""),
        target_goals=profile.get("target_goals", []),
        known_skills=profile.get("known_skills", []),
        completed_courses=profile.get("current_courses_completed", []),
        recommendations=rec_data,
        question=question,
    )


def fallback_answer(exc: Exception) -> str:
    return (
        "Mình đã truy xuất được KG context nhưng chưa gọi được GPT-4o mini. "
        f"Lỗi: `{exc}`. Bạn kiểm tra `OPENAI_API_KEY`, quota và kết nối mạng nhé."
    )


if __name__ == "__main__":
    main()
