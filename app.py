import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from src.graph import build_graph


st.set_page_config(
    page_title="Resume Matching Agent",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource
def get_graph():
    return build_graph()


def create_thread_id() -> str:
    return str(uuid.uuid4())


def initialize_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = create_thread_id()

    if "messages" not in st.session_state:
        st.session_state.messages = []


def get_config() -> dict:
    return {
        "configurable": {
            "thread_id": st.session_state.thread_id,
        }
    }


def render_report(report: str | None) -> None:
    if report:
        st.markdown("### Matching Report")
        st.markdown(report)


def render_shortlist(values: dict) -> None:
    shortlist = values.get("shortlist", [])

    if not shortlist:
        return

    st.markdown("### Current Shortlist")

    for index, candidate in enumerate(shortlist, start=1):
        name = candidate.get("name", candidate.get("id", "Unknown"))
        score = candidate.get("score", "N/A")
        recommendation = candidate.get(
            "hire_recommendation",
            "N/A",
        )

        with st.expander(
            f"{index}. {name} — Score: {score}"
        ):
            st.write(
                f"**Recommendation:** {recommendation}"
            )

            reasoning = candidate.get("reasoning")
            if reasoning:
                st.write(f"**Reasoning:** {reasoning}")

            strengths = candidate.get("strengths", [])
            if strengths:
                st.write("**Strengths:**")
                for strength in strengths:
                    st.write(f"- {strength}")

            gaps = candidate.get("gaps", [])
            if gaps:
                st.write("**Gaps:**")
                for gap in gaps:
                    st.write(f"- {gap}")

            suggestions = candidate.get(
                "improvement_suggestions"
            )
            if suggestions:
                st.write(
                    "**Improvement suggestions:**"
                )
                for suggestion in suggestions:
                    st.write(f"- {suggestion}")


def render_feedback_prompt() -> None:
    st.info(
        "The matching workflow is paused for your input. "
        "You can refine the requirements, compare candidates, "
        "ask why a candidate ranked higher, or finish the search."
    )


def process_user_message(
    graph,
    user_input: str,
) -> None:
    config = get_config()

    values = graph.get_state(config).values

    state_update = {
        "messages": [
            HumanMessage(content=user_input)
        ],
        "last_intent": None,
    }

    if not values:
        graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ],
                "jd_text": None,
                "requirements": None,
                "candidate_pool": [],
                "shortlist": [],
                "round": "",
                "report": None,
                "last_intent": None,
            },
            config,
        )
    else:
        intent = detect_intent(user_input)

        graph.update_state(
            config,
            {
                "messages": [
                    HumanMessage(content=user_input)
                ],
                "last_intent": intent,
            },
        )

        graph.invoke(None, config)


def detect_intent(user_input: str) -> str:
    text = user_input.lower().strip()

    if text in {"done", "finish", "exit", "stop"}:
        return "done"

    if (
        "compare" in text
        or "side by side" in text
    ):
        return "compare"

    if (
        "why" in text
        or "explain" in text
        or "rank higher" in text
    ):
        return "explain"

    return "refine"


initialize_session()

graph = get_graph()


st.title("📄 Resume Matching Agent")

st.caption(
    "Conversational candidate search, multi-round screening, "
    "and explainable hiring recommendations."
)


with st.sidebar:
    st.subheader("Search")

    st.write(
        f"Thread: `{st.session_state.thread_id[:8]}...`"
    )

    if st.button(
        "Start new search",
        use_container_width=True,
    ):
        st.session_state.thread_id = create_thread_id()
        st.session_state.messages = []
        st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input(
    "Enter a job description or ask about candidates..."
)


if user_input:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        process_user_message(
            graph,
            user_input,
        )

        config = get_config()
        snapshot = graph.get_state(config)
        values = snapshot.values

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    values.get("report")
                    or "The matching workflow has been updated."
                ),
            }
        )

        with st.chat_message("assistant"):
            render_report(values.get("report"))
            render_shortlist(values)

            if snapshot.next:
                render_feedback_prompt()

    except Exception as exc:
        error_message = (
            "The matching workflow encountered an error:\n\n"
            f"`{exc}`"
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": error_message,
            }
        )

        with st.chat_message("assistant"):
            st.error(
                "The matching workflow encountered an error."
            )
            st.exception(exc)