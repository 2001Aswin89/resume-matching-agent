import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from src.graph import build_graph


st.set_page_config(
    page_title="Resume Matching Agent",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource
def get_graph():
    return build_graph()


def reset_search():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.started = False


def get_config():
    return {
        "configurable": {
            "thread_id": st.session_state.thread_id,
        }
    }


def initialize_session():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "started" not in st.session_state:
        st.session_state.started = False


def display_report(report):
    if report:
        st.markdown("### Matching Report")
        st.markdown(report)


def main():
    initialize_session()

    graph = get_graph()

    st.title("🤖 Resume Matching Agent")
    st.caption(
        "LangGraph + RAG + LLM-powered multi-round candidate screening"
    )

    with st.sidebar:
        st.header("Controls")

        if st.button("Start new search", use_container_width=True):
            reset_search()
            st.rerun()

        st.divider()

        st.markdown("**Workflow**")
        st.markdown(
            """
            1. Parse job description
            2. Extract requirements
            3. Search 100 resumes
            4. Initial screen → top 10
            5. Deep analysis
            6. Final recommendation
            7. Human feedback
            """
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input(
        "Enter a job description or refine the current search..."
    )

    if not prompt:
        return

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    config = get_config()

    with st.chat_message("assistant"):
        with st.spinner("Analyzing candidates..."):
            try:
                if not st.session_state.started:
                    state = {
                        "messages": [
                            HumanMessage(content=prompt)
                        ],
                        "jd_text": None,
                        "requirements": None,
                        "candidate_pool": [],
                        "shortlist": [],
                        "round": "",
                        "report": None,
                        "last_intent": None,
                    }

                    graph.invoke(state, config)

                    st.session_state.started = True

                else:
                    graph.invoke(
                        {
                            "messages": [
                                HumanMessage(content=prompt)
                            ],
                            "last_intent": prompt,
                        },
                        config,
                    )

                current_state = graph.get_state(config)
                values = current_state.values

                report = values.get("report")

                if report:
                    display_report(report)

                pool = values.get("candidate_pool", [])
                shortlist = values.get("shortlist", [])
                round_name = values.get("round", "")

                st.caption(
                    f"Candidate pool: {len(pool)} | "
                    f"Shortlist: {len(shortlist)} | "
                    f"Round: {round_name}"
                )

                if not report and shortlist:
                    st.markdown("### Current Shortlist")

                    for index, candidate in enumerate(shortlist, 1):
                        name = candidate.get(
                            "name",
                            candidate.get("id", "Unknown"),
                        )
                        score = candidate.get("score", "N/A")

                        st.markdown(
                            f"**{index}. {name} — Score: {score}**"
                        )

                        reasoning = candidate.get("reasoning")

                        if reasoning:
                            st.write(reasoning)

            except Exception as exc:
                st.error(
                    "The agent encountered an error while processing "
                    "the request."
                )
                st.exception(exc)

    # Store a compact assistant message for the visible chat history.
    current_state = graph.get_state(config)
    values = current_state.values

    report = values.get("report")

    if report:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": report,
            }
        )
    else:
        shortlist = values.get("shortlist", [])

        summary = (
            f"Processed the request. "
            f"Candidate pool: {len(values.get('candidate_pool', []))}. "
            f"Shortlist: {len(shortlist)}. "
            f"Current round: {values.get('round', 'unknown')}."
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": summary,
            }
        )


if __name__ == "__main__":
    main()