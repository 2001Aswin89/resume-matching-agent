from langgraph.graph import END, START, StateGraph

from src.checkpointer import get_checkpointer
from src.nodes import (
    AgentState,
    extract_requirements_node,
    generate_report_node,
    human_feedback_node,
    parse_jd,
    rank_deep_analysis,
    rank_final_recommendation,
    rank_initial_screen,
    route_after_feedback,
    search_resumes_node,
)


def build_graph():
    """
    Build and compile the resume matching LangGraph workflow.

    Human feedback is configured as an interrupt point so the
    workflow can pause after the initial analysis and resume later.
    """
    builder = StateGraph(AgentState)

    builder.add_node("parse_jd", parse_jd)
    builder.add_node(
        "extract_requirements",
        extract_requirements_node,
    )
    builder.add_node(
        "search_resumes",
        search_resumes_node,
    )
    builder.add_node(
        "rank_initial_screen",
        rank_initial_screen,
    )
    builder.add_node(
        "rank_deep_analysis",
        rank_deep_analysis,
    )
    builder.add_node(
        "rank_final_recommendation",
        rank_final_recommendation,
    )
    builder.add_node(
        "generate_report",
        generate_report_node,
    )
    builder.add_node(
        "human_feedback",
        human_feedback_node,
    )

    builder.add_edge(START, "parse_jd")

    builder.add_edge(
        "parse_jd",
        "extract_requirements",
    )

    builder.add_edge(
        "extract_requirements",
        "search_resumes",
    )

    builder.add_edge(
        "search_resumes",
        "rank_initial_screen",
    )

    builder.add_edge(
        "rank_initial_screen",
        "rank_deep_analysis",
    )

    builder.add_edge(
        "rank_deep_analysis",
        "rank_final_recommendation",
    )

    builder.add_edge(
        "rank_final_recommendation",
        "generate_report",
    )

    builder.add_edge(
        "generate_report",
        "human_feedback",
    )

    builder.add_conditional_edges(
        "human_feedback",
        route_after_feedback,
        {
            "extract_requirements": "extract_requirements",
            "compare": "human_feedback",
            "human_feedback": "human_feedback",
            "__end__": END,
        },
    )

    checkpointer = get_checkpointer()

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_feedback"],
    )