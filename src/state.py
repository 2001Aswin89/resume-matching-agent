from typing import TypedDict, List, Dict, Any, Optional, Annotated

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    jd_text: Optional[str]
    requirements: Optional[Dict[str, Any]]
    candidate_pool: List[Dict[str, Any]]
    shortlist: List[Dict[str, Any]]
    round: str
    report: Optional[str]
    last_intent: Optional[str]