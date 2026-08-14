import json
from typing import Any

from langchain_core.messages import HumanMessage

from src.llm import get_llm
from src.state import AgentState
from src.tools.agent_tools import extract_requirements
from src.tools.rag_tools import search_resumes


def parse_jd(state: AgentState) -> dict:
    """
    Extract the job description from the latest human message.

    Returns only the state field updated by this node.
    """
    messages = state.get("messages", [])

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return {
                "jd_text": message.content,
            }

        if getattr(message, "type", None) == "human":
            return {
                "jd_text": message.content,
            }

    raise ValueError("No human message containing a job description was found.")


def extract_requirements_node(state: AgentState) -> dict:
    """
    Extract structured must-have and nice-to-have requirements
    from the current job description.
    """
    jd_text = state.get("jd_text")

    if not jd_text:
        raise ValueError("jd_text is missing from AgentState.")

    requirements = extract_requirements.invoke(
        {"jd": jd_text}
    )

    return {
        "requirements": requirements,
    }


def search_resumes_node(state: AgentState) -> dict:
    """
    Search the resume collection using the must-have requirements.

    The graph keeps approximately 30 candidates for the initial
    screening round.
    """
    requirements = state.get("requirements") or {}

    must_have = requirements.get("must_have", [])

    if not must_have:
        raise ValueError(
            "No must-have requirements are available for resume search."
        )

    query = ", ".join(must_have)

    candidate_pool = search_resumes.invoke(
        {
            "query": query,
            "top_k": 30,
        }
    )

    return {
        "candidate_pool": candidate_pool,
    }


def _invoke_json(prompt: str) -> dict[str, Any]:
    """
    Invoke the configured LLM and parse a JSON object.

    The ranking nodes need structured data, so invalid JSON is
    retried once with a stricter instruction.
    """
    llm = get_llm()

    response = llm.invoke(prompt)

    content = response.content

    if isinstance(content, list):
        content = "".join(
            item.get("text", "")
            if isinstance(item, dict)
            else str(item)
            for item in content
        )

    text = str(content).strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

        if text.lower().startswith("json"):
            text = text[4:].strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        retry_prompt = f"""
Return ONLY valid JSON.

Do not use markdown.
Do not use code fences.
Do not include any explanation outside the JSON.

Original task:

{prompt}
"""

        retry_response = llm.invoke(retry_prompt)

        retry_content = retry_response.content

        if isinstance(retry_content, list):
            retry_content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in retry_content
            )

        text = str(retry_content).strip()

        if text.startswith("```"):
            lines = text.splitlines()

            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            text = "\n".join(lines).strip()

            if text.lower().startswith("json"):
                text = text[4:].strip()

        result = json.loads(text)

    if not isinstance(result, dict):
        raise ValueError("LLM response must be a JSON object.")

    return result


def rank_initial_screen(state: AgentState) -> dict:
    """
    Rank the candidate pool against the extracted requirements
    and retain the top 10 candidates.
    """
    candidate_pool = state.get("candidate_pool", [])
    requirements = state.get("requirements") or {}

    if not candidate_pool:
        return {
            "shortlist": [],
            "round": "initial",
        }

    prompt = f"""
You are a technical recruitment screening assistant.

Rank the supplied candidates against the job requirements.

Return ONLY valid JSON:

{{
  "shortlist": [
    {{
      "id": "...",
      "name": "...",
      "score": 0,
      "reasoning": "..."
    }}
  ]
}}

Rules:
- Return at most 10 candidates.
- Rank strongest candidates first.
- Score each candidate from 0 to 100.
- Required skills matter more than nice-to-have skills.
- Use only information contained in the candidate records.
- Do not invent candidate information.
- Preserve candidate IDs and names exactly where available.

REQUIREMENTS:
{json.dumps(requirements, indent=2)}

CANDIDATE POOL:
{json.dumps(candidate_pool, indent=2)}
"""

    result = _invoke_json(prompt)

    shortlist = result.get("shortlist", [])

    if not isinstance(shortlist, list):
        raise ValueError("shortlist must be a list.")

    shortlist = shortlist[:10]

    return {
        "shortlist": shortlist,
        "round": "initial",
    }


def rank_deep_analysis(state: AgentState) -> dict:
    """
    Perform detailed analysis of the initial top-10 shortlist.

    Adds strengths and gaps while retaining the candidate ranking
    information.
    """
    shortlist = state.get("shortlist", [])
    requirements = state.get("requirements") or {}

    if not shortlist:
        return {
            "shortlist": [],
            "round": "deep",
        }

    prompt = f"""
You are a senior technical recruiter performing a second-round
deep analysis of shortlisted candidates.

Analyze every candidate supplied below against the requirements.

Return ONLY valid JSON:

{{
  "shortlist": [
    {{
      "id": "...",
      "name": "...",
      "score": 0,
      "reasoning": "...",
      "strengths": [],
      "gaps": []
    }}
  ]
}}

Rules:
- Include every supplied candidate.
- Keep candidate IDs exactly unchanged.
- Score from 0 to 100.
- strengths must contain evidence-supported strengths.
- gaps must contain missing, weak, or unverified requirements.
- Do not invent candidate facts.
- Rank the strongest candidates first.

REQUIREMENTS:
{json.dumps(requirements, indent=2)}

SHORTLIST:
{json.dumps(shortlist, indent=2)}
"""

    result = _invoke_json(prompt)

    analyzed_shortlist = result.get("shortlist", [])

    if not isinstance(analyzed_shortlist, list):
        raise ValueError("shortlist must be a list.")

    return {
        "shortlist": analyzed_shortlist,
        "round": "deep",
    }


def rank_final_recommendation(state: AgentState) -> dict:
    """
    Produce the final hire/no-hire/borderline recommendation
    for every shortlisted candidate.
    """
    shortlist = state.get("shortlist", [])
    requirements = state.get("requirements") or {}

    if not shortlist:
        return {
            "shortlist": [],
            "round": "final",
        }

    prompt = f"""
You are a senior hiring decision assistant.

Produce a final recommendation for every shortlisted candidate.

Return ONLY valid JSON:

{{
  "shortlist": [
    {{
      "id": "...",
      "name": "...",
      "score": 0,
      "reasoning": "...",
      "strengths": [],
      "gaps": [],
      "hire_recommendation": "hire"
    }}
  ]
}}

Rules:
- Include every supplied candidate.
- Preserve candidate IDs and names.
- hire_recommendation MUST be exactly one of:
  "hire", "no-hire", "borderline".
- Base the recommendation only on the supplied evidence.
- "hire" means the candidate is a strong fit.
- "no-hire" means important requirements are not met.
- "borderline" means the evidence is mixed or important gaps
  require further validation.
- For borderline candidates, include:
  "improvement_suggestions": [...]
- Do not invent candidate facts.

REQUIREMENTS:
{json.dumps(requirements, indent=2)}

SHORTLIST:
{json.dumps(shortlist, indent=2)}
"""

    result = _invoke_json(prompt)

    final_shortlist = result.get("shortlist", [])

    if not isinstance(final_shortlist, list):
        raise ValueError("shortlist must be a list.")

    for candidate in final_shortlist:
        recommendation = candidate.get("hire_recommendation")

        if recommendation not in {
            "hire",
            "no-hire",
            "borderline",
        }:
            raise ValueError(
                "hire_recommendation must be "
                "'hire', 'no-hire', or 'borderline'."
            )

        if recommendation == "borderline":
            candidate.setdefault(
                "improvement_suggestions",
                [],
            )

    return {
        "shortlist": final_shortlist,
        "round": "final",
    }


def generate_report_node(state: AgentState) -> dict:
    """
    Format the final shortlist into a markdown hiring report.
    """
    shortlist = state.get("shortlist", [])

    lines = [
        "# Resume Matching Report",
        "",
        f"Candidates evaluated: {len(shortlist)}",
        "",
    ]

    for index, candidate in enumerate(shortlist, start=1):
        candidate_id = candidate.get("id", "unknown")
        name = candidate.get("name", candidate_id)
        score = candidate.get("score", "N/A")
        recommendation = candidate.get(
            "hire_recommendation",
            "N/A",
        )

        lines.extend(
            [
                f"## {index}. {name}",
                "",
                f"- **Candidate ID:** {candidate_id}",
                f"- **Score:** {score}",
                f"- **Recommendation:** {recommendation}",
            ]
        )

        reasoning = candidate.get("reasoning")

        if reasoning:
            lines.extend(
                [
                    f"- **Reasoning:** {reasoning}",
                ]
            )

        strengths = candidate.get("strengths", [])

        if strengths:
            lines.append("- **Strengths:**")

            for strength in strengths:
                lines.append(f"  - {strength}")

        gaps = candidate.get("gaps", [])

        if gaps:
            lines.append("- **Gaps:**")

            for gap in gaps:
                lines.append(f"  - {gap}")

        suggestions = candidate.get(
            "improvement_suggestions",
            [],
        )

        if suggestions:
            lines.append(
                "- **Improvement suggestions:**"
            )

            for suggestion in suggestions:
                lines.append(f"  - {suggestion}")

        lines.append("")

    return {
        "report": "\n".join(lines),
    }


def human_feedback_node(state: AgentState) -> dict:
    """
    No-op node used as the graph's human-feedback interrupt point.

    The actual pause/resume behavior is configured in graph.py
    during Step 4.
    """
    return {}


def route_after_feedback(state: AgentState) -> str:
    """
    Determine the next graph destination from the latest intent.
    """
    intent = state.get("last_intent")

    if intent == "refine":
        return "extract_requirements"

    if intent == "compare":
        return "compare"

    if intent == "explain":
        return "human_feedback"

    if intent == "done":
        return "__end__"

    return "__end__"