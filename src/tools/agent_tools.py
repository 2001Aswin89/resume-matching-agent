import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq

load_dotenv()

def _get_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file before using the LLM tools."
        )

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=api_key,
    )


def _parse_json_response(content: Any) -> Dict[str, Any]:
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

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

        if text.lower().startswith("json"):
            text = text[4:].strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM returned invalid JSON: {text}"
        ) from exc

    if not isinstance(result, dict):
        raise ValueError(
            "LLM response must be a JSON object."
        )

    return result


@tool
def parse_jd(text: str) -> Dict[str, Any]:
    """
    Parse a job description into structured hiring requirements.
    """

    llm = _get_llm()

    prompt = f"""
You are a recruitment requirements extraction assistant.

Extract structured requirements from the following job description.

Return ONLY valid JSON with this structure:

{{
  "required_skills": [],
  "preferred_skills": [],
  "minimum_experience_years": 0,
  "education": [],
  "responsibilities": []
}}

Rules:
- required_skills: skills explicitly required by the role.
- preferred_skills: desirable but non-mandatory skills.
- minimum_experience_years: numeric minimum when stated; otherwise 0.
- education: explicitly required educational qualifications.
- responsibilities: concise list of major responsibilities.
- Do not invent requirements that are not supported by the job description.

JOB DESCRIPTION:
{text}
"""

    response = llm.invoke(prompt)

    return _parse_json_response(response.content)


@tool
def rank_candidates(
    candidates: List[Dict[str, Any]],
    criteria: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Rank candidate profiles against structured hiring criteria.
    """

    llm = _get_llm()

    prompt = f"""
You are a recruitment ranking assistant.

Rank the following candidates against the supplied hiring criteria.

Return ONLY valid JSON in this format:

{{
  "ranked_candidates": [
    {{
      "id": "candidate_id",
      "score": 0,
      "reason": "brief explanation"
    }}
  ]
}}

Rules:
- score must be between 0 and 100.
- Higher score means stronger fit.
- Consider required skills, preferred skills, experience,
  education, and overall relevance.
- Required criteria should carry more weight than preferred criteria.
- Do not invent candidate information.
- Preserve candidate IDs exactly.
- Return all supplied candidates, ordered from strongest to weakest.

HIRING CRITERIA:
{json.dumps(criteria, indent=2)}

CANDIDATES:
{json.dumps(candidates, indent=2)}
"""

    response = llm.invoke(prompt)
    result = _parse_json_response(response.content)

    ranked = result.get("ranked_candidates")

    if not isinstance(ranked, list):
        raise ValueError(
            "LLM response does not contain ranked_candidates list."
        )

    return ranked


@tool
def generate_report(
    shortlist: List[Dict[str, Any]],
    jd: str,
) -> str:
    """
    Generate a concise hiring recommendation report.
    """

    llm = _get_llm()

    prompt = f"""
You are a senior technical recruiter.

Generate a concise hiring recommendation report based on
the job description and shortlisted candidates.

The report should:
- summarize the hiring requirements,
- identify the strongest candidates,
- explain the major reasons for their ranking,
- mention important skill or experience gaps,
- provide a clear recommendation.

Do not invent information.

JOB DESCRIPTION:
{jd}

SHORTLIST:
{json.dumps(shortlist, indent=2)}
"""

    response = llm.invoke(prompt)

    return str(response.content).strip()