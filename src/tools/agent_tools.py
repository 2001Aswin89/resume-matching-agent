import json
from typing import Any

from langchain_core.tools import tool

from src.llm import get_llm


def _parse_json(content: Any) -> dict:
    """Parse an LLM response into a JSON object."""
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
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

    result = json.loads(text)

    if not isinstance(result, dict):
        raise ValueError("LLM response must be a JSON object.")

    return result


def _invoke_json(prompt: str, retry_prompt: str) -> dict:
    """Invoke the LLM and retry once when the response is invalid JSON."""
    llm = get_llm()

    response = llm.invoke(prompt)

    try:
        return _parse_json(response.content)
    except (json.JSONDecodeError, ValueError):
        retry_response = llm.invoke(retry_prompt)
        return _parse_json(retry_response.content)


@tool
def extract_requirements(jd: str) -> dict:
    """
    Extract must-have and nice-to-have requirements from a job description.

    Args:
        jd: Raw job description text.

    Returns:
        A dictionary with:
        {
            "must_have": [str, ...],
            "nice_to_have": [str, ...]
        }
    """
    prompt = f"""
You are a recruitment requirements extraction assistant.

Read the job description below and extract its technical and
professional requirements.

Return ONLY valid JSON with exactly this structure:

{{
  "must_have": [],
  "nice_to_have": []
}}

Rules:
- Put explicitly required qualifications, skills, experience,
  and capabilities in must_have.
- Put preferred, desirable, or bonus qualifications in nice_to_have.
- Keep each item concise.
- Do not invent requirements.
- If a category has no items, return an empty list.

JOB DESCRIPTION:
{jd}
"""

    retry_prompt = f"""
Extract the requirements from this job description.

RETURN ONLY VALID JSON.
Do not use markdown.
Do not use code fences.
Do not include explanations.

The JSON MUST have exactly these keys:
"must_have" and "nice_to_have".

Both values MUST be JSON arrays of strings.

JOB DESCRIPTION:
{jd}
"""

    result = _invoke_json(prompt, retry_prompt)

    must_have = result.get("must_have")
    nice_to_have = result.get("nice_to_have")

    if not isinstance(must_have, list) or not all(
        isinstance(item, str) for item in must_have
    ):
        raise ValueError("must_have must be a list of strings.")

    if not isinstance(nice_to_have, list) or not all(
        isinstance(item, str) for item in nice_to_have
    ):
        raise ValueError("nice_to_have must be a list of strings.")

    return {
        "must_have": must_have,
        "nice_to_have": nice_to_have,
    }


@tool
def compare_candidates(
    candidate_ids: list[str],
    shortlist: list[dict],
) -> dict:
    """
    Compare shortlisted candidates head-to-head.

    Args:
        candidate_ids: IDs of the candidates to compare.
        shortlist: Current shortlist containing candidate information.

    Returns:
        A dictionary containing:
        {
            "comparison_table": [...],
            "summary": str
        }
    """
    selected = [
        candidate
        for candidate in shortlist
        if candidate.get("id") in candidate_ids
    ]

    if not selected:
        return {
            "comparison_table": [],
            "summary": "None of the requested candidate IDs were found in the shortlist.",
        }

    prompt = f"""
You are a senior technical recruiter comparing candidates.

Compare ONLY the candidates supplied below.

Return ONLY valid JSON with this structure:

{{
  "comparison_table": [
    {{
      "candidate_id": "...",
      "score": 0,
      "strengths": [],
      "gaps": [],
      "recommendation": "..."
    }}
  ],
  "summary": "..."
}}

Rules:
- Preserve candidate IDs exactly.
- Use only information contained in the supplied shortlist.
- Do not invent skills, experience, education, or achievements.
- Highlight meaningful head-to-head differences.
- Keep strengths and gaps concise.
- The summary should explain which candidate is stronger and why,
  where the supplied evidence supports that conclusion.

REQUESTED CANDIDATE IDS:
{json.dumps(candidate_ids, indent=2)}

SHORTLIST:
{json.dumps(selected, indent=2)}
"""

    retry_prompt = f"""
Compare these candidates.

RETURN ONLY VALID JSON.
No markdown.
No code fences.
No explanation outside the JSON.

Required structure:

{{
  "comparison_table": [],
  "summary": ""
}}

Use only the supplied candidate information.
Do not invent facts.

CANDIDATES:
{json.dumps(selected, indent=2)}
"""

    result = _invoke_json(prompt, retry_prompt)

    comparison_table = result.get("comparison_table")
    summary = result.get("summary")

    if not isinstance(comparison_table, list):
        raise ValueError("comparison_table must be a list.")

    if not isinstance(summary, str):
        raise ValueError("summary must be a string.")

    return {
        "comparison_table": comparison_table,
        "summary": summary,
    }


@tool
def generate_interview_questions(
    candidate_id: str,
    shortlist: list[dict],
) -> list[str]:
    """
    Generate tailored screening questions for a candidate.

    Args:
        candidate_id: ID of the candidate.
        shortlist: Current shortlist containing candidate information.

    Returns:
        Five to eight screening questions tailored to the candidate's
        recorded gaps.
    """
    candidate = next(
        (
            item
            for item in shortlist
            if item.get("id") == candidate_id
        ),
        None,
    )

    if candidate is None:
        raise ValueError(
            f"Candidate '{candidate_id}' was not found in the shortlist."
        )

    prompt = f"""
You are a senior technical recruiter preparing an interview.

Generate 5 to 8 tailored screening questions for the candidate below.

Focus especially on recorded gaps, missing requirements, unclear
experience, and areas that need verification.

Return ONLY valid JSON with this structure:

{{
  "questions": [
    "question 1",
    "question 2"
  ]
}}

Rules:
- Generate between 5 and 8 questions.
- Questions must be specific to this candidate.
- Prioritize the candidate's recorded gaps.
- Do not assume facts that are not present.
- Questions should be useful for a real technical screening interview.

CANDIDATE:
{json.dumps(candidate, indent=2)}
"""

    retry_prompt = f"""
Generate interview questions for this candidate.

RETURN ONLY VALID JSON.
No markdown.
No code fences.
No explanation outside the JSON.

Required structure:

{{
  "questions": []
}}

Return 5 to 8 concise screening questions.
Base them only on the candidate information provided.

CANDIDATE:
{json.dumps(candidate, indent=2)}
"""

    result = _invoke_json(prompt, retry_prompt)

    questions = result.get("questions")

    if not isinstance(questions, list):
        raise ValueError("questions must be a list.")

    if not 5 <= len(questions) <= 8:
        raise ValueError("The tool must return between 5 and 8 questions.")

    if not all(isinstance(question, str) for question in questions):
        raise ValueError("All interview questions must be strings.")

    return questions