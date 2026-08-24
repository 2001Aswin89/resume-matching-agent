import json
import re
from typing import Any

from langchain_core.messages import HumanMessage

from src.state import AgentState
from src.tools.agent_tools import extract_requirements
from src.tools.rag_tools import search_resumes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _latest_human_message(state: AgentState) -> str:
    """Return the latest human message as text."""
    messages = state.get("messages", [])

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)

        if getattr(message, "type", None) == "human":
            return str(message.content)

    return ""


def _normalise_skills(skills: Any) -> list[str]:
    """Normalize candidate skills into lowercase strings."""
    if skills is None:
        return []

    if isinstance(skills, str):
        return [
            item.strip().lower()
            for item in skills.split(",")
            if item.strip()
        ]

    if isinstance(skills, list):
        return [
            str(item).strip().lower()
            for item in skills
            if str(item).strip()
        ]

    return []


def _normalise_requirement(value: Any) -> str:
    """Normalize a requirement for matching."""
    return str(value).strip().lower()


def _candidate_evidence(
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Return compact evidence used by ranking/reporting."""
    return {
        "id": candidate.get("id"),
        "name": candidate.get(
            "name",
            candidate.get("id"),
        ),
        "skills": _normalise_skills(
            candidate.get("skills")
        )[:20],
        "experience_years": candidate.get(
            "experience_years",
            0,
        ),
        "education": candidate.get(
            "education",
            [],
        ),
        "snippet": str(
            candidate.get(
                "snippet",
                "",
            )
        )[:500],
        "similarity_score": candidate.get(
            "similarity_score",
            0,
        ),
    }


def _find_candidate(
    candidate_pool: list[dict[str, Any]],
    candidate_id: str,
) -> dict[str, Any] | None:
    """Find an original candidate by ID."""
    for candidate in candidate_pool:
        if candidate.get("id") == candidate_id:
            return candidate

    return None


# ---------------------------------------------------------------------------
# Requirement parsing
# ---------------------------------------------------------------------------

def _extract_experience_requirement(
    requirement: str,
) -> float | None:
    """
    Extract a minimum experience requirement.

    Examples:
        "2 years experience" -> 2
        "3+ years" -> 3
        "at least 2 years" -> 2
        "minimum 4 years of experience" -> 4
    """
    text = requirement.lower().strip()

    experience_keywords = [
        "year",
        "years",
        "yr",
        "yrs",
        "experience",
        "experienced",
    ]

    if not any(
        keyword in text
        for keyword in experience_keywords
    ):
        return None

    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?|yr)\b",
        r"(?:at\s+least|minimum\s+of?|minimum)\s+(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?|yr)\s+of\s+experience",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
        )

        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None

    return None


def _is_experience_requirement(
    requirement: str,
) -> bool:
    """Return True when a requirement represents experience."""
    return _extract_experience_requirement(
        requirement
    ) is not None


def _skill_matches(
    requirement: str,
    skills: list[str],
) -> bool:
    """Check whether a requirement matches one of the candidate skills."""
    requirement = _normalise_requirement(
        requirement
    )

    # Normalize common technology naming differences.
    aliases = {
        "node.js": "node",
        "nodejs": "node",
        "next.js": "next",
        "postgres": "postgresql",
        "mongo": "mongodb",
    }

    requirement = aliases.get(
        requirement,
        requirement,
    )

    for skill in skills:
        normalized_skill = aliases.get(
            skill,
            skill,
        )

        if (
            requirement == normalized_skill
            or requirement in normalized_skill
            or normalized_skill in requirement
        ):
            return True

    return False


def _experience_matches(
    candidate: dict[str, Any],
    requirement: str,
) -> bool:
    """Check whether a candidate satisfies an experience requirement."""
    minimum = _extract_experience_requirement(
        requirement
    )

    if minimum is None:
        return False

    try:
        candidate_experience = float(
            candidate.get(
                "experience_years",
                0,
            )
        )
    except (
        TypeError,
        ValueError,
    ):
        candidate_experience = 0.0

    return candidate_experience >= minimum


def _requirement_matches(
    candidate: dict[str, Any],
    requirement: str,
) -> bool:
    """Match either a skill or experience requirement."""
    if _is_experience_requirement(
        requirement
    ):
        return _experience_matches(
            candidate,
            requirement,
        )

    return _skill_matches(
        requirement,
        _normalise_skills(
            candidate.get("skills")
        ),
    )


def _matched_requirements(
    candidate: dict[str, Any],
    requirements: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """
    Return matched and missing must-have requirements.
    """
    matched = []
    missing = []

    for requirement in requirements.get(
        "must_have",
        [],
    ):
        requirement = str(requirement)

        if _requirement_matches(
            candidate,
            requirement,
        ):
            matched.append(requirement)
        else:
            missing.append(requirement)

    return matched, missing


# ---------------------------------------------------------------------------
# JD / Requirements
# ---------------------------------------------------------------------------

def parse_jd(state: AgentState) -> dict:
    """
    Extract the original job description.

    During follow-up refinement, preserve the original JD.
    """
    existing_jd = state.get("jd_text")

    if existing_jd:
        return {
            "jd_text": existing_jd,
        }

    message = _latest_human_message(state)

    if not message:
        raise ValueError(
            "No human message containing a job description was found."
        )

    return {
        "jd_text": message,
    }


def _apply_simple_refinement(
    requirements: dict[str, Any],
    refinement: str,
) -> dict[str, Any]:
    """
    Apply common conversational refinements deterministically.
    """
    result = {
        "must_have": list(
            requirements.get(
                "must_have",
                [],
            )
        ),
        "nice_to_have": list(
            requirements.get(
                "nice_to_have",
                [],
            )
        ),
    }

    text = refinement.lower()

    known_skills = [
        "docker",
        "kubernetes",
        "aws",
        "azure",
        "gcp",
        "redis",
        "postgresql",
        "mysql",
        "mongodb",
        "django",
        "fastapi",
        "flask",
        "python",
        "javascript",
        "typescript",
        "react",
        "next.js",
        "node.js",
        "node",
    ]

    detected = [
        skill
        for skill in known_skills
        if skill.lower() in text
    ]

    preference_phrases = [
        "prefer",
        "preferred",
        "nice to have",
        "bonus",
        "would like",
        "ideally",
        "prioritize",
        "prioritise",
    ]

    required_phrases = [
        "must have",
        "must-have",
        "required",
        "mandatory",
        "require ",
    ]

    is_preference = any(
        phrase in text
        for phrase in preference_phrases
    )

    is_required = any(
        phrase in text
        for phrase in required_phrases
    )

    if is_required and not is_preference:
        target = result["must_have"]
    else:
        target = result["nice_to_have"]

    for skill in detected:
        if (
            skill not in result["must_have"]
            and skill not in result["nice_to_have"]
        ):
            target.append(skill)

    return result


def extract_requirements_node(
    state: AgentState,
) -> dict:
    """
    Extract requirements from the JD or refine existing requirements.
    """
    jd_text = state.get("jd_text")

    if not jd_text:
        raise ValueError(
            "jd_text is missing from AgentState."
        )

    current = state.get(
        "requirements"
    ) or {}

    latest_message = _latest_human_message(
        state
    )

    # Initial JD extraction.
    if not current:
        requirements = extract_requirements.invoke(
            {
                "jd": jd_text,
            }
        )

        requirements.setdefault(
            "must_have",
            [],
        )
        requirements.setdefault(
            "nice_to_have",
            [],
        )

        return {
            "requirements": requirements,
        }

    # Conversational refinement.
    refined = _apply_simple_refinement(
        current,
        latest_message,
    )

    return {
        "requirements": refined,
    }


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def search_resumes_node(
    state: AgentState,
) -> dict:
    """
    Search the resume collection using all current requirements.
    """
    requirements = state.get(
        "requirements"
    ) or {}

    must_have = requirements.get(
        "must_have",
        [],
    )

    nice_to_have = requirements.get(
        "nice_to_have",
        [],
    )

    query_parts = [
        *must_have,
        *nice_to_have,
    ]

    if not query_parts:
        raise ValueError(
            "No requirements are available for resume search."
        )

    query = ", ".join(
        str(item)
        for item in query_parts
    )

    candidate_pool = search_resumes.invoke(
        {
            "query": query,
            "top_k": 30,
        }
    )

    unique = []
    seen = set()

    for candidate in candidate_pool:
        candidate_id = candidate.get(
            "id"
        )

        if not candidate_id:
            continue

        if candidate_id in seen:
            continue

        seen.add(candidate_id)
        unique.append(candidate)

    return {
        "candidate_pool": unique[:30],
    }


# ---------------------------------------------------------------------------
# Initial ranking
# ---------------------------------------------------------------------------

def _score_initial_candidate(
    candidate: dict[str, Any],
    requirements: dict[str, Any],
) -> tuple[int, list[str], list[str]]:
    """
    Score a candidate deterministically.

    Scoring:
        must-have skills/experience: 70 points
        nice-to-have skills:         20 points
        experience strength:         10 points
    """
    must_have = requirements.get(
        "must_have",
        [],
    )

    nice_to_have = requirements.get(
        "nice_to_have",
        [],
    )

    matched_required, missing_required = (
        _matched_requirements(
            candidate,
            requirements,
        )
    )

    required_score = 0

    if must_have:
        required_score = int(
            70
            * len(matched_required)
            / len(must_have)
        )

    preferred_matches = 0

    for requirement in nice_to_have:
        if _requirement_matches(
            candidate,
            str(requirement),
        ):
            preferred_matches += 1

    preferred_score = 0

    if nice_to_have:
        preferred_score = int(
            20
            * preferred_matches
            / len(nice_to_have)
        )

    try:
        experience = float(
            candidate.get(
                "experience_years",
                0,
            )
        )
    except (
        TypeError,
        ValueError,
    ):
        experience = 0

    # Experience contributes a small bonus once the candidate
    # satisfies the actual experience requirement.
    experience_score = 0

    experience_requirements = [
        str(requirement)
        for requirement in must_have
        if _is_experience_requirement(
            str(requirement)
        )
    ]

    if experience_requirements:
        if all(
            _experience_matches(
                candidate,
                requirement,
            )
            for requirement in experience_requirements
        ):
            experience_score = 10
    elif experience >= 2:
        experience_score = 10
    elif experience > 0:
        experience_score = 5

    score = min(
        100,
        required_score
        + preferred_score
        + experience_score,
    )

    return (
        score,
        matched_required,
        missing_required,
    )


def _deterministic_initial_shortlist(
    candidates: list[dict[str, Any]],
    requirements: dict[str, Any],
) -> list[dict[str, Any]]:
    """Rank candidates and return the top 10."""
    ranked = []

    for candidate in candidates:
        score, matched, missing = (
            _score_initial_candidate(
                candidate,
                requirements,
            )
        )

        ranked.append(
            {
                **candidate,
                "score": score,
                "_matched_required": matched,
                "_missing_required": missing,
            }
        )

    ranked.sort(
        key=lambda item: (
            item.get("score", 0),
            item.get(
                "similarity_score",
                0,
            ),
            item.get(
                "experience_years",
                0,
            ),
        ),
        reverse=True,
    )

    result = []

    for candidate in ranked[:10]:
        result.append(
            {
                **candidate,
                "name": candidate.get(
                    "name",
                    candidate.get("id"),
                ),
            }
        )

    return result


def rank_initial_screen(
    state: AgentState,
) -> dict:
    """
    Initial screening round.

    The ranking itself is deterministic so the system remains reliable
    when the LLM is rate-limited.
    """
    candidate_pool = state.get(
        "candidate_pool",
        [],
    )

    requirements = state.get(
        "requirements"
    ) or {}

    if not candidate_pool:
        return {
            "shortlist": [],
            "round": "initial",
        }

    shortlist = _deterministic_initial_shortlist(
        candidate_pool[:30],
        requirements,
    )

    enriched = []

    for candidate in shortlist:
        candidate.pop(
            "_matched_required",
            None,
        )
        candidate.pop(
            "_missing_required",
            None,
        )

        enriched.append(candidate)

    return {
        "shortlist": enriched[:10],
        "round": "initial",
    }


# ---------------------------------------------------------------------------
# Deep analysis
# ---------------------------------------------------------------------------

def rank_deep_analysis(
    state: AgentState,
) -> dict:
    """
    Perform detailed evidence-based analysis of the top 10.
    """
    shortlist = state.get(
        "shortlist",
        [],
    )

    requirements = state.get(
        "requirements"
    ) or {}

    if not shortlist:
        return {
            "shortlist": [],
            "round": "deep",
        }

    analyzed = []

    for candidate in shortlist[:10]:
        matched, missing = _matched_requirements(
            candidate,
            requirements,
        )

        strengths = []

        for requirement in matched:
            if _is_experience_requirement(
                requirement
            ):
                strengths.append(
                    f"Meets the {requirement} requirement."
                )
            else:
                strengths.append(
                    f"Has {requirement} experience."
                )

        # Add useful preferred skills to strengths.
        for requirement in requirements.get(
            "nice_to_have",
            [],
        ):
            if _requirement_matches(
                candidate,
                str(requirement),
            ):
                strengths.append(
                    f"Also has preferred {requirement} experience."
                )

        gaps = []

        for requirement in missing:
            gaps.append(
                f"{requirement} is not clearly verified."
            )

        try:
            experience = float(
                candidate.get(
                    "experience_years",
                    0,
                )
            )
        except (
            TypeError,
            ValueError,
        ):
            experience = 0

        reasoning_parts = []

        if matched:
            reasoning_parts.append(
                "Matches: "
                + ", ".join(matched)
            )

        if missing:
            reasoning_parts.append(
                "Missing or unverified: "
                + ", ".join(missing)
            )

        if not reasoning_parts:
            reasoning_parts.append(
                "No explicit requirement evidence was available."
            )

        reasoning_parts.append(
            f"Recorded experience: {experience:g} years."
        )

        analyzed.append(
            {
                **candidate,
                "reasoning": " ".join(
                    reasoning_parts
                ),
                "strengths": strengths[:6],
                "gaps": gaps[:6],
            }
        )

    return {
        "shortlist": analyzed[:10],
        "round": "deep",
    }


# ---------------------------------------------------------------------------
# Final recommendation
# ---------------------------------------------------------------------------

def _final_recommendation(
    candidate: dict[str, Any],
    requirements: dict[str, Any],
) -> tuple[str, list[str]]:
    """
    Determine hire/no-hire/borderline from verified evidence.
    """
    matched, missing = _matched_requirements(
        candidate,
        requirements,
    )

    must_have = requirements.get(
        "must_have",
        [],
    )

    try:
        experience = float(
            candidate.get(
                "experience_years",
                0,
            )
        )
    except (
        TypeError,
        ValueError,
    ):
        experience = 0

    suggestions = []

    if missing:
        for requirement in missing:
            suggestions.append(
                f"Verify or develop experience with {requirement}."
            )

        # Any missing mandatory requirement prevents a direct hire.
        if must_have:
            return (
                "no-hire",
                suggestions[:5],
            )

    # All mandatory requirements are satisfied.
    if must_have and len(matched) == len(
        must_have
    ):
        return (
            "hire",
            [],
        )

    # If there were no must-have requirements,
    # avoid automatically claiming a hire.
    if not must_have:
        return (
            "borderline",
            [
                "Clarify the core mandatory requirements before making a final hiring decision."
            ],
        )

    return (
        "borderline",
        suggestions[:5],
    )


def rank_final_recommendation(
    state: AgentState,
) -> dict:
    """
    Produce final hire/no-hire/borderline recommendations.
    """
    shortlist = state.get(
        "shortlist",
        [],
    )

    requirements = state.get(
        "requirements"
    ) or {}

    if not shortlist:
        return {
            "shortlist": [],
            "round": "final",
        }

    final = []

    for candidate in shortlist[:10]:
        recommendation, suggestions = (
            _final_recommendation(
                candidate,
                requirements,
            )
        )

        final.append(
            {
                **candidate,
                "hire_recommendation": recommendation,
                "improvement_suggestions": suggestions,
            }
        )

    return {
        "shortlist": final[:10],
        "round": "final",
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def generate_report_node(
    state: AgentState,
) -> dict:
    """Format the final shortlist into a markdown report."""
    shortlist = state.get(
        "shortlist",
        [],
    )

    candidate_pool = state.get(
        "candidate_pool",
        [],
    )

    lines = [
        "# Resume Matching Report",
        "",
        f"Candidates evaluated: {len(candidate_pool)}",
        f"Shortlist: {len(shortlist)}",
        "",
    ]

    for index, candidate in enumerate(
        shortlist,
        start=1,
    ):
        candidate_id = candidate.get(
            "id",
            "unknown",
        )

        name = candidate.get(
            "name",
            candidate_id,
        )

        score = candidate.get(
            "score",
            "N/A",
        )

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

        reasoning = candidate.get(
            "reasoning"
        )

        if reasoning:
            lines.append(
                f"- **Reasoning:** {reasoning}"
            )

        strengths = candidate.get(
            "strengths",
            [],
        )

        if strengths:
            lines.append(
                "- **Strengths:**"
            )

            for strength in strengths:
                lines.append(
                    f"  - {strength}"
                )

        gaps = candidate.get(
            "gaps",
            [],
        )

        if gaps:
            lines.append(
                "- **Gaps:**"
            )

            for gap in gaps:
                lines.append(
                    f"  - {gap}"
                )

        suggestions = candidate.get(
            "improvement_suggestions",
            [],
        )

        if suggestions:
            lines.append(
                "- **Improvement suggestions:**"
            )

            for suggestion in suggestions:
                lines.append(
                    f"  - {suggestion}"
                )

        lines.append("")

    return {
        "report": "\n".join(lines),
    }


# ---------------------------------------------------------------------------
# Human feedback
# ---------------------------------------------------------------------------

def human_feedback_node(
    state: AgentState,
) -> dict:
    """Human feedback interrupt point."""
    return {}


def _classify_intent(
    text: str,
) -> str:
    """Classify conversational follow-up intent."""
    text = text.lower().strip()

    if any(
        phrase in text
        for phrase in [
            "compare",
            "comparison",
            "side by side",
        ]
    ):
        return "compare"

    if any(
        phrase in text
        for phrase in [
            "why did",
            "why does",
            "why was",
            "why ",
            "explain",
        ]
    ):
        return "explain"

    if any(
        phrase in text
        for phrase in [
            "refine",
            "prefer",
            "preferred",
            "prioritize",
            "prioritise",
            "change requirement",
            "change the requirement",
            "make docker",
            "add docker",
            "remove",
            "require ",
            "requirements",
        ]
    ):
        return "refine"

    if text in {
        "done",
        "finish",
        "stop",
        "end",
        "exit",
        "quit",
    }:
        return "done"

    return "refine"


def route_after_feedback(
    state: AgentState,
) -> str:
    """Route the graph based on the latest conversational intent."""
    intent = state.get(
        "last_intent"
    )

    if intent in {
        "refine",
        "compare",
        "explain",
        "done",
    }:
        if intent == "refine":
            return "extract_requirements"

        if intent == "compare":
            return "compare"

        if intent == "explain":
            return "human_feedback"

        return "__end__"

    if isinstance(
        intent,
        str,
    ):
        classified = _classify_intent(
            intent
        )

        if classified == "refine":
            return "extract_requirements"

        if classified == "compare":
            return "compare"

        if classified == "explain":
            return "human_feedback"

        if classified == "done":
            return "__end__"

    return "__end__"