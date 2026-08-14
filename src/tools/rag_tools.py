from langchain_core.tools import tool


@tool
def search_resumes(
    query: str,
    top_k: int = 10,
) -> list[dict]:
    """
    Search the indexed resume collection for candidates relevant
    to a job description or search query.

    Args:
        query: Job description, skills, experience requirements,
            or natural-language candidate search criteria.
        top_k: Maximum number of candidate results to return.

    Returns:
        A list of candidate dictionaries. Each candidate contains
        at least:
            - id
            - name
            - snippet
            - similarity_score
    """

    # TODO: wire to the actual Milestone 2 HybridSearcher /
    # resume_rag.py implementation.
    #
    # Milestone 2 currently exposes:
    #
    #   HybridSearcher.search(
    #       job_description=query,
    #       top_k=top_k,
    #   )
    #
    # That implementation depends on the Milestone 2
    # retrieval package, which is not part of this Step 1
    # repository scope.

    return []