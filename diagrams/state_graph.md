# Resume Matching Agent State Graph

```mermaid
flowchart TD
    START --> parse_jd
    parse_jd --> extract_requirements
    extract_requirements --> search_resumes
    search_resumes --> rank_initial_screen
    rank_initial_screen --> rank_deep_analysis
    rank_deep_analysis --> rank_final_recommendation
    rank_final_recommendation --> generate_report
    generate_report --> human_feedback

    human_feedback -->|refine| extract_requirements
    human_feedback -->|compare| compare_candidates
    compare_candidates --> human_feedback
    human_feedback -->|explain| human_feedback
    human_feedback -->|done| END