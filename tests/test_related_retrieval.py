"""Structure selection tests with synthetic passages; no model calls/downloads."""
from types import SimpleNamespace

import numpy as np

from sibau.related_retrieval import enrich_candidates, select_context, expand_structure_query


def chunk(cid, body, section="Introduction", doc="University Rules"):
    return {"id": cid, "body": body, "text": body, "section": section, "doc": doc}


def test_admission_rubric_is_discovered_despite_bad_inherited_heading():
    chunks = [
        chunk("rules-0000", "Master's admission criteria require a previous degree and interview.", "Admission Criteria"),
        chunk("rules-0001", "In some cases candidates require transcript assessment.", "Admission Criteria"),
        chunk("rules-0040", "Admission Rubric for Master's Program. Admission Scoring Criteria. Entrance exam, essay, interview.", "Attendance Policy"),
        chunk("rules-0041", "Admission Rubric for PhD Program. Admission Scoring Criteria. Research proposal.", "Attendance Policy"),
    ]
    r = SimpleNamespace(chunks=chunks)
    scores = np.zeros(len(chunks))
    candidates = enrich_candidates(r, "How is Master's admission decided?", [0], scores, scores)
    assert 2 in candidates and 1 in candidates
    assert 3 not in candidates
    selected, roles = select_context(r, "How is Master's admission decided?", [0, 1, 2], 3)
    assert selected == [0, 2, 1]
    assert roles[2] == "related_table_or_rubric"


def test_combined_grade_table_is_kept_ahead_of_generic_grade_mentions():
    table = "Grading Policy Percentage (Theory) Percentage (Practical) A 90-100 40-50 B 80-89 30-39 C 70-79 20-29"
    r = SimpleNamespace(chunks=[chunk("doc-0000", "Merit positions depend on the number of A grades."),
                               chunk("doc-0042", table)])
    scores = np.zeros(2)
    candidates = enrich_candidates(r, "What percentage do I need for an A grade?", [0], scores, scores)
    assert 1 in candidates
    selected, roles = select_context(r, "What percentage do I need for an A grade?", [0, 1], 2)
    assert selected == [1, 0]
    assert roles[1] == "grading_table"


def test_practical_table_continuation_uses_previous_chunk_label():
    r = SimpleNamespace(chunks=[
        chunk("grades-0007", "Final letter grade for practical exam is converted on the following basis.", "Assessment"),
        chunk("grades-0008", "A 40-50 4.0 B 30-39 3.0 C 20-29 2.0", "Assessment"),
    ])
    selected, _ = select_context(r, "How are practical marks converted to grades?", [0, 1], 2)
    assert selected[0] == 1


def test_continuation_never_crosses_documents_or_program_heading():
    r = SimpleNamespace(chunks=[
        chunk("rules-0000", "Master's admission eligibility criteria.", "Master's Admission Criteria"),
        chunk("rules-0001", "Candidates need a research proposal.", "PhD Admission Criteria"),
        chunk("other-0001", "Candidates need a transcript.", "Master's Admission Criteria", "Other Rules"),
    ])
    candidates = enrich_candidates(r, "Master's admission eligibility?", [0], np.zeros(3), np.zeros(3))
    assert candidates == [0]


def test_unrelated_queries_keep_original_rank_order_and_budget():
    r = SimpleNamespace(chunks=[chunk(f"doc-{i:04}", "General policy text.") for i in range(5)])
    selected, _ = select_context(r, "What are the hostel silence hours?", [3, 1, 4, 2, 0], 3)
    assert selected == [3, 1, 4]
    expanded = expand_structure_query("What is the tuition fee?", "original query")
    assert expanded == "original query"


def test_eligibility_does_not_inject_or_reserve_scoring_rubrics():
    from sibau.related_retrieval import admission_kind, rerank_query
    query = "What are the PhD admission requirements?"
    expanded = expand_structure_query(query, "legacy scoring comprehensive examination research proposal")
    assert admission_kind(query) == "eligibility"
    assert "scoring" not in expanded and "research proposal" not in expanded
    assert rerank_query(query, expanded) == query
    r = SimpleNamespace(chunks=[
        chunk("rules-0100", "Academic eligibility for PhD admission requires Master's degree and CGPA.", "Admission Criteria (PhD)"),
        chunk("rules-0500", "Admission Rubric for PhD Program. Admission Scoring Criteria. Research proposal.")])
    candidates = enrich_candidates(r, query, [0], np.zeros(2), np.zeros(2))
    assert candidates == [0]
    selected, roles = select_context(r, query, [0, 1], 2)
    assert roles[0] == "admission_criteria_anchor"
    assert all(role != "related_table_or_rubric" for role in roles.values())


def test_phd_admission_anchor_survives_wrong_phase_highest_neural_rank():
    r = SimpleNamespace(chunks=[
        chunk("rules-0010", "After completing coursework, candidates take a comprehensive examination.", "Comprehensive Examination", "Postgraduate Rules"),
        chunk("rules-0040", "Academic eligibility for PhD admission requires Master's degree and CGPA.", "Admission Criteria (PhD)", "Postgraduate Rules"),
        chunk("rules-0041", "Candidates attend an interview and submit a research proposal.", "Admission Criteria (PhD)", "Postgraduate Rules"),
        chunk("rules-0080", "PhD admission policy for MBA Degree Holders is provisional.", "Special admission", "Postgraduate Rules"),
    ])
    selected, roles = select_context(r, "What are the PhD admission requirements in the Postgraduate Rules?", [0, 3, 1, 2], 3)
    assert selected[:2] == [1, 2]
    assert 0 not in selected and 3 not in selected
    assert roles[1] == "admission_criteria_anchor"


def test_continuation_is_selected_from_anchor_below_first_two_ranks():
    r = SimpleNamespace(chunks=[
        chunk("other-0000", "Candidates should contact the office."),
        chunk("other-0002", "General entry-test procedure."),
        chunk("other-0004", "General registration procedure."),
        chunk("rules-0030", "Master's academic eligibility requires a bachelor's degree.", "Master's Admission Criteria"),
        chunk("rules-0031", "In some cases candidates need transcript assessment.", "Master's Admission Criteria"),
    ])
    selected, roles = select_context(r, "What bachelor's degree is required for MS admission?", [0, 1, 2, 3, 4], 5)
    assert selected[:2] == [3, 4]
    assert roles[4] == "forward_continuation"


def test_grading_rerank_query_stays_on_the_v3_path():
    from sibau.related_retrieval import rerank_query
    query = "What percentage do I need for an A grade?"
    expanded = expand_structure_query(query, query)
    assert rerank_query(query, expanded) == expanded


def test_explicit_admission_continuation_can_cross_a_subheading():
    r = SimpleNamespace(chunks=[
        chunk("rules-0040", "Academic eligibility for PhD admission requires a Master's degree. Presently,", "PhD Admission Criteria"),
        chunk("rules-0041", "Are accepted for admission in Doctorate programs. Interview performance and research proposal follow.", "Subject GRE by ETS"),
        chunk("rules-0042", "After coursework candidates take the comprehensive examination.", "Comprehensive Examination"),
    ])
    scores = np.zeros(3)
    query = "What are the PhD admission requirements?"
    candidates = enrich_candidates(r, query, [0], scores, scores)
    assert 1 in candidates and 2 not in candidates
    selected, roles = select_context(r, query, [0, 1, 2], 5)
    assert selected == [0, 1]
    assert roles[1] == "forward_continuation"


def test_financial_and_procedural_admission_keep_legacy_query_and_ranking():
    from sibau.related_retrieval import admission_route, admission_kind, rerank_query
    examples = [
        ("What is the total admission cost for BS students?", "fees"),
        ("How much do I have to pay at the time of admission?", "fees"),
        ("Can a student get provisional admission if the HSC result is not announced yet?", "procedure"),
        ("What documents are required for admission?", "procedure"),
    ]
    r = SimpleNamespace(chunks=[
        chunk("fees-0000", "Undergraduate admission fee schedule and total cost."),
        chunk("rules-0040", "Academic eligibility for admission requires a previous degree.", "Admission Criteria"),
        chunk("rules-0041", "Candidates need transcript assessment.", "Admission Criteria"),
    ])
    scores = np.zeros(3)
    for query, route in examples:
        assert admission_route(query) == route
        assert admission_kind(query) is None
        assert expand_structure_query(query, "legacy expansion") == "legacy expansion"
        assert rerank_query(query, "legacy expansion") == "legacy expansion"
        assert enrich_candidates(r, query, [0], scores, scores) == [0]
        selected, roles = select_context(r, query, [0, 1, 2], 3)
        assert selected == [0, 1, 2]
        assert set(roles.values()) == {"reranked"}


def test_forward_reservation_cannot_come_from_an_unselected_anchor():
    r = SimpleNamespace(chunks=[
        chunk("first-0000", "Master's academic eligibility requires a bachelor's degree.", "Master's Admission Criteria"),
        chunk("second-0010", "Master's academic eligibility requires a previous degree.", "Master's Admission Criteria"),
        chunk("second-0011", "Candidates need transcript assessment.", "Master's Admission Criteria"),
        chunk("other-0000", "Selection interviews assess applicants."),
    ])
    selected, roles = select_context(r, "What are the Master's admission requirements?", [0, 3, 1, 2], 2)
    assert selected == [0, 3]
    assert "forward_continuation" not in roles.values()
