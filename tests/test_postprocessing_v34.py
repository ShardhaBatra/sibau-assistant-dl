"""Postprocessing failures with independent synthetic values and wording."""
from sibau.evidence_text import numeric_values, source_units
from sibau.evidence_selection import recover_literal_citations, select_passages
from sibau.grounding import answer_checks, finalize_answer, source_excerpt
from sibau.rag import numeric_claim_warnings


def test_equivalent_clock_currency_and_list_labels_but_not_different_time():
    chunks = [{"body": "Quiet time is 10.30 p.m. to 5.00 a.m. Charge Rs. 1,250.00."}]
    assert numeric_claim_warnings("1. Quiet time is 10:30 p.m. to 5:00 a.m.\n2. Charge Rs. 1250.", "", chunks) == []
    assert numeric_claim_warnings("Quiet time is 10:30 a.m. to 5:00 a.m.", "", chunks)
    assert numeric_claim_warnings("Charge Rs. 2,500.", "", chunks)
    assert numeric_values("The fee is 2.") == {"2"}
    assert numeric_values("3. A formatting-only list item.") == set()


def test_correctly_cited_clock_answer_is_preserved():
    chunks = [{"id": "quiet", "body": "Quiet hours run from 10.30 p.m. to 5.00 a.m."}]
    answer = "Quiet hours run from 10:30 p.m. to 5:00 a.m. [1]"
    assert answer_checks(answer, "What are quiet hours?", chunks) == []
    result = finalize_answer("What are quiet hours?", chunks, answer)
    assert result["answer_origin"] == "model" and result["answer"] == answer


def test_list_boundaries_keep_labels_and_do_not_split_currency_or_clocks():
    text = "a. Tuition is waived. b. Other fees have a 40% concession. Quiet time is 10.30 p.m. to 5.00 a.m."
    units = source_units(text)
    assert units[0]["text"] == "a. Tuition is waived."
    assert units[1]["text"] == "b. Other fees have a 40% concession."
    assert units[2]["text"] == "Quiet time is 10.30 p.m. to 5.00 a.m."
    assert all(text[u["start"]:u["end"]] == u["text"] for u in units)


def test_fallback_excludes_contents_and_keeps_anchor_continuation():
    chunks = [
        {"id": "rules-0000", "doc": "Rules", "section": "Contents", "body": "Table of Contents. PhD Admission ....... 8. PhD Requirements ....... 9. PhD Policy ....... 10."},
        {"id": "rules-0003", "doc": "Rules", "section": "PhD Admission Criteria", "body": "Academic eligibility requires a previous Master's degree. Presently,"},
        {"id": "rules-0004", "doc": "Rules", "section": "Admission Tests", "body": "Applicants are accepted for admission after interview performance and a research proposal."},
    ]
    passages = select_passages("What are the PhD admission requirements?", chunks)
    assert {p["chunk_index"] for p in passages} == {1, 2}
    assert "Contents" not in source_excerpt("What are PhD admission requirements?", chunks)


def test_disability_concession_clause_is_complete_without_admissions_noise():
    chunks = [
        {"id": "access", "section": "Admissions", "body": "Applicants with disabilities are given advice on fee concessions and application requirements."},
        {"id": "fees", "section": "Services for students with disabilities", "body": "a. Equipment is available. f. Full tuition waiver and 40% concessions on other fee components such as registration and examination fees. g. Alternate entrance tests are available."},
    ]
    text = source_excerpt("What fee concessions are given to disabled students?", chunks)
    assert "40%" in text and "registration and examination fees." in text
    assert "application requirements" not in text


def test_inflected_accreditation_does_not_cause_false_refusal():
    chunks = [{"id": "accredit", "doc": "Prospectus", "body": "Engineering programs are recognized by the Engineering Council. Business programs are accredited by the Business Council."}]
    text = source_excerpt("What accreditations and recognitions are mentioned in the prospectus?", chunks)
    assert "Engineering Council" in text and "Business Council" in text


def test_refund_exception_is_kept_with_general_rule():
    chunks = [{"id": "refund", "body": "Summer fees are non-refundable. If a course is cancelled, the course fee is refunded when claimed within 45 days."}]
    text = source_excerpt("Are summer fees refundable?", chunks)
    assert "non-refundable" in text and "cancelled" in text and "45 days" in text
    # An uncited quotation omitting the exception must not get a made-up citation.
    assert recover_literal_citations("Are summer fees refundable?", "Summer fees are non-refundable.", chunks) is None


def test_citation_recovery_requires_all_sentences_and_preserves_negation():
    chunks = [{"id": "library", "body": "Library overdue charges are Rs. 7 per book per day. Borrowers do not pay cash to staff."}]
    exact = "According to the context, library overdue charges are Rs. 7 per book per day."
    recovered = finalize_answer("What are the overdue charges?", chunks, exact)
    assert recovered["answer_origin"] == "citation_recovered" and "[1]" in recovered["answer"]
    assert recover_literal_citations("How should I pay?", "Borrowers pay cash to staff.", chunks) is None
    assert recover_literal_citations("What are overdue charges?", "The tuition waiver is Rs. 7 per day.", chunks) is None
    assert recover_literal_citations("What are overdue charges?", exact + " Payment is due within 3 days.", chunks) is None


def test_duration_and_repetition_remain_blocked():
    chunks = [{"id": "medical", "body": "Medical help is provided by a vehicle available 24 hours."}]
    assert answer_checks("The ambulance arrives within five minutes [1].", "What medical help is available?", chunks)
    result = finalize_answer("What medical help is available?", chunks, "The ambulance arrives in 5 minutes [1].")
    assert "5 minutes" not in result["answer"] and result["answer_origin"] == "source_excerpt"


def test_undergraduate_documents_do_not_include_a_graduate_list_before_or_after():
    text = ("For Graduate Program: • Graduation marks for interview. "
            "Registration and Enrollment: Submit the following documents: "
            "For Undergraduate Program: • School certificate. • Six photographs. • Identity card copy. "
            "For Graduate Program: • Graduation degree certificate.")
    answer = source_excerpt("What documents must I submit for undergraduate enrollment?", [{"id": "docs", "body": text}])
    assert "School certificate" in answer and "Identity card copy" in answer
    assert "Graduation" not in answer


def test_composition_question_prefers_members_to_a_meeting_schedule():
    chunks = [{"id": "committee", "section": "Quality Committee", "body":
               "The Quality Committee shall be composed of department representatives and the Registrar. "
               "The Quality Committee holds one meeting to discuss quality activities."}]
    answer = source_excerpt("Who is on the Quality Committee?", chunks)
    assert "department representatives" in answer and "holds one meeting" not in answer


def test_medical_exception_and_absolute_attendance_clause_are_both_preserved():
    chunks = [
        {"id": "exception", "body": "Attendance shortage can be considered by the committee if documentary evidence of hospitalization is provided."},
        {"id": "absolute", "body": "The department forwards short attendance cases. In no case short attendance can be considered for examinations."},
        {"id": "blank", "body": "Medical reason for short attendance: " + "_" * 150},
    ]
    answer = source_excerpt("Can I sit an exam with short attendance for a medical reason?", chunks)
    assert "hospitalization" in answer and "In no case" in answer
    assert "_" * 10 not in answer


def test_long_source_sentence_is_not_cut_at_ninety_words():
    text = "The registration requirement is " + "supporting evidence " * 60 + "and the signed declaration."
    answer = source_excerpt("What is the registration requirement?", [{"id": "long", "body": text}])
    assert text in answer
