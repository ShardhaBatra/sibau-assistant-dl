"""Real failure modes exercised with synthetic evidence; no model inference."""
from sibau.grounding import (answer_checks, finalize_answer, select_generation_context,
                             structured_answer)
from sibau.prompts import is_refusal


def fee(doc="Fee Structure Main Campus 2030-31", section="UNDERGRADUATE PROGRAMS", total=135):
    text = (f"Admission Fee: Rs. 10. Tuition Fee: Rs. 120. Library Security (Refundable): Rs. 5. "
            f"Total Fees at the Time of Admission: Rs. {total}.")
    return {"id": doc + section, "doc": doc, "section": section, "body": text}


def test_fee_scope_excludes_history_and_other_programs_without_mutating_evidence():
    current = fee()
    old = fee("Fee Structure 2020-21")
    mba = fee(section="GRADUATE PROGRAMS (MBA)")
    candidates = [old, mba, current]
    result = select_generation_context("What is the total admission cost for BS students?", candidates)
    assert result == [current]
    assert candidates == [old, mba, current]
    assert select_generation_context("What is tuition for undergraduate students in 2020-21?", candidates) == [old]
    # Unknown future year is not silently mapped onto an existing schedule.
    assert select_generation_context("What is tuition for BS in 2040?", candidates) == candidates
    assert select_generation_context("Compare BS and MBA fees", candidates) == candidates


def test_totals_come_from_validated_source_fields_not_fixed_benchmark_amounts():
    result = structured_answer("What is the total cost at admission?", [fee()])
    assert "Rs. 135" in result and "[1]" in result and "2030-31" in result
    assert structured_answer("What is the total cost at admission?", [fee(total=999)]) is None
    assert structured_answer("What is the total cost at admission?", [fee(), fee(total=140)]) is None
    changed = fee()
    changed["body"] = changed["body"].replace("120", "125").replace("135", "140")
    assert structured_answer("What is the total cost at admission?", [fee(), changed]) is None
    assert structured_answer("What is tuition?", [fee()]) is None
    assert structured_answer("What is the admission cost after a waiver?", [fee()]) is None


def test_grade_renderer_preserves_boundaries_and_units_from_source():
    table = {"id": "table", "doc": "Academic Rules", "body":
             "Grading Policy GP Percentage (Theory) Percentage (Practical) A 4.0 91 and above 47-50 A- 3.6 85-90 44-46"}
    text = structured_answer("What percentage is needed for an A grade?", [table])
    assert "91 and above" in text and "47-50" in text and "more than" not in text
    assert "3.6 grade points" in structured_answer("What GPA is an A- grade worth?", [table])
    assert "47-50%" not in text


def test_waiver_category_and_donor_condition_are_bound_to_source_row():
    chunk = {"id": "waivers", "doc": "Fee Schedule", "body":
             "Fee waivers for self-paying students: - BBA, BSCS/SE: fee waiver of Rs. 17,000. "
             "If paid by a donor or organization, the full fee is charged. "
             "- BS Maths: fee waiver of Rs. 30,000. If paid by a donor or organization, the full fee is charged."}
    result = structured_answer("Is there a fee waiver for BS Computer Science students?", [chunk])
    assert "17,000" in result and "30,000" not in result and "donor or organization" in result
    assert structured_answer("Is there a fee waiver for BS students?", [chunk]) is None
    assert structured_answer("Is there a fee waiver for BBA Agribusiness?", [chunk]) is None


def test_phd_progression_is_not_entrance_eligibility_or_masters_cgpa():
    eligibility = {"id": "entry", "section": "PhD Admission Eligibility", "body": "Candidate needs CGPA 3.0 for admission."}
    progress = {"id": "progress", "section": "PhD Course Assessment", "body": "A scholar requires CGPA 3.0 at end of each semester; probation applies."}
    masters = {"id": "masters", "section": "Master's Course Assessment", "body": "Master candidates require CGPA 2.2 each semester; probation applies."}
    assert select_generation_context("What CGPA must PhD scholars maintain?", [eligibility, masters, progress]) == [progress]
    assert select_generation_context("What is PhD admission eligibility?", [eligibility, progress]) == [eligibility, progress]


def test_program_scope_comes_from_parent_heading_not_a_hardcoded_cgpa():
    corpus = [
        {"id": "mhead", "doc": "Rules", "section": "7. Assessment Policy (Master's Program)", "body": "Master policy."},
        {"id": "master", "doc": "Rules", "section": "7.1 Course Assessment", "body": "The minimum requirement at the end of each semester is CGPA 3.5; probation applies."},
        {"id": "phead", "doc": "Rules", "section": "9. Assessment Policy (PhD Programs)", "body": "PhD policy."},
        {"id": "phd", "doc": "Rules", "section": "9.1 Course Assessment", "body": "The minimum requirement at the end of each semester is CGPA 3.2; probation applies."},
    ]
    assert select_generation_context("What CGPA must PhD scholars maintain?", [corpus[1], corpus[3]], corpus) == [corpus[3]]


def test_supported_citations_do_not_exempt_repetition_or_unsupported_numbers():
    chunks = [{"id": "policy", "body": "A vehicle and driver are available 24 hours."}]
    assert answer_checks("It arrives in five minutes [1].", "Medical help?", chunks)
    assert answer_checks("It arrives in 5 minutes [1].", "Medical help?", chunks)
    raw = "A very long repeated invented fee category is listed " * 5 + "[1]"
    assert any("Repeated" in w for w in answer_checks(raw, "fee category?", chunks))
    assert answer_checks("Available 24 hours [9].", "Medical help?", chunks)
    assert answer_checks("Available 24 hours.", "Medical help?", chunks)


def test_fallback_is_literal_and_labelled_not_an_unverified_rewrite():
    chunks = [{"id": "medical", "doc": "Handbook", "body": "Emergency medical help uses a vehicle with a driver available 24 hours."}]
    result = finalize_answer("What medical help is available?", chunks, "An ambulance arrives in 3 minutes.")
    assert result["answer_origin"] == "source_excerpt"
    assert chunks[0]["body"] in result["answer"] and "not a complete verified answer" in result["answer"]
    assert "3 minutes" not in result["answer"]
    assert is_refusal("The future fee cannot be determined from the supplied context.")


def test_rubric_renderer_uses_source_weights_and_cites_eligibility_separately():
    chunks = [
        {"doc": "Rules", "body": "Admission for Master's programs includes academic eligibility and exam, essay and interview."},
        {"doc": "Rules", "body": "Admission Rubric for Master's Program. Entrance Exam (Maximum Score=60) Essay Writing (Maximum Score=20) Interview Performance (Maximum Score = 20)"},
    ]
    answer = structured_answer("How is admission decided for Master's programs?", chunks)
    assert "Entrance Exam: 60" in answer and "Essay Writing: 20" in answer and "out of 100" in answer
    assert "eligibility [1]" in answer and "Rules [2]" in answer


def test_stream_does_not_emit_unchecked_rag_answer(monkeypatch):
    from types import SimpleNamespace
    from backend import main as api
    chunks = [{"id": "medical", "doc": "Handbook", "body": "Emergency medical help uses a driver available 24 hours."}]
    monkeypatch.setattr(api.pipeline, "prepare_with_status", lambda *a: ([], chunks, None, "retrieved_context"))
    monkeypatch.setattr(api, "get_llm", lambda *a: SimpleNamespace(stream=lambda *a: iter(["An ambulance arrives in ", "3 minutes."])))
    saved = []
    monkeypatch.setattr(api, "_save", lambda sid, result, question: saved.append(result) or 1)
    # Exercise the synchronous event generator without HTTP/threadpool machinery.
    monkeypatch.setattr(api, "StreamingResponse", lambda events, **kw: list(events))
    events = api.chat_stream(api.ChatIn(question="What medical help is available?", mode="D"))
    tokens = [event for event in events if event.startswith("event: token")]
    assert len(tokens) == 1 and "3 minutes" not in tokens[0]
    assert "source excerpt" in tokens[0]
    assert saved[0]["answer_origin"] == "source_excerpt"
