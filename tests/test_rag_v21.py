import json

from sibau.rag import expand_query, evidence_guard, numeric_claim_warnings


def test_english_query_expansion_for_exam_complaints():
    expanded = expand_query("Who do I complain to about an examination problem?")
    assert "Mentor" in expanded
    assert "Examinations Department" in expanded


def test_pharm_d_requires_explicit_evidence():
    question = "Does Sukkur IBA offer a Pharm-D program?"
    unrelated = [{
        "doc": "Postgraduate Rules",
        "section": "PhD admission",
        "body": "Admission requirements for PhD programs.",
        "text": "Admission requirements for PhD programs.",
    }]
    assert evidence_guard(question, unrelated) is not None

    supported = [{
        "doc": "Program prospectus",
        "section": "Pharmacy",
        "body": "Doctor of Pharmacy (Pharm-D) program.",
        "text": "Doctor of Pharmacy (Pharm-D) program.",
    }]
    assert evidence_guard(question, supported) is None


def test_swimming_pool_requires_explicit_evidence():
    question = "Does the university have a swimming pool?"
    chunks = [{
        "doc": "Prospectus",
        "section": "Facilities",
        "body": "The campus includes a gymnasium and sports ground.",
        "text": "The campus includes a gymnasium and sports ground.",
    }]
    assert evidence_guard(question, chunks) is not None


def test_fee_year_guard_requires_year_fee_and_amount():
    question = "What will the tuition fee be for 2027-28?"
    unrelated = [{
        "doc": "Fee Structure Main Campus 2025-26",
        "section": "Undergraduate Programs",
        "body": "Tuition fee: Rs. 106,000.",
        "text": "Tuition fee: Rs. 106,000.",
    }]
    assert evidence_guard(question, unrelated) is not None

    supported = [{
        "doc": "Fee Structure Main Campus 2025-26",
        "section": "Financial Year 2025-26",
        "body": "Tuition fee: Rs. 106,000.",
        "text": "Tuition fee: Rs. 106,000.",
    }]
    assert evidence_guard("What is the tuition fee for 2025-26?", supported) is None


def test_numeric_warning_is_only_a_string_presence_check():
    chunks = [{
        "doc": "Fee structure",
        "section": "Undergraduate",
        "body": "Admission fee Rs. 20,000 and tuition fee Rs. 106,000.",
        "text": "Admission fee Rs. 20,000 and tuition fee Rs. 106,000.",
    }]
    assert numeric_claim_warnings(
        "The admission fee is Rs. 20,000.",
        "What is the admission fee?",
        chunks,
    ) == []
    warnings = numeric_claim_warnings(
        "The admission fee is Rs. 25,000.",
        "What is the admission fee?",
        chunks,
    )
    assert warnings


def test_fee_guard_rejects_handbook_cover_year_and_unrelated_degree_fee():
    chunks = [{"doc": "Student Handbook 2020-21", "section": "Degree issuance",
               "body": "Degree fees: Rs. 10,000. Affidavit fee: Rs. 50."}]
    assert evidence_guard("How much was the tuition fee in 2020?", chunks) is not None
    assert evidence_guard("How much were fees in 2020?", chunks) is not None


def test_fee_guard_requires_same_passage_year_type_and_amount():
    question = "What is tuition for 2025-26?"
    chunks = [
        {"doc": "Fee Schedule 2025-26", "body": "Admission fee: Rs. 20,000."},
        {"doc": "Student Handbook", "body": "Tuition fee: Rs. 106,000."},
    ]
    assert evidence_guard(question, chunks) is not None


def test_fee_guard_body_schedule_date_overrides_cover_date():
    chunk = {"doc": "Fee Structure 2025-26", "body": "Academic Year 2017-18. Tuition fee: Rs. 51,800."}
    assert evidence_guard("What is the tuition fee for 2025-26?", [chunk]) is not None
    assert evidence_guard("What is the tuition fee for 2017-18?", [chunk]) is None


def test_fee_guard_accepts_equivalent_academic_year_notation():
    chunk = {"doc": "Fee Structure Main Campus 2025-26", "body": "Tuition Fee: Rs. 106,000."}
    for question in ("What is tuition for 2025–2026?", "What is tuition for 2025/26?",
                     "What is tuition for 2025?", "What is tuition for 2025−26?"):
        assert evidence_guard(question, [chunk]) is None
    assert evidence_guard("What is tuition for 2026-27?", [chunk]) is not None


def test_fee_guard_accepts_explicit_body_schedule_in_general_document():
    chunk = {"doc": "Student Handbook 2020-21",
             "body": "Tuition fees for academic year 2017-18: Rs. 51,800."}
    assert evidence_guard("What is tuition for 2017-18?", [chunk]) is None
    assert evidence_guard("What is tuition for 2020?", [chunk]) is not None


def test_local_evidence_map_ids_exist():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    mapping_path = root / "evaluation" / "local_verified_evidence.json"
    if not (root / "index" / "chunks.jsonl").exists():
        return

    chunks = [
        json.loads(line)
        for line in (root / "index" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = {chunk["id"] for chunk in chunks}
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

    missing = {
        question_id: [chunk_id for chunk_id in chunk_ids if chunk_id not in ids]
        for question_id, chunk_ids in mapping["questions"].items()
        if any(chunk_id not in ids for chunk_id in chunk_ids)
    }
    assert not missing, f"Evidence IDs absent from active local index: {missing}"
