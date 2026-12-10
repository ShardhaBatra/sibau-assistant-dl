from sibau.grounding import source_excerpt


def test_candidate_writing_instructions_do_not_become_staff_dispatch():
    chunks = [
        {"id": "candidate", "section": "14. Instructions to Candidates", "body": "Answers must be written on both sides of the answer book. No loose paper may be brought in."},
        {"id": "staff", "section": "19. Dispatch of Written Answer Books", "body": "Staff must dispatch the written answer books in sealed packets. Staff shall keep answer books secure."},
    ]
    text = source_excerpt("How should I write my answers in the answer book?", chunks)
    assert "both sides" in text and "sealed packets" not in text


def test_additional_course_policy_contains_rule_and_exception():
    chunks = [{"id": "policy", "section": "8. Additional Course Registration", "body":
               "This policy simplifies academic schedules. Students may not take additional courses in regular semesters one to six. Students in semesters seven and eight may take additional courses."}]
    text = source_excerpt("Can I take additional courses in a regular semester?", chunks)
    assert "one to six" in text and "seven and eight" in text


def test_exam_complaint_is_not_staff_paper_preparation():
    chunks = [
        {"id": "help", "section": "Help", "body": "For complaints please contact your Mentor or Examination Department."},
        {"id": "paper", "section": "Examination Papers", "body": "The Examination Department prepares papers during examinations."},
    ]
    text = source_excerpt("Who do I complain to about a problem during examinations?", chunks)
    assert "Mentor" in text and "prepares papers" not in text
