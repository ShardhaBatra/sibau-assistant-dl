"""Question-driven generation safeguards; never reads benchmark IDs or answers.

Explicit table fields can be rendered without an LLM. Other answers receive
format/numeric checks, not a claim of automatic semantic verification.
"""
import re
from collections import Counter

from .prompts import REFUSAL, is_refusal
from .rag import _year_is_present, evidence_guard, numeric_claim_warnings


def body(chunk):
    return chunk.get("body") or chunk.get("text") or ""


def _fee_query(question):
    return bool(re.search(r"\b(fees?|tuition|cost|pay|waiver)\b", question, re.I))


def _program(question):
    matches = [name for name, pattern in (
        ("mba", r"\bMBA\b"),
        ("postgraduate", r"\bPh\.?D\b|doctor|\bMS\b|\bME\b|M[.]?Phil"),
        ("undergraduate", r"undergraduate|bachelor|\bBS\b|\bBSCS\b|\bBBA\b"),
    ) if re.search(pattern, question, re.I)]
    return matches[0] if len(matches) == 1 else None


def _program_scopes(corpus):
    """Inherit explicit program headings through their numbered subsections."""
    roots, scopes = {}, {}
    for c in corpus:
        heading = str(c.get("section", ""))
        doc = c.get("doc")
        program = ("phd" if re.search(r"Ph[.]?D|doctor", heading, re.I) else
                   "masters" if re.search(r"master", heading, re.I) else None)
        root = re.match(r"\s*(\d+)\.(?:\s|$)", heading)
        if root:
            roots[doc, root.group(1)] = program
        numbered = re.match(r"\s*(\d+)[.]", heading)
        inherited = roots.get((doc, numbered.group(1))) if numbered else None
        scopes[c["id"]] = program or inherited
    return scopes


def select_generation_context(question, chunks, corpus=None):
    """Narrow existing retrieved passages only; preserve original IDs/bodies."""
    if not chunks:
        return []
    selected = list(chunks)
    if _fee_query(question):
        schedules = [c for c in selected if re.search(r"fee[ _-]*(structure|schedule)", str(c.get("doc", "")), re.I)]
        program = _program(question)
        if program:
            def matches(c):
                heading = str(c.get("section", "")) + " " + body(c)[:70]
                if program == "undergraduate":
                    return bool(re.search(r"undergraduate|bachelor", heading, re.I))
                if program == "mba":
                    return bool(re.search(r"\bMBA\b", heading, re.I))
                return bool(re.search(r"\bMS\b|\bME\b|Ph[.]?D|M[.]?Phil", heading, re.I))
            schedules = [c for c in schedules if matches(c)]
        # A generic question without a program must not silently choose MBA/BS.
        if schedules and program:
            if re.search(r"\b(?:19|20)\d{2}\b", question):
                schedules = [c for c in schedules if _year_is_present(question, c)]
            else:
                def year(c):
                    dates = re.findall(r"\b(?:19|20)\d{2}\b", str(c.get("doc", "")))
                    return max(map(int, dates), default=0)
                latest = max(map(year, schedules))
                schedules = [c for c in schedules if year(c) == latest]
            if schedules:
                selected = schedules
    # Progression is a separate phase from entrance eligibility. Keep the
    # actual PhD progression passages when they are already retrieved.
    progression = re.search(r"\b(CGPA|probation|dropout|progression)\b", question, re.I)
    admission = re.search(r"admission|entrance|eligib", question, re.I)
    if re.search(r"\bPh[.]?D\b|doctoral", question, re.I) and progression and not admission:
        matching = [c for c in selected if
                    re.search(r"(?:requirement|minimum).{0,60}end of each semester|probation|dropout", body(c), re.I) and
                    not re.search(r"eligib|admission", str(c.get("section", "")), re.I)]
        scopes = _program_scopes(corpus if corpus is not None else chunks)
        identified = [c for c in matching if scopes.get(c["id"]) == "phd"]
        if identified:
            matching = identified
        else:
            matching = [c for c in matching if scopes.get(c["id"]) != "masters"]
        if matching:
            selected = matching
    return selected


def _source(c, number):
    return f"According to {c.get('doc', 'the supplied document')} [{number}]"


def structured_answer(question, chunks):
    """Render only recognized source fields; reject ambiguous/conflicting tables."""
    if re.search(r"fee\s+(?:waiver|concession)", question, re.I):
        aliases = (("BSCS", r"\bBSCS\b|\bBS\s+Computer\s+Science\b"),
                   ("SE", r"\bBSSE\b|\bBS\s+Software\s+Engineering\b"),
                   ("BBA", r"\bBBA\b"), ("BEE", r"\bBEE\b"), ("BSAF", r"\bBSAF\b"))
        targets = [code for code, pattern in aliases if re.search(pattern, question, re.I)]
        if "BBA" in targets and re.search(r"agribusiness|joint.degree", question, re.I):
            targets = []  # A qualified program must not use the generic BBA row.
        if len(targets) == 1:
            target = targets[0]
            records = []
            for number, c in enumerate(chunks, 1):
                text = body(c)
                for match in re.finditer(r"(?:^|[-•])\s*([^:\n]{2,180}):\s*fee waiver of\s*Rs\.?\s*([\d,]+)[.]?", text, re.I):
                    if not re.search(r"\b" + re.escape(target) + r"\b", match.group(1), re.I):
                        continue
                    tail = text[match.end():].split(" - ", 1)[0]
                    donor = re.match(r"\s*(If paid by a donor or organization, the full fee is charged[.])", tail, re.I)
                    if "self-paying" not in text[:match.start()].lower() or not donor:
                        continue
                    records.append((match.group(2), donor.group(1), number, c))
            if records and len({r[:2] for r in records}) == 1:
                amount, condition, number, c = records[0]
                return (f"{_source(c, number)}, self-paying {target} students have a fee waiver of Rs. {amount}. "
                        f"{condition} [{number}]")
    # Restrict this renderer to a total at admission, not a tuition-only,
    # subsequent-semester, waiver, refund or mixed calculation question.
    total_question = re.search(r"admission", question, re.I) and re.search(r"total|cost|pay", question, re.I)
    if total_question and not re.search(r"waiver|refund|after|discount|subsequent", question, re.I):
        records = []
        for number, c in enumerate(chunks, 1):
            text = body(c)
            patterns = {
                "admission": r"\bAdmission Fee:\s*Rs\.?\s*([\d,]+)",
                "tuition": r"\bTuition Fee:\s*Rs\.?\s*([\d,]+)",
                "security": r"\bLibrary Security\s*\(Refundable\):\s*Rs\.?\s*([\d,]+)",
                "total": r"\bTotal Fees at the Time of Admission:\s*Rs\.?\s*([\d,]+)",
            }
            values = {key: re.findall(pattern, text, re.I) for key, pattern in patterns.items()}
            if not all(len(v) == 1 for v in values.values()):
                continue
            amounts = {key: int(v[0].replace(",", "")) for key, v in values.items()}
            if amounts["admission"] + amounts["tuition"] + amounts["security"] != amounts["total"]:
                return None
            records.append((amounts, number, c))
        if records and len({tuple(sorted(r[0].items())) for r in records}) == 1:
            values, number, c = records[0]
            return (f"{_source(c, number)}, the total at admission is Rs. {values['total']:,}: "
                    f"admission fee Rs. {values['admission']:,}, tuition fee Rs. {values['tuition']:,}, "
                    f"and refundable library security Rs. {values['security']:,}. "
                    "This is the listed schedule total before any separately applicable waiver.")
    grade = re.search(r"\b([A-DF][+-]?)\s+grade\b|\bgrade\s+([A-DF][+-]?)(?=\s|[?.!,]|$)", question, re.I)
    if grade and re.search(r"percentage|marks|GPA|points|worth", question, re.I):
        target = (grade.group(1) or grade.group(2)).upper()
        records = []
        for number, c in enumerate(chunks, 1):
            if not re.search(r"theory.*practical", body(c)[:300], re.I):
                continue
            pattern = (r"(?<!\w)" + re.escape(target) + r"\s+(\d(?:\.\d+)?)\s+"
                       r"(\d+(?:\s*[-–—]\s*\d+|\s+and\s+above))\s+(\d+\s*[-–—]\s*\d+)")
            match = re.search(pattern, body(c), re.I)
            if match:
                records.append((match.groups(), number, c))
        if records and len({r[0] for r in records}) == 1:
            (points, theory, practical), number, c = records[0]
            if re.search(r"GPA|points|worth", question, re.I):
                return f"{_source(c, number)}, {target} is worth {points} grade points."
            return (f"{_source(c, number)}, the {target} band is {theory} for theory "
                    f"and {practical} for practical, as listed in the grading table.")
    # A source rubric supplies explicit scores; do not depend on a model to
    # infer weights from unrelated academic or interview paragraphs.
    if re.search(r"master|\bMS\b|M[.]?Phil", question, re.I) and re.search(r"decid|select|rubric|weight|scor", question, re.I):
        for number, c in enumerate(chunks, 1):
            text = body(c)
            if not re.search(r"admission.*rubric.*master", text[:340], re.I):
                continue
            values = []
            for label in ("Entrance Exam", "Essay Writing", "Interview Performance"):
                match = re.search(re.escape(label) + r"\s*\(Maximum Score\s*=\s*(\d+)\)", text, re.I)
                if not match:
                    break
                values.append((label, int(match.group(1))))
            if len(values) == 3:
                eligibility = next((i for i, x in enumerate(chunks, 1) if re.search(
                    r"academic eligibility", body(x), re.I) and re.search(r"admission.*master", body(x)[:200], re.I)), None)
                prefix = f"Candidates must meet academic eligibility [{eligibility}]. " if eligibility else ""
                scores = ", ".join(f"{label}: {value}" for label, value in values)
                return f"{prefix}{_source(c, number)}, the admission scorecard is {scores}, out of {sum(v for _, v in values)}."
    return None


def answer_checks(answer, question, chunks, token_limit_reached=False):
    """Necessary format/numeric checks, not a semantic faithfulness certificate."""
    if is_refusal(answer):
        return []
    warnings = numeric_claim_warnings(answer, question, chunks)
    labels = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    if not labels:
        warnings.append("No numbered source citation was supplied.")
    if any(n < 1 or n > len(chunks) for n in labels):
        warnings.append("Citation label outside the supplied context.")
    # An amount present in another source does not support this citation.
    if labels and all(1 <= n <= len(chunks) for n in labels):
        cited = [chunks[n - 1] for n in set(labels)]
        if numeric_claim_warnings(answer, "", cited):
            warnings.append("Numerical claims are not all present in the cited sources.")
    # Catch invented response times written as words as well as numerals.
    number_words = {word: str(i) for i, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
    def durations(text):
        pairs = re.findall(r"\b(\d+|" + "|".join(number_words) + r")\s*(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b", text, re.I)
        return {(number_words.get(n.lower(), n), unit.lower().rstrip("s")) for n, unit in pairs}
    evidence = " ".join(body(c) for c in chunks)
    if durations(answer) - durations(evidence):
        warnings.append("A numerical duration is absent from the supplied passages.")
    words = re.findall(r"\w+", answer.lower())
    phrases = Counter(tuple(words[i:i + 8]) for i in range(max(0, len(words) - 7)))
    if phrases and max(phrases.values()) >= 3:
        warnings.append("Repeated eight-word phrase detected.")
    if token_limit_reached:
        warnings.append("Generation reached the token limit.")
    return warnings


_STOP = set("what how when who which where does do is are can i a an the of in at to for and or with my me about university iba suk kur".split()) | {"sukkur"}


def source_excerpt(question, chunks):
    """Return a labelled literal excerpt; do not label it a verified answer."""
    if not chunks:
        return REFUSAL
    terms = {w for w in re.findall(r"[a-z]{3,}", question.lower()) if w not in _STOP}
    candidates = []
    for number, c in enumerate(chunks, 1):
        words = list(re.finditer(r"\S+", body(c)))
        # Windows stay within one original body and do not merge claims.
        for start in range(0, len(words), 40):
            window = words[start:start + 90]
            if not window:
                continue
            quote = body(c)[window[0].start():window[-1].end()]
            found = set(re.findall(r"[a-z]{3,}", quote.lower())) & terms
            candidates.append((len(found), -number, -start, quote, number))
    if not candidates or max(candidates)[0] == 0:
        return REFUSAL
    _, _, _, quote, number = max(candidates)
    return ("The generated answer did not pass the evidence checks. "
            f"Relevant source excerpt (not a complete verified answer):\n\n> {quote} [{number}]")


def finalize_answer(question, chunks, raw_answer, token_limit_reached=False):
    guard = evidence_guard(question, chunks)
    if guard:
        return {"answer": REFUSAL, "answer_origin": "guard", "verification_warnings": [guard]}
    exact = structured_answer(question, chunks)
    warnings = answer_checks(raw_answer, question, chunks, token_limit_reached)
    if exact is not None:
        return {"answer": exact, "answer_origin": "source_fields", "verification_warnings": warnings}
    if warnings:
        excerpt = source_excerpt(question, chunks)
        return {"answer": excerpt, "answer_origin": "refusal" if excerpt == REFUSAL else "source_excerpt",
                "verification_warnings": warnings}
    return {"answer": raw_answer, "answer_origin": "model", "verification_warnings": []}
