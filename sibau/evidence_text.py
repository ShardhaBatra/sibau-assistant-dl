"""Deterministic text normalization and source boundaries, without model calls."""
import re
from decimal import Decimal


def without_list_labels(text):
    # A line-leading list marker is formatting; embedded amounts remain claims.
    return re.sub(r"(?m)^\s{0,8}(?:\*\*)?\d{1,2}[.)](?:\*\*)?\s+", "", text)


def numeric_values(text):
    text = re.sub(r"\[\s*\d+\s*\]", " ", without_list_labels(text or ""))
    times = set()

    def clock(match):
        hour, minute = int(match[1]), int(match[2] or 0)
        period = re.sub(r"[.\s]", "", match[3]).lower()
        if hour not in range(1, 13) or minute not in range(60):
            return match[0]
        times.add(f"time:{hour % 12 + (12 if period == 'pm' else 0):02}:{minute:02}")
        return " "

    text = re.sub(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*([ap]\.?\s*m\.?)", clock, text, flags=re.I)
    values = set(times)
    for token in re.findall(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?%?", text):
        clean = token.replace(",", "").rstrip("%")
        values.add(format(Decimal(clean).normalize(), "f"))
    return values


def source_units(text):
    """Exact source slices split at sentences and explicit list boundaries."""
    masked = re.sub(r"\b(?:Rs\.|Dr\.|Mr\.|Mrs\.|Prof\.|Ph\.D\.|e\.g\.|i\.e\.|[ap]\.m\.)",
                    lambda m: m[0].replace(".", "\ue000"), text, flags=re.I)
    masked = re.sub(r"(?<=\d)\.(?=\d)", "\ue000", masked)
    masked = re.sub(r"(?<!\S)([a-z]|[ivxlcdm]{2,})\.(?=\s+[A-Z])", lambda m: m[1] + "\ue000", masked)
    boundaries = [0]
    pattern = (r"(?<=[.!?])\s+(?=[A-Z0-9“\"‘])|[\r\n]+|(?=[•])|"
               r"(?<!\S)(?=(?:[a-z]|[ivxlcdm]{2,})[.\ue000)]\s+[A-Z]|\((?:[a-z]|[ivxlcdm]+)\)\s+)|"
               r"(?=\bFor (?:Undergraduate|Graduate|Postgraduate) Program:)")
    for match in re.finditer(pattern, masked):
        boundaries.append(match.start())
    boundaries.append(len(text))
    units = []
    for start, end in zip(sorted(set(boundaries)), sorted(set(boundaries))[1:]):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            units.append({"text": text[start:end], "start": start, "end": end})
    return units


def is_contents(text):
    leaders = len(re.findall(r"\.{4,}|…{2,}", text))
    return leaders >= 3 or (leaders >= 1 and bool(re.search(r"table\s+of\s+contents", text, re.I)))


_FORMS = {
    "accreditation": "accredit", "accreditations": "accredit", "accredited": "accredit",
    "recognition": "recogn", "recognitions": "recogn", "recognized": "recogn", "recognised": "recogn",
    "requirements": "require", "requirement": "require", "required": "require", "requires": "require",
    "eligibility": "eligib", "eligible": "eligib", "concessions": "concess", "concession": "concess",
    "registration": "register", "enrollment": "enrol", "enrolment": "enrol",
    "lost": "lose", "loss": "lose", "often": "frequency", "frequencies": "frequency",
    "once": "frequency", "disabled": "disability", "membership": "recogn", "member": "recogn",
    "examination": "exam", "examinations": "exam", "exams": "exam",
    "hospitalized": "medical", "hospitalization": "medical", "hospital": "medical",
    "complaint": "complain", "complaints": "complain", "complaining": "complain",
    "written": "write", "writing": "write", "writes": "write",
    "late": "overdue", "below": "less", "under": "less",
    "problem": "complain",
}
_STOP = set("what how when who which where does do did is are was were can could i a an the of in at to for and or with my me about university iba suk kur its mention mentioned given take takes place please tell prospectus handbook supplied provided on from as it this that their there be have has will would should must still during if happens happen falls fall".split()) | {"sukkur"}


def terms(text):
    result = set()
    for word in re.findall(r"[a-z]{2,}", text.lower()):
        if word in _STOP:
            continue
        if word in _FORMS:
            result.add(_FORMS[word])
        elif len(word) > 4 and word.endswith("ies"):
            result.add(word[:-3] + "y")
        elif len(word) > 4 and word.endswith("s"):
            result.add(word[:-1])
        else:
            result.add(word)
    return result


def literal_key(text):
    """Canonical literal match; keep negation, conditions and all lexical words."""
    text = without_list_labels(text)
    text = re.sub(r"\[\d+\]", " ", text)
    text = re.sub(r"^(?:according to (?:the )?(?:provided |supplied )?context[, :]*)", "", text, flags=re.I)
    text = re.sub(r"^\s*[•]\s*", "", text)
    return re.sub(r"\s+", " ", text.lower()).strip(" \t\r\n.!?\"“”")
