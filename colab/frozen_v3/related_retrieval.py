"""Question-driven section/table routing; no benchmark IDs or reference answers.

Original chunks stay separate with their own IDs and citations. Related passages
compete in reranking, with a small context budget for identified missing facets.
"""
import re


def admission_intent(query):
    return bool(re.search(r"\b(admission|admissions|eligibility|entrance|selection)\b", query, re.I))


def grade_intent(query):
    return bool(re.search(
        r"\b[A-DF][+-]?\s+grade\b|\bgrade\s+[A-DF][+-]?(?=\s|$)|"
        r"\b(practical|lab)\b.*\b(grade|grades|grading|marks)\b|"
        r"\b(grade|grades|grading)\b.*\b(practical|lab|worth|points|GPA)\b|"
        r"\b(letter\s+grades?|grading\s+(table|policy))\b", query, re.I))


def expand_structure_query(query, expanded):
    if admission_intent(query) and re.search(r"\b(master(?:s|['’]s)?|MS|MBA|MPhil|PhD)\b", query, re.I):
        expanded += " admission criteria selection scoring rubric scorecard weightage entrance exam interview"
        expanded += " research proposal" if re.search(r"\bPhD\b", query, re.I) else " essay"
    if grade_intent(query):
        expanded += " grading policy table letter grade grade points theory percentage practical marks"
    return expanded


def _body(chunk):
    return chunk.get("body") or chunk.get("text") or ""


def _layout(retriever):
    cached = getattr(retriever, "_related_layout", None)
    if cached is not None:
        return cached
    positions = {}
    for i, chunk in enumerate(retriever.chunks):
        match = re.search(r"-(\d+)$", chunk["id"])
        if match:
            positions[(chunk.get("doc"), int(match.group(1)))] = i
    neighbours = {}
    for i, chunk in enumerate(retriever.chunks):
        match = re.search(r"-(\d+)$", chunk["id"])
        neighbours[i] = {}
        if match:
            for offset in (-1, 1):
                other = positions.get((chunk.get("doc"), int(match.group(1)) + offset))
                if other is not None:
                    neighbours[i][offset] = other
    tables = {}
    for i, chunk in enumerate(retriever.chunks):
        body = _body(chunk)
        labels = re.findall(r"(?<!\w)[A-DF](?:[+-])?(?=\s)", body)
        ranges = re.findall(r"\b\d+\s*[-–—]\s*\d+\b", body)
        if len(labels) < 3 or len(ranges) < 3:
            continue
        head = body[:280].lower()
        prev = neighbours[i].get(-1)
        previous_tail = _body(retriever.chunks[prev])[-220:].lower() if prev is not None else ""
        combined = "theory" in head and "practical" in head
        practical = ("for practical" in head or "percentage (practical)" in head or
                     (bool(re.match(r"\s*[A-DF]\s+\d", body)) and "practical exam" in previous_tail))
        tables[i] = "combined" if combined else "practical" if practical else "theory"
    cached = {"neighbours": neighbours, "tables": tables}
    retriever._related_layout = cached
    return cached


def _rubric_matches(query, chunk):
    # Read the first rubric heading, not a misleading inherited section label or
    # a different program's appendix heading appended at the end of the chunk.
    head = _body(chunk)[:340]
    if not re.search(r"admission\s+(rubric|scoring)|scoring\s+criteria", head, re.I):
        return False
    phd = bool(re.search(r"\bPh\.?D\b|doctor", query, re.I))
    masters = bool(re.search(r"\bmaster(?:s|['’]s)?\b|\bMS\b|\bMBA\b|\bMPhil\b", query, re.I))
    if phd:
        return bool(re.search(r"\bPh\.?D\b|doctor", head, re.I)) and not re.search(r"master", head, re.I)
    if masters:
        return bool(re.search(r"master", head, re.I)) and not re.search(r"\bPh\.?D\b", head, re.I)
    return False


def _continuation(retriever, query, seed, other):
    a, b = retriever.chunks[seed], retriever.chunks[other]
    if a.get("doc") != b.get("doc"):
        return False
    if grade_intent(query) and other in _layout(retriever)["tables"]:
        return True
    if not admission_intent(query):
        return False
    heading = str(a.get("section", ""))
    if heading != b.get("section") or not re.search(r"admission|eligibility|criteria", heading, re.I):
        return False
    # Preserve Master's/PhD boundaries even when inherited headings are poor.
    if not re.search(r"\bPh\.?D\b", query, re.I) and re.search(r"Ph\.?D", str(b.get("section")), re.I):
        return False
    return bool(re.search(r"candidate|eligib|degree|interview|proposal|transcript", _body(b)[:400], re.I))


def enrich_candidates(retriever, query, candidates, sparse, hybrid):
    """Add at most 12 structural candidates before BGE reranking."""
    layout = _layout(retriever)
    extras = []
    if admission_intent(query):
        extras += [i for i, c in enumerate(retriever.chunks) if _rubric_matches(query, c)]
    if grade_intent(query):
        table_ids = list(layout["tables"])
        table_ids.sort(key=lambda i: (layout["tables"][i] == "combined", float(sparse[i]), float(hybrid[i])), reverse=True)
        extras += table_ids[:8]
    for seed in candidates[:3]:
        for other in layout["neighbours"][seed].values():
            if _continuation(retriever, query, seed, other):
                extras.append(other)
    return list(dict.fromkeys(list(candidates) + extras[:12]))


def select_context(retriever, query, ranked, k):
    """Reserve relevant table/rubric facets and at most one forward continuation."""
    if not ranked:
        return [], {}
    layout = _layout(retriever)
    required = []
    if grade_intent(query):
        combined = [i for i in ranked if layout["tables"].get(i) == "combined"]
        if combined:
            required.append(combined[0])
        else:
            facets = ("practical",) if re.search(r"\b(practical|lab)\b", query, re.I) else ("theory", "practical")
            for facet in facets:
                matches = [i for i in ranked if layout["tables"].get(i) == facet]
                if matches:
                    required.append(matches[0])
    if admission_intent(query):
        rubrics = [i for i in ranked if _rubric_matches(query, retriever.chunks[i])]
        if rubrics:
            required.append(rubrics[0])
    selected, roles = [], {}
    def add(idx, role):
        if idx not in selected and len(selected) < k:
            selected.append(idx)
            roles[idx] = role
    # A recognized grade table is more specific than a generic grade mention.
    if grade_intent(query) and required:
        add(required[0], "grading_table")
    add(ranked[0], "reranked")
    for idx in required:
        add(idx, "related_table_or_rubric")
    for seed in ranked[:2]:
        other = layout["neighbours"][seed].get(1)
        if other in ranked and _continuation(retriever, query, seed, other):
            add(other, "forward_continuation")
            break
    for idx in ranked:
        add(idx, "reranked")
    return selected, roles
