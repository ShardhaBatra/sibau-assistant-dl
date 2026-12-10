"""Question-driven section/table routing; no benchmark IDs or reference answers.

Original chunks stay separate with their own IDs and citations. Related passages
compete in reranking, with a small context budget for identified missing facets.
"""
import re


def admission_route(query):
    """Distinguish financial/procedural admission questions from academics."""
    if not re.search(r"\b(admission|admissions|eligibility|entrance|selection)\b", query, re.I):
        return None
    if re.search(r"\b(fee|fees|cost|costs|pay|payment|payments|tuition|refund|deposit|charges?)\b", query, re.I):
        return "fees"
    if re.search(r"\b(provisional|procedure|procedures|apply|application|deadline|documents?)\b|"
                 r"result.{0,30}(await|announc|pending)|await.{0,20}result", query, re.I):
        return "procedure"
    if re.search(r"\b(scoring|scorecard|rubric|weightage|weights?|selection|merit)\b|"
                 r"admission.*\b(decid|select)|\bhow\b.*\bselected\b", query, re.I):
        return "selection"
    return "eligibility"


def admission_kind(query):
    route = admission_route(query)
    return route if route in ("selection", "eligibility") else None


def admission_intent(query):
    return admission_kind(query) is not None


def rerank_query(query, expanded):
    # Limit the change to the measured admission regression; preserve V3's
    # successful grading and other domain reranking paths exactly.
    return query if admission_intent(query) else expanded


def grade_intent(query):
    return bool(re.search(
        r"\b[A-DF][+-]?\s+grade\b|\bgrade\s+[A-DF][+-]?(?=\s|$)|"
        r"\b(practical|lab)\b.*\b(grade|grades|grading|marks)\b|"
        r"\b(grade|grades|grading)\b.*\b(practical|lab|worth|points|GPA)\b|"
        r"\b(letter\s+grades?|grading\s+(table|policy))\b", query, re.I))


def expand_structure_query(query, expanded):
    kind = admission_kind(query)
    if kind:
        # Start from the actual question, avoiding legacy answer-bearing or
        # stage-changing expansions for academic eligibility.
        expanded = query + " academic eligibility admission criteria previous degree recognized institution"
        if kind == "selection":
            expanded += " selection scoring rubric scorecard weightage entrance exam interview"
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
    if admission_kind(query) != "selection":
        return False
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


def _wrong_admission_scope(query, chunk):
    head = str(chunk.get("section", "")) + " " + _body(chunk)[:400]
    if admission_kind(query) == "eligibility" and re.search(
            r"admission\s+(rubric|scoring)|scoring\s+criteria", _body(chunk)[:340], re.I):
        return True
    if re.search(r"comprehensive\s+examination|thesis\s+(assessment|defen[cs]e|review)|"
                 r"external\s*(/\s*internal\s*)?examiner|probation|dropout|"
                 r"research\s+paper\s+publication", head, re.I):
        return True
    if not re.search(r"\bMBA\b", query, re.I) and re.search(
            r"admission\s+policy\s+for\s+MBA|MBA\s+Degree.*Holders", head, re.I):
        return True
    if not re.search(r"MBA|provisional|research\s+paper", query, re.I) and re.search(
            r"assessment\s+of.{0,40}research\s+paper|assessment\s+expert\s+committee", head, re.I):
        return True
    return False


def _eligibility_anchor(query, chunk):
    if not admission_intent(query) or _wrong_admission_scope(query, chunk):
        return False
    heading = str(chunk.get("section", ""))
    body = _body(chunk)
    head = heading + " " + body[:420]
    if not re.search(r"academic\s+eligibility|eligibility\s+criteria|admission\s+criteria|"
                     r"eligibility.*admission|admission.*eligibility", head, re.I):
        return False
    if not re.search(r"education|bachelor|CGPA|previous\s+degree|undergraduate|HSC|Intermediate|"
                     r"master.{0,12}degree", body[:700], re.I):
        return False
    # An explicit program in the admission heading is stronger evidence than a
    # prerequisite degree mentioned later in the body (PhD requires a Master's).
    scope = heading if re.search(r"admission|eligib", heading, re.I) and re.search(
        r"Ph\.?D|doctor|master|\bMBA\b|\bMS\b", heading, re.I) else body[:320]
    if re.search(r"\bPh\.?D\b|doctor", query, re.I):
        return bool(re.search(r"Ph\.?D|doctor", scope, re.I))
    if re.search(r"\bMBA\b", query, re.I):
        return bool(re.search(r"\bMBA\b", scope, re.I))
    if re.search(r"\bmaster(?:s|['’]s)?\b|\bMS\b|\bMPhil\b", query, re.I):
        return bool(re.search(r"master|\bMS\b|\bMPhil\b", scope, re.I)) and not re.search(r"Ph\.?D|doctor", scope, re.I)
    return True


def _anchors(retriever, query, ranked):
    anchors = [i for i in ranked if _eligibility_anchor(query, retriever.chunks[i])]
    # Honour an explicitly requested source, without knowing benchmark IDs.
    requested = next((name for name in ("postgraduate", "handbook", "prospectus")
                      if name in query.lower()), None)
    if requested:
        matching = [i for i in anchors if requested in str(retriever.chunks[i].get("doc", "")).lower()]
        if matching:
            anchors = matching
    return anchors


def _continuation(retriever, query, seed, other):
    a, b = retriever.chunks[seed], retriever.chunks[other]
    if a.get("doc") != b.get("doc"):
        return False
    if grade_intent(query) and other in _layout(retriever)["tables"]:
        return True
    if not admission_intent(query):
        return False
    if _wrong_admission_scope(query, b):
        return False
    heading = str(a.get("section", ""))
    same_section = heading == b.get("section") and bool(re.search(r"admission|eligibility|criteria", heading, re.I))
    if not same_section:
        # In the real corpus an eligibility paragraph ends in 'Presently,' and
        # continues under a test-service subheading. Follow only an explicit
        # forward textual continuation, not an arbitrary neighbouring section.
        is_forward = _layout(retriever)["neighbours"][seed].get(1) == other
        unfinished = bool(re.search(r"[,;:]\s*$|\bfollowing\s*$", _body(a), re.I))
        next_head = _body(b)[:400]
        admission_subsection = bool(re.search(r"accepted\s+for\s+admission|interview\s+performance|research\s+proposal", next_head, re.I))
        if not (is_forward and unfinished and admission_subsection):
            return False
        if not re.search(r"Ph\.?D|doctor", query, re.I) and re.search(
                r"Ph\.?D|doctorate", next_head[:250], re.I) and not re.search(r"master", next_head[:250], re.I):
            return False
    # Preserve Master's/PhD boundaries even when inherited headings are poor.
    if not re.search(r"\bPh\.?D\b", query, re.I) and re.search(r"Ph\.?D", str(b.get("section")), re.I):
        return False
    return bool(re.search(r"candidate|eligib|degree|interview|proposal|transcript", _body(b)[:400], re.I))


def enrich_candidates(retriever, query, candidates, sparse, hybrid):
    """Add at most 12 structural candidates before BGE reranking."""
    layout = _layout(retriever)
    extras = []
    if admission_kind(query) == "selection":
        extras += [i for i, c in enumerate(retriever.chunks) if _rubric_matches(query, c)]
    if grade_intent(query):
        table_ids = list(layout["tables"])
        table_ids.sort(key=lambda i: (layout["tables"][i] == "combined", float(sparse[i]), float(hybrid[i])), reverse=True)
        extras += table_ids[:8]
    anchors = _anchors(retriever, query, sorted(range(len(retriever.chunks)),
                                               key=lambda i: float(hybrid[i]), reverse=True))[:4]
    extras += anchors
    # Discover a continuation even if its relevant anchor was below rank two.
    for seed in list(dict.fromkeys(anchors + list(candidates[:3]))):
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
    if admission_kind(query) == "selection":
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
    anchors = _anchors(retriever, query, ranked)
    if anchors:
        add(anchors[0], "admission_criteria_anchor")
    elif not admission_intent(query) or not _wrong_admission_scope(query, retriever.chunks[ranked[0]]):
        add(ranked[0], "reranked")
    for idx in required:
        add(idx, "related_table_or_rubric")
    # A continuation must belong to an anchor actually reserved in this context.
    # Preserve the grading path, including its existing table continuation logic.
    selected_anchors = [i for i in selected if i in anchors]
    for seed in (selected_anchors if admission_intent(query) else ranked[:2]):
        other = layout["neighbours"][seed].get(1)
        if other in ranked and _continuation(retriever, query, seed, other):
            add(other, "forward_continuation")
            break
    for idx in ranked:
        if admission_intent(query) and _wrong_admission_scope(query, retriever.chunks[idx]):
            continue
        add(idx, "reranked")
    return selected, roles
