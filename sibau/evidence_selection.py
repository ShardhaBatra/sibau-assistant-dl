"""Select complete, literal source passages; recover only literal citations."""
import math
import re
from collections import Counter
from types import SimpleNamespace

from .evidence_text import is_contents, literal_key, numeric_values, source_units, terms
from .related_retrieval import _continuation, _eligibility_anchor, _wrong_admission_scope, admission_kind


def _body(chunk):
    return chunk.get("body") or chunk.get("text") or ""


def _condition(text):
    clean = re.sub(r"^\s*(?:[•]|(?:[a-z]|[ivxlcdm]{2,})[.)]|\d+[.)]|\([a-zivxlcdm]+\))\s*", "", text, flags=re.I)
    return bool(re.match(r"if\b|unless\b|except\b|however\b|provided\b|in case\b|after\b|"
                         r"at any stage\b|otherwise\b|the exception\b|no\b|in no case\b|in all other cases\b", clean, re.I))


def _group(units, index):
    start, end = index, index + 1
    if _condition(units[index]["text"]) and index:
        start -= 1
    while end < len(units) and _condition(units[end]["text"]):
        end += 1
    # Preserve an introduced list rather than stopping before its items.
    if re.search(r"\bfollowing\b|as follows|:\s*$", units[index]["text"], re.I):
        if end < len(units) and re.match(r"For (?:Undergraduate|Graduate|Postgraduate) Program:", units[end]["text"]):
            end += 1
        while end < len(units) and re.match(r"[•]|(?:[a-z]|[ivxlcdm]{2,})[.)]\s|\d+[.)]\s|\([a-zivxlcdm]+\)\s", units[end]["text"], re.I):
            end += 1
    return start, end


def select_passages(question, chunks, max_words=450):
    """Return exact ranges with soft length budget; never cut a sentence to fit."""
    query = terms(question)
    if not query:
        return []
    units_by_chunk = {i: source_units(_body(c)) for i, c in enumerate(chunks) if not is_contents(_body(c))
                      and not (_body(c).count("_") > 80 and not re.search(r"form|apply|application|documents", question, re.I))}
    if re.search(r"undergraduate", question, re.I) and re.search(r"documents", question, re.I):
        explicit_undergraduate = {i for i in units_by_chunk if re.search(r"\bFor Undergraduate Program:", _body(chunks[i]))}
        if explicit_undergraduate:
            units_by_chunk = {i: u for i, u in units_by_chunk.items() if i in explicit_undergraduate}
        for i, units in units_by_chunk.items():
            text = _body(chunks[i])
            undergraduate = re.search(r"\bFor Undergraduate Program:", text)
            if undergraduate:
                graduate = re.search(r"\bFor Graduate Program:", text[undergraduate.end():])
                end = undergraduate.end() + graduate.start() if graduate else len(text)
                introductions = list(re.finditer(r"Registration and Enrol(?:lment|ment)", text[:undergraduate.start()], re.I))
                start = introductions[-1].start() if introductions else undergraduate.start()
                units_by_chunk[i] = [u for u in units if start <= u["start"] and u["end"] <= end]
    requested_source = next((name for name in ("postgraduate", "handbook", "prospectus") if name in question.lower()), None)
    matching_sources = {i for i in units_by_chunk if requested_source and requested_source in str(chunks[i].get("doc", "")).lower()}
    if matching_sources:
        units_by_chunk = {i: units for i, units in units_by_chunk.items() if i in matching_sources}
    frequency = Counter(t for units in units_by_chunk.values() for u in units for t in terms(u["text"]) & query)
    count = sum(map(len, units_by_chunk.values()))
    weights = {t: math.log(1 + count / (1 + frequency[t])) for t in query}
    kind = admission_kind(question)
    frequency_question = bool(re.search(r"how often|frequen", question, re.I))
    amount_question = bool(re.search(r"fee.*concess|fee.*waiver|how much|how many|what.*(?:cost|fine)", question, re.I))
    listing = bool(re.search(r"\b(?:what|which)\b", question, re.I) and re.search(
        r"accreditations|recognitions|facilities|documents|requirements|fines", question, re.I))
    candidates = []
    for i, units in units_by_chunk.items():
        chunk = chunks[i]
        if kind and _wrong_admission_scope(question, chunk):
            continue
        heading = terms(str(chunk.get("section", "")))
        anchor = bool(kind and _eligibility_anchor(question, chunk))
        # Small eligibility anchors are cohesive sections; preserve all of
        # their requirements instead of choosing isolated keyword sentences.
        scoped_section = (len(heading & query) >= 2 and
                          bool(re.search(r"\b(?:policy|regulations|rules)\b|additional\s+courses?", question, re.I)) and
                          bool(re.match(r"\s*\d+[.]", str(chunk.get("section", "")))))
        candidate_instructions = (bool(re.search(r"write.*answer|answer.*book", question, re.I)) and
                                  bool(re.search(r"instructions.*candidates", str(chunk.get("section", "")), re.I)))
        if (anchor or scoped_section or candidate_instructions) and len(_body(chunk).split()) <= max_words and len(units) > 1:
            candidates.append({"chunk_index": i, "start": 0, "end": len(_body(chunk)),
                               "text": _body(chunk), "anchor": anchor,
                               "found": terms(_body(chunk)) & query, "score": 100 - i})
            continue
        seen = set()
        for index, unit in enumerate(units):
            start, end = _group(units, index)
            bounds = (units[start]["start"], units[end - 1]["end"])
            if bounds in seen:
                continue
            seen.add(bounds)
            quote = _body(chunk)[bounds[0]:bounds[1]]
            found = (terms(quote) | heading) & query
            if not found or len(quote.split()) > max_words or len(quote.split()) < 5:
                continue
            score = sum(weights[t] for t in terms(quote) & query) + 0.8 * sum(weights[t] for t in heading & query)
            if frequency_question and re.search(r"once|every|annually|per\s+(?:year|month|semester|week)", quote, re.I):
                score += 6
            if amount_question and re.search(r"\d\s*%|Rs\.?\s*\d|full\s+tuition.*waiver", quote, re.I):
                score += 6
            if listing and re.search(r"awarded|category|recognized by|is a member", quote, re.I):
                score += 1
            if re.search(r"\bwho\b", question, re.I) and re.search(r"composed|consist|representatives|shall include", quote, re.I):
                score += 6
            if re.search(r"documents", question, re.I) and re.search(r"following documents|submit.*documents", quote, re.I):
                score += 6
            score += 0.2 / (i + 1)
            if re.search(r"must|shall|not permitted|minimum|maximum|cannot|may|allowed|required", quote, re.I):
                score += 2
            comparison = re.search(r"\b(below|under|less than|above|greater than)\s+(\d+(?:\.\d+)?)", question, re.I)
            if comparison:
                lower = comparison[1].lower() in ("below", "under", "less than")
                relation = r"(?:below|under|less than)" if lower else r"(?:above|greater than)"
                for match in re.finditer(relation + r"\s+" + re.escape(comparison[2]) + r"(?![\d.])", quote, re.I):
                    if not re.search(r"\bnot\s*$", quote[max(0, match.start() - 8):match.start()], re.I):
                        score += 8
            candidates.append({"chunk_index": i, "start": bounds[0], "end": bounds[1], "text": quote,
                               "anchor": anchor, "found": found, "score": score})
    if not candidates:
        return []
    candidates.sort(key=lambda c: (c["anchor"], c["score"], -c["chunk_index"], -c["start"]), reverse=True)
    selected, covered, size = [], set(), 0
    for candidate in candidates:
        if len(selected) >= (6 if listing else 3):
            break
        if selected and not listing and not (candidate["found"] - covered):
            continue
        if selected and not (candidate["found"] - covered) and candidate["score"] < 0.65 * candidates[0]["score"]:
            continue
        if any(candidate["chunk_index"] == old["chunk_index"] and
               candidate["start"] < old["end"] and old["start"] < candidate["end"] for old in selected):
            continue
        def redundant(old):
            a, b = terms(candidate["text"]), terms(old["text"])
            return (len(a & b) / max(1, len(a | b)) > 0.8 and
                    numeric_values(candidate["text"]) == numeric_values(old["text"]))
        if any(redundant(old) for old in selected):
            continue
        words = len(candidate["text"].split())
        if selected and size + words > max_words:
            continue
        selected.append(candidate)
        covered |= candidate["found"]
        size += words
    # Preserve the actual forward continuation of a chosen eligibility anchor.
    if selected and selected[0]["anchor"]:
        seed = selected[0]["chunk_index"]
        retriever = SimpleNamespace(chunks=chunks)
        for i, chunk in enumerate(chunks):
            seed_match = re.search(r"-(\d+)$", chunks[seed].get("id", ""))
            other_match = re.search(r"-(\d+)$", chunk.get("id", ""))
            forward = seed_match and other_match and int(other_match[1]) == int(seed_match[1]) + 1
            if (forward and not is_contents(_body(chunk)) and _continuation(retriever, question, seed, i)
                    and not any(p["chunk_index"] == i for p in selected)):
                text = _body(chunk)
                if size + len(text.split()) <= max_words + 150:
                    selected.append({"chunk_index": i, "start": 0, "end": len(text), "text": text,
                                     "anchor": False, "score": 0, "found": terms(text) & query})
                break
    return sorted(selected, key=lambda c: (c["chunk_index"], c["start"]))


def recover_literal_citations(question, answer, chunks):
    """Attach citations only when every sentence literally matches a source.

    No fuzzy similarity or numeric overlap is sufficient to create a citation.
    Qualifying conditions next to a match must also occur in the answer.
    """
    index = {}
    for i, chunk in enumerate(chunks, 1):
        if is_contents(_body(chunk)):
            continue
        units = source_units(_body(chunk))
        for j, unit in enumerate(units):
            index.setdefault(literal_key(unit["text"]), []).append((i, j, units))
    rendered = []
    answer_units = source_units(answer)
    keys = {literal_key(unit["text"]) for unit in answer_units}
    for unit in answer_units:
        key = literal_key(unit["text"])
        if len(key.split()) < 5:
            return None
        matches = index.get(key, [])
        chosen = None
        for number, position, units in matches:
            start, end = _group(units, position)
            if all(literal_key(u["text"]) in keys for u in units[start:end]):
                chosen = number
                break
        if chosen is None:
            return None
        text = re.sub(r"\[\d+\]", "", unit["text"]).strip()
        rendered.append(f"{text} [{chosen}]")
    return "\n\n".join(rendered) if rendered else None
