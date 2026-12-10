"""Build the knowledge base: raw documents -> cleaned text -> section-aware chunks.

Supported inputs in data/raw/ :
  *.jsonl  scraped documents, one JSON per line with keys: title, content, source_url, source_type
           (PDF text may contain "[Page N]" markers; they are used for page numbers)
  *.txt / *.md   plain text (headings on their own lines; optional "[Page N]" markers)
  *.pdf    read directly with pypdf (skipped if the same document already exists as jsonl/txt)

Usage:   python -m sibau.ingest            -> index/chunks.jsonl + index/chunk_report.txt
"""
import argparse
import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from . import config

PAGE_MARK = re.compile(r"^\[Page (\d+)\]$")
PAGE_NUM = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$|^[-–]\s*\d{1,4}\s*[-–]$", re.I)
LIST_START = re.compile(r"^(?:[-•*▪●○]|\(?[0-9a-zA-Z]{1,3}[.)])\s+\S")
MARKER_ONLY = re.compile(r"^\(?[0-9a-zA-Z]{1,3}[.)]$")

HEAD_KEYWORD = re.compile(r"^(chapter|section|article|rule|clause|part|schedule|annexure)\s+[0-9IVXivx]+[\w.\-]*(\s*[:.\-–]\s*.*|\s+.*)?$", re.I)
HEAD_DOTTED = re.compile(r"^\d+(\.\d+)+[.)]?\s+[A-Z][A-Za-z].{0,80}$")        # 2.1 Examination Rules
HEAD_NUMBERED = re.compile(r"^\d+[.)]\s+[A-Z][A-Za-z].{0,80}$")                # 1. TITLE AND APPLICABILITY


def is_heading(line: str) -> bool:
    """Heuristic heading detector. Tune the patterns above for your documents' numbering style."""
    s = line.strip()
    if not s or len(s) > 90 or s[-1] in ".;,":
        return False
    words = s.split()
    if HEAD_KEYWORD.match(s) or HEAD_DOTTED.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    if HEAD_NUMBERED.match(s) and len(words) <= 10:
        cap = sum(w[0].isupper() for w in words[1:] if w[0].isalpha())
        return s.isupper() or cap >= 0.6 * max(1, len(words) - 1)
    return len(letters) >= 4 and s.isupper() and len(words) <= 10


def norm_line(line: str) -> str:
    return re.sub(r"[ \t]+", " ", unicodedata.normalize("NFKC", line).replace(" ", " ")).strip()


def stem_key(name: str) -> str:
    name = re.sub(r"\.(pdf|txt|md|jsonl)$", "", name.strip(), flags=re.I)
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "doc"


# ---------------------------------------------------------------- loading
def parse_pages(text: str) -> list[tuple[int, list[str]]]:
    """Split text on '[Page N]' markers -> [(page_no, lines)]. No markers -> one page."""
    pages, no, cur = [], 1, []
    for raw in text.splitlines():
        line = norm_line(raw)
        m = PAGE_MARK.match(line)
        if m:
            if any(cur):
                pages.append((no, cur))
            no, cur = int(m.group(1)), []
        else:
            cur.append(line)
    if any(cur):
        pages.append((no, cur))
    return pages


def pdf_pages(path: Path) -> list[tuple[int, list[str]]]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    if reader.is_encrypted:  # needs `pip install cryptography`
        reader.decrypt("")
    pages = [(i + 1, [norm_line(l) for l in (p.extract_text() or "").splitlines()]) for i, p in enumerate(reader.pages)]
    empty = sum(1 for _, ls in pages if len(" ".join(ls)) < 20)
    if pages and empty / len(pages) > 0.5:
        print(f"  WARNING: {path.name} looks scanned (no text). OCR it first and save the text as .txt")
        return []
    return pages


def clean_str(v) -> str:
    v = "" if v is None else str(v)
    return "" if v.strip().lower() == "nan" else v.strip()


def load_documents(raw_dir: Path, excl=None) -> list[dict]:
    docs, skipped = [], []
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in {".jsonl", ".txt", ".md", ".pdf"})
    non_pdf_keys = set()
    for p in files:
        if p.suffix.lower() == ".jsonl":
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    try:
                        non_pdf_keys.add(stem_key(clean_str(json.loads(line).get("title"))))
                    except json.JSONDecodeError:
                        pass
        elif p.suffix.lower() in {".txt", ".md"}:
            non_pdf_keys.add(stem_key(p.name))
    for p in files:
        ext = p.suffix.lower()
        if excl and ext != ".jsonl" and excl.search(p.stem):
            print(f"  excluded by filter (not read): {p.name}")
            continue
        if ext == ".jsonl":
            for n, line in enumerate(open(p, encoding="utf-8"), 1):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    print(f"  SKIPPED {p.name} line {n}: invalid JSON")
                    continue
                url = clean_str(r.get("source_url"))
                title = re.sub(r"\.pdf$", "", clean_str(r.get("title")), flags=re.I).strip() or url.rsplit("/", 1)[-1] or f"{p.stem}-{n}"
                content = clean_str(r.get("content"))
                if len(content) < 40:
                    skipped.append(f"{title} (empty)")
                    continue
                docs.append({"title": re.sub(r"\s+", " ", title), "url": url, "source_type": clean_str(r.get("source_type")) or "document",
                             "pages": parse_pages(content)})
        elif ext in {".txt", ".md"}:
            docs.append({"title": p.stem, "url": "", "source_type": "text", "pages": parse_pages(p.read_text(encoding="utf-8"))})
        else:
            if stem_key(p.name) in non_pdf_keys:
                skipped.append(f"{p.name} (same document already loaded as text)")
                continue
            try:
                pages = pdf_pages(p)
            except Exception as e:  # one bad file must not stop the run
                print(f"  SKIPPED {p.name}: {type(e).__name__}: {e}")
                if "cryptography" in str(e):
                    print("  Fix: pip install cryptography   then run again.")
                continue
            if pages:
                docs.append({"title": p.stem, "url": "", "source_type": "pdf", "pages": pages})
    for s in skipped:
        print(f"  skipped duplicate/empty: {s}")
    return docs


# ---------------------------------------------------------------- cleaning
def strip_web_boilerplate(docs: list[dict]) -> None:
    """Menu/navigation lines repeat on most web pages of a site -> remove lines found on >=50% of them."""
    web = [d for d in docs if d["source_type"] == "webpage"]
    if len(web) < 3:
        return
    cnt = Counter()
    for d in web:
        cnt.update({l for _, ls in d["pages"] for l in ls if l})
    common = {l for l, c in cnt.items() if c >= 0.5 * len(web)}
    for d in web:
        d["pages"] = [(n, [l for l in ls if l not in common]) for n, ls in d["pages"]]


def strip_running_lines(pages):
    """Remove page numbers and headers/footers that repeat on >=50% of the pages of one document."""
    if len(pages) >= 4:
        cnt = Counter()
        for _, ls in pages:
            cnt.update({l for l in ls if l})
        repeated = {l for l, c in cnt.items() if c >= 0.5 * len(pages) and 6 <= len(l) <= 80}
    else:
        repeated = set()
    return [(n, [l for l in ls if l not in repeated and not PAGE_NUM.match(l)]) for n, ls in pages]


# ---------------------------------------------------------------- sections and chunks
def web_heading(line: str, nxt: str) -> bool:
    """Web pages: a short Title-Case line without final punctuation, followed by a long sentence, is a heading
    (e.g. 'Attendance Policy' followed by the policy text)."""
    w = line.split()
    return (2 <= len(w) <= 7 and line[0].isupper() and line[-1] not in ".;,:" and len(nxt.split()) >= 8
            and sum(x[0].isupper() for x in w if x[0].isalpha()) >= 0.5 * len(w))


def split_sections(pages, default_title: str, web: bool = False) -> list[dict]:
    sections = [{"title": default_title, "page": pages[0][0] if pages else 1, "paras": [[]]}]
    for page_no, lines in pages:
        for i, line in enumerate(lines):
            cur = sections[-1]["paras"]
            nxt = next((x for x in lines[i + 1:] if x), "")
            if not line:
                if cur[-1]:
                    cur.append([])
            elif is_heading(line) or (web and web_heading(line, nxt)):
                sections.append({"title": line, "page": page_no, "paras": [[]]})
            elif MARKER_ONLY.match(line):          # "a)" alone on a line: text follows on the next line
                if cur[-1]:
                    cur.append([])
                cur[-1].append(line)
            elif LIST_START.match(line) and cur[-1] and not MARKER_ONLY.match(cur[-1][-1]):
                cur.append([line])
            else:
                cur[-1].append(line)
    out = []
    for s in sections:
        paras = [re.sub(r"\s+", " ", " ".join(p)).strip() for p in s["paras"] if p]
        paras = [p for p in paras if p]
        if paras:
            out.append({"title": s["title"], "page": s["page"], "paras": paras})
    return out


def merge_small(sections: list[dict], min_words: int) -> list[dict]:
    """Tiny sections (a heading with one line) are merged into the previous one; heading text is kept inside."""
    out = []
    for s in sections:
        w = sum(len(p.split()) for p in s["paras"])
        if out and out[-1]["words"] < min_words:
            prev = out[-1]
            prev["paras"] += [s["title"]] + s["paras"]
            prev["words"] += w + len(s["title"].split())
        else:
            out.append({**s, "words": w})
    if len(out) > 1 and out[-1]["words"] < min_words:
        last = out.pop()
        out[-1]["paras"] += [last["title"]] + last["paras"]
    return out


def explode(unit: str, max_words: int) -> list[str]:
    if len(unit.split()) <= max_words:
        return [unit]
    out = []
    for s in (x for x in re.split(r"(?<=[.!?])\s+", unit) if x):
        w = s.split()
        out += [s] if len(w) <= max_words else [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)]
    return out


def pack(units: list[str], max_words: int, overlap_words: int) -> list[str]:
    chunks, cur, cur_w = [], [], 0
    for u in units:
        w = len(u.split())
        if cur and cur_w + w > max_words:
            chunks.append(" ".join(cur))
            keep, kw = [], 0
            for prev in reversed(cur):
                pw = len(prev.split())
                if kw + pw > overlap_words:
                    break
                keep.insert(0, prev)
                kw += pw
            cur, cur_w = keep, kw
        cur.append(u)
        cur_w += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_section(paras: list[str], max_words: int, overlap_words: int) -> list[str]:
    units = [x for p in paras for x in explode(p, max_words)]
    return pack(units, max_words, overlap_words)


def build_chunks(raw_dir: Path, max_words: int = config.CHUNK_MAX_WORDS, overlap_words: int = config.CHUNK_OVERLAP_WORDS,
                 min_section_words: int = 60, exclude: str | None = None, verbose: bool = True) -> list[dict]:
    exclude = config.EXCLUDE_DOCS if exclude is None else exclude
    excl = re.compile(exclude, re.I) if exclude else None
    docs = load_documents(raw_dir, excl)
    if not docs:
        raise SystemExit(f"No usable documents found in {raw_dir}. Put .jsonl / .txt / .pdf files there.")
    strip_web_boilerplate(docs)
    chunks, seen_bodies, slugs = [], set(), Counter()
    for d in docs:
        if excl and excl.search(d["title"]):
            if verbose:
                print(f"  excluded by filter: {d['title']}")
            continue
        pages = strip_running_lines(d["pages"])
        sections = split_sections(pages,"Introduction",d["source_type"] == "webpage")
        slug = slugify(d["title"])
        slugs[slug] += 1
        if slugs[slug] > 1:
            slug += f"_{hashlib.md5(d['url'].encode()).hexdigest()[:4]}"
        n = dup = 0
        for sec in sections:
            for body in chunk_section(sec["paras"], max_words, overlap_words):
                key = hashlib.md5(body.lower().encode()).hexdigest()
                if len(body.split()) < 6 or key in seen_bodies:
                    dup += key in seen_bodies
                    continue
                seen_bodies.add(key)
                chunks.append({"id": f"{slug}-{n:04d}", "doc": d["title"], "section": sec["title"], "page": sec["page"],
                               "url": d["url"], "source_type": d["source_type"], "body": body,
                               "text": f"{d['title']} | {sec['title']}\n{body}"})
                n += 1
        if verbose:
            print(f"  {d['title'][:55]:<55} {len(sections):>4} sections -> {n:>4} chunks" + (f" ({dup} duplicates dropped)" if dup else ""))
    return chunks


def report(chunks: list[dict]) -> str:
    wc = [len(c["body"].split()) for c in chunks]
    per_doc = Counter(c["doc"] for c in chunks)
    lines = [f"Total chunks: {len(chunks)} from {len(per_doc)} documents",
             f"Words per chunk: min {min(wc)}, median {int(statistics.median(wc))}, max {max(wc)}",
             f"Chunks under 30 words: {sum(w < 30 for w in wc)}   over 300 words: {sum(w > 300 for w in wc)}", "", "Chunks per document:"]
    lines += [f"  {n:>4}  {d}" for d, n in per_doc.most_common()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=config.RAW_DIR)
    ap.add_argument("--out", type=Path, default=config.INDEX_DIR)
    ap.add_argument("--max-words", type=int, default=config.CHUNK_MAX_WORDS)
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP_WORDS)
    ap.add_argument("--min-section-words", type=int, default=60)
    ap.add_argument("--exclude", default=None, help="regex of document titles to skip (default: SIBAU_EXCLUDE)")
    a = ap.parse_args()
    print(f"Reading documents from {a.raw}")
    chunks = build_chunks(a.raw, a.max_words, a.overlap, a.min_section_words, a.exclude)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    rep = report(chunks)
    (a.out / "chunk_report.txt").write_text(rep, encoding="utf-8")
    print("\n" + rep.split("\n\nChunks per document")[0])
    print(f"\nWrote {a.out / 'chunks.jsonl'}  (full report: chunk_report.txt)")
    print('Next: python -m sibau.build_index   then   python -m evaluation.find_chunks "attendance"')


if __name__ == "__main__":
    main()