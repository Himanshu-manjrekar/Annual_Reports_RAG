import json
import re
import unicodedata

from .prompts import NOT_FOUND

MARK = re.compile(r"⟦p(\d+)⟧")
NUMBER = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?%?")
TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", " ": " "})


def norm(text):
    t = unicodedata.normalize("NFKC", text).translate(TRANS)
    t = re.sub(r"\s*\|\s*", " | ", t)
    return " ".join(t.split())


def segments(chunk_text):
    parts = MARK.split(chunk_text)
    segs, offset, joined = [], 0, []
    page = None
    if parts[0].strip():
        segs.append((None, norm(parts[0])))
    for i in range(1, len(parts), 2):
        segs.append((int(parts[i]), norm(parts[i + 1])))
    out = []
    for pg, txt in segs:
        out.append((pg, offset, offset + len(txt)))
        joined.append(txt)
        offset += len(txt) + 1
    return " ".join(joined), out


ELLIPSIS = re.compile(r"\s*(?:\.{3,}|\u2026)\s*")


def find_pages(excerpt, chunk):
    """Return list of (start_page, end_page) for every occurrence of the excerpt in the chunk text.
    An excerpt may skip text with an explicit "..."; then every fragment must be verbatim in the chunk and
    the pages come from the first fragment."""
    hay, segs = segments(chunk["text"])
    fragments = [norm(f) for f in ELLIPSIS.split(excerpt) if norm(f)]
    if not fragments:
        return []
    if len(fragments) > 1 and any(f not in hay for f in fragments):
        return []
    needle = fragments[0]

    def page_at(off):
        for pg, a, b in segs:
            if a <= off <= b:
                return pg
        return segs[-1][0]

    hits, pos = [], hay.find(needle)
    while pos != -1:
        hits.append((page_at(pos), page_at(pos + len(needle) - 1)))
        pos = hay.find(needle, pos + 1)
    return hits


def parse_json(text):
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    data = json.loads(t[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    if not isinstance(data.get("answer"), str) or not isinstance(data.get("found"), bool):
        raise ValueError('"answer" must be a string and "found" a boolean')
    cites = data.get("citations", [])
    if not isinstance(cites, list):
        raise ValueError('"citations" must be a list')
    for c in cites:
        if not isinstance(c, dict) or not isinstance(c.get("excerpt"), str) or not isinstance(c.get("chunk_id"), str):
            raise ValueError("each citation needs chunk_id (string) and excerpt (string)")
        try:
            c["page"] = int(c.get("page"))
        except (TypeError, ValueError):
            raise ValueError("each citation needs an integer page")
    data["citations"] = cites
    return data


def to_float(tok):
    t = tok.strip().rstrip("%")
    neg = t.startswith("(") and t.endswith(")") or t.startswith("-")
    t = t.strip("()-").replace(",", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def numbers_in(text):
    out = []
    for m in NUMBER.findall(text):
        digits = re.sub(r"\D", "", m)
        if len(digits) < 2:
            continue
        v = to_float(m)
        if v is not None:
            out.append((m.strip("()%-"), v))
    return out


def is_year(tok):
    return bool(re.fullmatch(r"(19|20)\d{2}", tok.replace(",", "")))


MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
NON_VALUES = re.compile(
    rf"(?i)\b\d{{1,2}}(?:st|nd|rd|th)?[\s,]+(?:of\s+)?{MONTHS}\b|\b{MONTHS}\.?\s+\d{{1,2}}\b"
    r"|\bFY\s?\d{2,4}(?:-\d{2,4})?|\b(?:19|20)\d{2}-\d{2,4}\b|\b(?:page|pages|note|notes|schedule|q|quarter)\s*\d+")


def ungrounded_numbers(answer, excerpts, question, context_texts=()):
    """Numbers in the answer that are neither in a cited excerpt, nor in the question, nor a simple derived value.
    Dates, fiscal-year labels and page/note references are not treated as values."""
    answer = NON_VALUES.sub(" ", answer)
    ex_text = " ".join(norm(e) for e in excerpts)
    ex_raw = {m.replace(",", "") for m, _ in numbers_in(ex_text)}
    ex_vals = [v for _, v in numbers_in(ex_text)]
    q_raw = {m.replace(",", "") for m, _ in numbers_in(question)}
    ctx_raw = {m.replace(",", "") for t in context_texts for m, _ in numbers_in(norm(t))}
    bad = []
    for tok, val in numbers_in(answer):
        plain = tok.replace(",", "")
        if is_year(tok) or plain in ex_raw or plain in q_raw or plain in ctx_raw:
            continue
        if derived(val, ex_vals):
            continue
        bad.append(tok)
    return bad


def derived(val, vals):
    cands = []
    for a in vals:
        for b in vals:
            cands += [a - b, abs(a - b), a + b]
            if b:
                cands += [(a - b) / abs(b) * 100, a / b * 100, a / b]
    tol = max(0.06, abs(val) * 0.006)
    return any(abs(abs(val) - abs(c)) <= tol for c in cands)


def verify_answer(parsed, chunks_by_id, question):
    notes, valid, rejected = [], [], []
    if not parsed.get("found"):
        return {"found": False, "answer": NOT_FOUND, "citations": [], "rejected": [], "notes": notes}
    for c in parsed.get("citations", []):
        cid, page, excerpt = c["chunk_id"], c["page"], c["excerpt"]
        chunk = chunks_by_id.get(cid)
        rec = {"chunk_id": cid, "page": page, "excerpt": excerpt}
        if chunk is None:
            rejected.append({**rec, "reason": "chunk_id was not in the context"})
            continue
        if not excerpt.strip():
            rejected.append({**rec, "reason": "empty excerpt"})
            continue
        hits = find_pages(excerpt, chunk)
        if not hits:
            rejected.append({**rec, "reason": "excerpt is not verbatim text of the cited chunk"})
            continue
        if not (chunk["page_start"] <= page <= chunk["page_end"]):
            rejected.append({**rec, "reason": f"page {page} is outside the chunk's pages "
                                              f"{chunk['page_start']}-{chunk['page_end']}"})
            continue
        ok = any(a is not None and b is not None and a <= page <= b for a, b in hits)
        if not ok:
            fixed = hits[0][0]
            if fixed is None:
                rejected.append({**rec, "reason": "page could not be derived"})
                continue
            notes.append(f"page corrected from {page} to {fixed} for {cid}")
            rec["page_corrected_from"] = page
            rec["page"] = fixed
        rec.update(section=chunk["section"], is_table=chunk["type"] == "table", scope=chunk.get("scope", "none"))
        valid.append(rec)
    if not valid:
        notes.append("no citation survived verification")
        return {"found": False, "answer": NOT_FOUND, "citations": [], "rejected": rejected, "notes": notes}
    bad = ungrounded_numbers(parsed["answer"], [v["excerpt"] for v in valid], question,
                             [c["text"] for c in chunks_by_id.values()])
    if bad:
        notes.append("answer contains numbers that are not in any cited excerpt: " + ", ".join(bad[:8]))
        return {"found": False, "answer": NOT_FOUND, "citations": [], "rejected": rejected + [{**v, "reason": "answer contains numbers not found in the cited excerpts"} for v in valid], "notes": notes}
    return {"found": True, "answer": parsed["answer"].strip(), "citations": valid, "rejected": rejected, "notes": notes}
