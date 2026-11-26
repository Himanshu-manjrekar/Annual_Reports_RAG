import html
import re
import time

from backend.services.ingestion.chunker import count_tokens

from backend.services.llm.base import LLMError

from . import prompts
from .verify import parse_json, verify_answer


class AnswerError(Exception):
    pass


CAP_WORD = re.compile(r"\b[A-Z][A-Za-z&]{2,}\b")
NOT_ENTITIES = {
    "What", "Who", "Whom", "Whose", "Which", "When", "Where", "Why", "How", "Did", "Does", "Is", "Are", "Was", "Were",
    "Can", "Could", "Will", "Would", "Should", "The", "And", "For", "From", "Please", "Tell", "Give", "List", "Show",
    "Explain", "Compare", "Rs", "USD", "INR", "Mln", "Lakh", "Lakhs", "Crore", "Crores", "January", "February",
    "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
}


def unknown_names(question, vocab):
    q = re.sub(r"['\u2019]s\b", "", question)
    out = []
    for m in CAP_WORD.finditer(q):
        w = m.group(0)
        if m.start() == 0 or w in NOT_ENTITIES or w.lower() in vocab:
            continue
        out.append(w)
    return out


def build_context(chunks, budget):
    parts, used = [], 0
    for i, c in enumerate(chunks):
        t = count_tokens(c["text"]) + 40
        if i >= 3 and used + t > budget:
            break
        pages = str(c["page_start"]) if c["page_start"] == c["page_end"] else f"{c['page_start']}-{c['page_end']}"
        section = c["section"].replace('"', "'")
        parts.append(f'<chunk id="{c["chunk_id"]}" pages="{pages}" section="{section}" type="{c["type"]}">\n'
                     f'{c["text"]}\n</chunk>')
        used += t
    return "\n\n".join(parts), len(parts)


def excerpt_html(excerpt, chunk, is_table):
    if not is_table:
        return "<p>" + html.escape(excerpt) + "</p>"
    lines = [ln for ln in chunk["text"].splitlines() if ln.startswith("|")]
    header = lines[0] if lines else ""

    def cells(line):
        return [c.strip() for c in line.strip().strip("|").split("|")]

    rows = [ln for ln in excerpt.splitlines() if ln.strip().startswith("|") and not set(ln.strip()) <= set("|-: ")]
    if not rows:
        return "<p>" + html.escape(excerpt) + "</p>"
    out = ["<table class='cite'><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells(header)) + "</tr></thead><tbody>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells(r)) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def not_found(question, llm, reason, retrieval=None, timings=None, chunks=None, notes=None):
    return {
        "question": question, "answer": prompts.NOT_FOUND, "found": False, "citations": [], "rejected": [],
        "provider": llm.name, "model": llm.model, "gate_passed": bool(retrieval and retrieval["gate_passed"]),
        "reason": reason, "retrieved": retrieval["ranked"] if retrieval else [],
        "best_dense": retrieval["best_dense"] if retrieval else None,
        "best_bm25": retrieval["best_bm25"] if retrieval else None,
        "context_chunks": [], "notes": notes or [], "timings": timings or {},
    }


def answer_question(settings, store, retriever, llm, doc_id, question):
    t0 = time.time()
    timings = {}
    doc = store.get_document(doc_id)
    if not doc or doc["status"] != "ready":
        raise AnswerError("This document is not ready for questions yet.")
    if doc["embedding_model"] != settings.embedding_model:
        raise AnswerError(f"Document was indexed with {doc['embedding_model']!r} but EMBEDDING_MODEL is "
                          f"{settings.embedding_model!r}. Re-index the document.")

    rewritten = None
    if settings.query_rewrite:
        try:
            rewritten = llm.complete(prompts.REWRITE_SYSTEM, question, max_tokens=80).strip().splitlines()[0]
        except (LLMError, IndexError):
            rewritten = None

    missing = unknown_names(question, retriever.vocab(doc_id))
    if missing:  # never answer about a company / term the document does not mention
        return not_found(question, llm, "the question mentions " + ", ".join(missing) +
                         ", which does not appear anywhere in this document")
    t = time.time()
    retrieval = retriever.retrieve(doc_id, question, rewritten)
    timings["retrieve_s"] = round(time.time() - t, 2)
    if not retrieval["gate_passed"]:
        return not_found(question, llm, "relevance gate: best similarity below MIN_SCORE", retrieval, timings)

    chunks = [store.get_chunk(r["chunk_id"]) for r in retrieval["ranked"]]
    chunks = [c for c in chunks if c]
    budget = settings.context_tokens
    reply = None
    for attempt in range(2):
        context, n_used = build_context(chunks, budget)
        user = prompts.USER_TEMPLATE.format(context=context, question=question)
        t = time.time()
        try:
            reply = llm.complete(prompts.SYSTEM_PROMPT, user, max_tokens=settings.llm_max_tokens, json_schema=prompts.ANSWER_SCHEMA)
            timings["llm_s"] = round(time.time() - t, 2)
            break
        except LLMError as e:
            if attempt == 0 and e.kind == "bad_request" and "context" in e.message.lower():
                budget //= 2
                continue
            raise
    used_chunks = chunks[:n_used]
    by_id = {c["chunk_id"]: c for c in used_chunks}

    notes = []
    try:
        parsed = parse_json(reply)
    except ValueError as e:
        notes.append(f"first reply was not valid JSON ({e}); retried once")
        repair = user + "\n\n" + prompts.JSON_REPAIR_PROMPT.format(error=e, previous=(reply or "")[:3000])
        reply = llm.complete(prompts.SYSTEM_PROMPT, repair, max_tokens=settings.llm_max_tokens, json_schema=prompts.ANSWER_SCHEMA)
        try:
            parsed = parse_json(reply)
        except ValueError as e2:
            notes.append(f"second reply was not valid JSON either ({e2})")
            res = not_found(question, llm, "model did not return valid JSON", retrieval, timings, notes=notes)
            res["context_chunks"] = [c["chunk_id"] for c in used_chunks]
            return res

    v = verify_answer(parsed, by_id, question)
    for c in v["citations"]:
        c["excerpt_html"] = excerpt_html(c["excerpt"], by_id[c["chunk_id"]], c["is_table"])
    timings["total_s"] = round(time.time() - t0, 2)
    return {
        "question": question, "answer": v["answer"], "found": v["found"], "citations": v["citations"],
        "rejected": v["rejected"], "provider": llm.name, "model": llm.model, "gate_passed": True,
        "reason": "" if v["found"] else "no verified citation / unsupported answer",
        "retrieved": retrieval["ranked"], "best_dense": retrieval["best_dense"], "best_bm25": retrieval["best_bm25"],
        "context_chunks": [c["chunk_id"] for c in used_chunks], "notes": notes + v["notes"],
        "timings": timings, "model_answer_raw": parsed.get("answer", ""),
    }
