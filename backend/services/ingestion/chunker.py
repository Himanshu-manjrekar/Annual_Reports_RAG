import re

import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")
MARK = re.compile(r"⟦p(\d+)⟧\s?")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
TOTAL_ROW = re.compile(r"(?i)^\|\s*(total|net|profit|loss|balance|cash and cash equivalents|equity|assets|liabilities)\b")


def count_tokens(text):
    return len(_enc.encode(text, disallowed_special=()))


def strip_markers(text):
    return MARK.sub("", text)


def marker(page):
    return f"⟦p{page}⟧"


def make_prefix(filename, section, scope, p0, p1, ctype):
    pages = f"Page {p0}" if p0 == p1 else f"Pages {p0}-{p1}"
    scope_part = f" | Scope: {scope}" if scope and scope != "none" else ""
    kind = "Table" if ctype == "table" else "Text"
    return f"[Doc: {filename} | Section: {section}{scope_part} | {pages} | {kind}]"


def hard_split(text, limit):
    words, out, cur = text.split(), [], []
    for w in words:
        cur.append(w)
        if len(cur) % 25 == 0 and count_tokens(" ".join(cur)) > limit:
            out.append(" ".join(cur[:-1]))
            cur = [w]
    if cur:
        out.append(" ".join(cur))
    return out


class Chunker:
    def __init__(self, doc_id, filename, chunk_tokens=600, table_tokens=1500, overlap_tokens=80):
        self.doc_id, self.filename = doc_id, filename
        self.target, self.hard = chunk_tokens, int(chunk_tokens * 1.25)
        self.overlap = overlap_tokens
        self.table_tokens = table_tokens
        self.chunks = []
        self.cur = None

    def _new_id(self):
        return f"{self.doc_id}:{len(self.chunks):05d}"

    def _emit(self, text, p0, p1, section, scope, ctype, table_ids=()):
        body = strip_markers(text).strip()
        if ctype == "text" and count_tokens(body) < 12:
            return
        prefix = make_prefix(self.filename, section, scope, p0, p1, ctype)
        embed_text = prefix + "\n" + body
        self.chunks.append({
            "chunk_id": self._new_id(), "doc_id": self.doc_id, "page_start": p0, "page_end": p1,
            "section": section, "scope": scope, "type": ctype, "text": text.strip(),
            "embed_text": embed_text, "token_count": count_tokens(embed_text), "table_ids": list(table_ids),
        })

    def _start(self, page, section, scope):
        self.cur = {"parts": [], "tokens": 0, "p0": page, "p1": page, "last_page": None,
                    "section": section, "scope": scope, "sents": []}

    def _add(self, page, text, sents=None):
        c = self.cur
        if c["last_page"] != page:
            c["parts"].append(marker(page))
            c["last_page"] = page
        c["parts"].append(text)
        c["tokens"] += count_tokens(text)
        c["p1"] = max(c["p1"], page)
        c["sents"] = sents if sents is not None else [(page, text)]

    def flush_text(self, carry_overlap=True):
        c = self.cur
        self.cur = None
        if not c or not c["parts"]:
            return None
        self._emit("\n".join(c["parts"]), c["p0"], c["p1"], c["section"], c["scope"], "text")
        if carry_overlap and c["sents"]:
            return c["sents"][-1]
        return None

    def add_paragraph(self, page, text, section, scope, heading_level=None):
        if heading_level == "major":
            self.flush_text(carry_overlap=False)
            self._start(page, section, scope)
            self._add(page, "## " + text)
            return
        line = "### " + text if heading_level == "minor" else text
        pieces = [line]
        if count_tokens(line) > self.hard:
            sents = SENT.split(line)
            pieces, buf = [], ""
            for s in sents:
                if buf and count_tokens(buf + " " + s) > self.target:
                    pieces.append(buf)
                    buf = s
                else:
                    buf = (buf + " " + s).strip()
            if buf:
                pieces.append(buf)
            pieces = [q for piece in pieces for q in (hard_split(piece, self.target) if count_tokens(piece) > self.hard else [piece])]
        for p in pieces:
            if self.cur is None:
                self._start(page, section, scope)
            t = count_tokens(p)
            if self.cur["tokens"] + t > self.target and self.cur["tokens"] > 0:
                last = self.flush_text()
                self._start(page, section, scope)
                if last and count_tokens(last[1]) <= self.overlap:
                    self._add(last[0], last[1])
            self._add(page, p)

    def add_table(self, tables):
        """tables: the pieces of one logical table, which may continue across pages."""
        self.flush_text(carry_overlap=False)
        first = tables[0]
        title = first["caption"]
        if first["units"]:
            title = title.replace(first["units"], "")
        title = title.replace("()", "").strip(" ()") or first["section"]
        if not re.search(r"[A-Za-z]{4}", title):
            title = first["section"]
        elif len(title) < 30 and first["section"] and title not in first["section"]:
            title = f"{first['section']} - {title}"
        head = [f"Table: {title}".strip()]
        if first["units"]:
            head.append(f"Units: {first['units']}")
        hdr = ["| " + " | ".join(c.replace("|", "/") for c in first["header"]) + " |",
               "|" + "---|" * len(first["header"])]
        rows = []
        for t in tables:
            for r in t["rows"]:
                r = list(r) + [""] * (len(first["header"]) - len(r))
                cells = " | ".join((c or "").replace("|", "/").replace("\n", " ") for c in r[: len(first["header"])])
                rows.append((t["page"], "| " + cells + " |"))
        base = "\n".join(head + hdr)
        budget = self.table_tokens - count_tokens(base) - 20
        pieces, cur, used = [], [], 0
        for page, row in rows:
            t = count_tokens(row) + 1
            if cur and used + t > budget:
                cut = len(cur)
                for k in range(len(cur) - 1, len(cur) // 2, -1):
                    if TOTAL_ROW.match(cur[k - 1][1]) or not re.search(r"\d", cur[k - 1][1]):
                        cut = k
                        break
                pieces.append(cur[:cut])
                cur = cur[cut:]
                used = sum(count_tokens(r[1]) + 1 for r in cur)
            cur.append((page, row))
            used += t
        if cur:
            pieces.append(cur)
        ids = [t["table_id"] for t in tables]
        for n, piece in enumerate(pieces):
            lines, last_page = [], None
            part = f" (part {n + 1} of {len(pieces)})" if len(pieces) > 1 else ""
            text_head = "\n".join([head[0] + part] + head[1:] + hdr)
            for page, row in piece:
                if page != last_page:
                    lines.append(marker(page))
                    last_page = page
                lines.append(row)
            first_page = piece[0][0]
            text = marker(first_page) + "\n" + text_head + "\n" + "\n".join(lines[1:] if lines[0] == marker(first_page) else lines)
            self._emit(text, piece[0][0], piece[-1][0], first["section"], first["scope"], "table", ids)

    def finish(self):
        self.flush_text(carry_overlap=False)
        return self.chunks


def build_chunks(pages, doc_id, filename, chunk_tokens=600, table_tokens=1500, overlap_tokens=80):
    ch = Chunker(doc_id, filename, chunk_tokens, table_tokens, overlap_tokens)
    by_id = {t["table_id"]: t for p in pages for t in p["tables"]}
    done = set()
    for p in pages:
        events = [("block", b["bbox"][1], b) for b in p["blocks"]]
        tabs = [t for t in p["tables"] if t["table_id"] not in done]
        order = []
        ti = 0
        tabs_sorted = sorted(tabs, key=lambda t: t["bbox"][1])
        for ev in events:
            while ti < len(tabs_sorted) and tabs_sorted[ti]["bbox"][1] <= ev[1]:
                order.append(("table", tabs_sorted[ti]))
                ti += 1
            order.append(("block", ev[2]))
        order += [("table", t) for t in tabs_sorted[ti:]]
        for kind, item in order:
            if kind == "table":
                if item["table_id"] in done:
                    continue
                chain = [item]
                while chain[-1]["continued_by"] and chain[-1]["continued_by"] in by_id:
                    chain.append(by_id[chain[-1]["continued_by"]])
                done.update(t["table_id"] for t in chain)
                ch.add_table(chain)
            else:
                b = item
                ch.add_paragraph(p["page"], b["text"], b["section"], b.get("scope", "none"),
                                 b["level"] if b["role"] == "heading" else None)
    return ch.finish()
