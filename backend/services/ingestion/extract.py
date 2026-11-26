import re
from collections import Counter

import pymupdf

from . import tables as T
from .sections import (STATEMENT_RE, SectionTracker, body_font_size,
                       classify_heading, despace_line, scope_of)

BAND = 0.08
STATEMENT_HINT = re.compile(
    r"(?i)(balance sheet|profit and loss|profit & loss|cash flow|changes in equity|schedules? (to|forming)|notes? (to|forming)|revenue account)"
)


def norm_band(text):
    return re.sub(r"\d", "#", " ".join(text.split())).lower()


def read_lines(page):
    out = []
    d = page.get_text("dict")
    for bi, b in enumerate(d["blocks"]):
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in l["spans"]).replace("\xa0", " ").strip()
            main = max(spans, key=lambda s: len(s["text"]))
            bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
            out.append({
                "text": text, "bbox": tuple(l["bbox"]), "size": round(main["size"] * 2) / 2,
                "bold": bool(bold), "block": bi,
            })
    return out


def fix_letterspaced(page, bbox):
    d = page.get_text("rawdict", clip=pymupdf.Rect(bbox) + (-1, -1, 1, 1))
    chars = [c for b in d["blocks"] if b.get("type") == 0 for l in b["lines"]
             for s in l["spans"] for c in s["chars"] if c["c"].strip()]
    chars.sort(key=lambda c: c["bbox"][0])
    if len(chars) < 4:
        return None
    gaps = [chars[i + 1]["bbox"][0] - chars[i]["bbox"][2] for i in range(len(chars) - 1)]
    sg = sorted(gaps)
    best, thr = 0, None
    for i in range(len(sg) - 1):
        if sg[i] >= 0.5 and sg[i + 1] / sg[i] > best:
            best, thr = sg[i + 1] / sg[i], (sg[i] + sg[i + 1]) / 2
    if thr is None or best < 1.5:
        return None
    out = chars[0]["c"]
    for g, c in zip(gaps, chars[1:]):
        out += (" " if g > thr else "") + c["c"]
    return out


def find_repeating(all_lines, heights, n_pages):
    cnt = Counter()
    for lines, H in zip(all_lines, heights):
        seen = set()
        for l in lines:
            if l["bbox"][3] < H * BAND or l["bbox"][1] > H * (1 - BAND):
                n = norm_band(l["text"])
                if n and not re.fullmatch(r"#+", n):
                    seen.add(n)
        cnt.update(seen)
    need = max(4, int(0.2 * n_pages))
    return {k for k, v in cnt.items() if v >= need}


def order_lines(lines, W):
    if not lines:
        return []
    mid = W / 2
    crossing = [l for l in lines if l["bbox"][0] < mid - 20 and l["bbox"][2] > mid + 20]
    left = [l for l in lines if l not in crossing and l["bbox"][2] <= mid + 20]
    right = [l for l in lines if l not in crossing and l["bbox"][0] >= mid - 20]
    two_col = len(left) >= 5 and len(right) >= 5 and len(crossing) <= 0.2 * len(lines)
    if not two_col:
        return sorted(lines, key=lambda l: (round(l["bbox"][1] / 3), l["bbox"][0]))
    seps = sorted(crossing, key=lambda l: l["bbox"][1])
    ordered, top = [], -1
    for sep in seps + [None]:
        limit = sep["bbox"][1] if sep else 1e9
        band_l = [l for l in left if top <= l["bbox"][1] < limit]
        band_r = [l for l in right if top <= l["bbox"][1] < limit]
        ordered += sorted(band_l, key=lambda l: l["bbox"][1]) + sorted(band_r, key=lambda l: l["bbox"][1])
        if sep:
            ordered.append(sep)
            top = sep["bbox"][3] - 0.5
    return ordered


def join_text(prev, nxt):
    if prev.endswith("-") and nxt[:1].islower():
        return prev[:-1] + nxt
    return prev + " " + nxt


def build_blocks(lines, body, tracker, page):
    blocks, cur = [], None
    for l in lines:
        text = l["text"]
        if despace_line(text) is None:
            fixed = fix_letterspaced(page, l["bbox"])
            if fixed:
                text = fixed
        level = classify_heading(text, l["size"], l["bold"], body)
        if level:
            if cur:
                blocks.append(cur)
                cur = None
            last = blocks[-1] if blocks else None
            if (last and last["role"] == "heading" and last["level"] == level and last["size"] == l["size"]
                    and l["bbox"][1] - last["bbox"][3] < l["size"] * 0.8):
                last["text"] += " " + text
                last["bbox"] = (last["bbox"][0], last["bbox"][1], max(last["bbox"][2], l["bbox"][2]), l["bbox"][3])
                tracker.feed(last["text"], level)
                last["section"] = tracker.label
            else:
                tracker.feed(text, level)
                blocks.append({"role": "heading", "level": level, "text": text, "size": l["size"],
                               "bbox": l["bbox"], "section": tracker.label, "scope": tracker.scope})
            continue
        gap = (l["bbox"][1] - cur["bbox"][3]) if cur else 0
        same_col = cur and abs(l["bbox"][0] - cur["bbox"][0]) < 40
        if cur and same_col and gap < l["size"] * 0.6 and gap > -l["size"]:
            cur["text"] = join_text(cur["text"], text)
            cur["bbox"] = (min(cur["bbox"][0], l["bbox"][0]), cur["bbox"][1],
                           max(cur["bbox"][2], l["bbox"][2]), l["bbox"][3])
        else:
            if cur:
                blocks.append(cur)
            cur = {"role": "body", "text": text, "size": l["size"], "bbox": l["bbox"],
                   "section": tracker.label, "scope": tracker.scope}
    if cur:
        blocks.append(cur)
    for b in blocks:
        b["section"] = b.get("section") or tracker.label
        b["bbox"] = [round(x, 1) for x in b["bbox"]]
    return blocks


def looks_like_statement(lines):
    head = " ".join(l["text"] for l in lines[:14])
    if not STATEMENT_HINT.search(head):
        return False
    numeric = sum(1 for l in lines if len(re.findall(r"\d[\d,]{2,}", l["text"])) >= 2 or re.search(r"\d[\d,]{3,}\s*$", l["text"]))
    return numeric >= 8


def worth_table_search(lines):
    numeric = sum(1 for l in lines if re.search(r"\d[\d,.]*\)?\s*$", l["text"]) or len(re.findall(r"\d[\d,]{2,}", l["text"])) >= 2)
    return numeric >= 6


def make_tables(page, kept, doc_id, pno, W, H, safe=False):
    if not worth_table_search(kept):
        return []
    words = [w[:5] for w in page.get_text("words")]
    regions = T.find_table_regions(page, use_layout=not safe)
    page_tokens = {w[4] for w in words}
    found = []
    for reg in regions:
        g = None
        if T.numeric_share(reg["raw"]) >= 0.25:
            g = T.grid_table(words, reg["bbox"])
            method = "word_grid"
        if g is None:
            g = T.text_table(reg["raw"], page_tokens)
            method = "find_tables"
        if g:
            found.append((g.get("bbox") or reg["bbox"], reg["raw"], g, method))
    if not found and looks_like_statement(kept):
        bbox = (0, H * BAND, W, H * (1 - BAND))
        g = T.grid_table(words, bbox)
        if g:
            found.append((bbox, [], g, "word_grid_fallback"))
    return found


def line_in_region(l, bbox):
    cx, cy = (l["bbox"][0] + l["bbox"][2]) / 2, (l["bbox"][1] + l["bbox"][3]) / 2
    return bbox[0] - 45 <= cx <= bbox[2] + 45 and bbox[1] - 2 <= cy <= bbox[3] + 2


class PageSkipped(Exception):
    pass


def fallback_page(page, pno, W, H, tracker, report, body, err, skipped):
    text = ""
    if not skipped:
        try:
            text = " ".join(page.get_text().split())
        except Exception:
            text = ""
    blocks = []
    if text:
        blocks = [{"role": "body", "text": text, "size": body, "bbox": [0, 0, round(W, 1), round(H, 1)],
                   "section": tracker.label, "scope": tracker.scope}]
    report["warnings"].append(f"page {pno}: " + ("skipped (the extractor kept crashing on it)" if skipped else
                              f"layout analysis failed ({type(err).__name__}: {err}); plain text used"))
    low = len(text) < 50
    if low:
        report["low_text_pages"].append(pno)
    return {"page": pno, "printed_page": None, "section_start": None, "blocks": blocks, "tables": [],
            "is_low_text": low, "has_images": False, "char_count": len(text)}


def extract_document(path, doc_id, progress=None, safe_pages=(), page_hook=None, skip_pages=()):
    """safe_pages: pages where the ML layout model is skipped (it crashed there before).
    skip_pages: pages that crashed even in safe mode; they are left out (reported as warnings).
    page_hook(pno) is called before native work on each page so a crash can be traced to a page."""
    doc = pymupdf.open(path)
    n = doc.page_count
    report = {"page_count": n, "low_text_pages": [], "statement_pages_without_table": [], "warnings": []}
    all_lines, heights, widths, sizes = [], [], [], Counter()
    for i, page in enumerate(doc):
        if page_hook:
            page_hook(i + 1)
        try:
            lines = [] if (i + 1) in skip_pages else read_lines(page)
        except Exception as e:
            lines = []
            report["warnings"].append(f"page {i + 1}: could not be scanned ({type(e).__name__}: {e})")
        all_lines.append(lines)
        try:
            heights.append(page.rect.height)
            widths.append(page.rect.width)
        except Exception:
            heights.append(842.0)
            widths.append(595.0)
        for l in lines:
            sizes[l["size"]] += len(l["text"])
        if progress and i % 20 == 0:
            progress(stage="scanning", pages_done=i, pages_total=n)
    body = body_font_size(sizes)
    repeating = find_repeating(all_lines, heights, n)
    tracker = SectionTracker()
    pages, ntables = [], 0

    for i, page in enumerate(doc):
        pno, H, W = i + 1, heights[i], widths[i]
        try:
            if pno in skip_pages:
                raise PageSkipped()
            printed, kept = None, []
            for l in all_lines[i]:
                in_band = l["bbox"][3] < H * BAND or l["bbox"][1] > H * (1 - BAND)
                if in_band and re.fullmatch(r"\d{1,4}", l["text"]):
                    printed = l["text"]
                    continue
                if in_band and norm_band(l["text"]) in repeating:
                    continue
                kept.append(l)

            if page_hook:
                page_hook(pno)
            found = make_tables(page, kept, doc_id, pno, W, H, safe=pno in safe_pages)
            recs, removed = [], set()
            for k, (bbox, raw, g, method) in enumerate(found):
                for j, l in enumerate(kept):
                    if line_in_region(l, bbox):
                        removed.add(j)
                above = [(j, l) for j, l in enumerate(kept)
                         if j not in removed and l["bbox"][3] <= bbox[1] + 2 and bbox[1] - l["bbox"][3] < 75]
                above.sort(key=lambda x: -x[1]["bbox"][3])
                cap_lines = sorted(above[:3], key=lambda x: x[1]["bbox"][1])
                cap_texts = []
                for j, l in cap_lines:
                    t = l["text"]
                    if despace_line(t) is None:
                        t = fix_letterspaced(page, l["bbox"]) or t
                    if len(t.split()) >= 2:
                        cap_texts.append(t)
                        removed.add(j)
                caption = " ".join(cap_texts + g.get("title_rows", [])).strip()
                units = T.find_units(caption, " ".join(g["header"]), " ".join(g.get("title_rows", [])))
                title = table_title(caption)
                if title:
                    tracker.feed(title, "major")
                scope = scope_of(caption, tracker.scope)
                recs.append({
                    "table_id": f"{doc_id}:t{pno:04d}:{k}", "page": pno, "bbox": [round(x, 1) for x in bbox],
                    "caption": caption, "units": units, "scope": scope, "header": g["header"],
                    "rows": g["rows"], "markdown": T.to_markdown(g["header"], g["rows"]),
                    "raw_cells": raw, "source": method, "continues_from": None, "continued_by": None,
                    "section": None,
                })
            ntables += len(recs)
            text_lines = [l for j, l in enumerate(kept) if j not in removed]
            blocks = build_blocks(order_lines(text_lines, W), body, tracker, page)
            for t in recs:
                t["section"] = tracker.label
            chars = sum(len(b["text"]) for b in blocks) + sum(len(t["markdown"]) for t in recs)
            low = chars < 50
            if low:
                report["low_text_pages"].append(pno)
            if not recs and looks_like_statement(kept):
                report["statement_pages_without_table"].append(pno)
            pages.append({
                "page": pno, "printed_page": printed, "section_start": None, "blocks": blocks, "tables": recs,
                "is_low_text": low, "has_images": bool(page.get_images()), "char_count": chars,
            })
        except Exception as e:
            pages.append(fallback_page(page, pno, W, H, tracker, report, body, e, pno in skip_pages))
        if progress and (i % 5 == 0 or i == n - 1):
            progress(stage="extracting", pages_done=i + 1, pages_total=n, tables_found=ntables)
    link_continued_tables(pages, heights)
    report["standalone_inferred_tables"] = infer_standalone_scope(pages)
    report["tables"] = ntables
    report["safe_mode_pages"] = sorted(safe_pages)
    report["skipped_pages"] = sorted(skip_pages)
    report["body_font_size"] = body
    report["repeating_header_footer_patterns"] = sorted(repeating)[:20]
    doc.close()
    return pages, report


def generic_header(h):
    return all(re.fullmatch(r"Column \d+|", c.strip()) for c in h[1:])


def table_title(caption):
    c = " ".join(caption.split())
    if not STATEMENT_RE.match(c):
        return None
    return re.split(r"(?i)\s+(?:as at|as on|for the|\()|\(", c)[0].strip()


PRIMARY_STATEMENT = re.compile(
    r"(?i)^(balance sheet|statement of profit|profit and loss|statement of cash flow|cash flow statement|"
    r"statement of changes in equity)")


def infer_standalone_scope(pages):
    """Reports often title the standalone statements just 'Balance Sheet'; if a consolidated set follows, label the earlier ones standalone."""
    consol = [t["page"] for p in pages for t in p["tables"]
              if t["scope"] == "consolidated" and PRIMARY_STATEMENT.search((t["caption"] or "").replace("Consolidated ", "", 1))]
    if not consol:
        return 0
    first, n = min(consol), 0
    for p in pages:
        if p["page"] >= first:
            break
        for t in p["tables"]:
            cap = (t["caption"] or "").strip()
            if t["scope"] == "none" and PRIMARY_STATEMENT.search(cap):
                t["scope"], t["caption"] = "standalone", "Standalone " + cap
                if PRIMARY_STATEMENT.search(t["section"] or ""):
                    t["section"] = "Standalone " + t["section"]
                n += 1
    return n


def link_continued_tables(pages, heights):
    for a, b in zip(pages, pages[1:]):
        if not a["tables"] or not b["tables"]:
            continue
        ta, tb = a["tables"][-1], b["tables"][0]
        H = heights[a["page"] - 1]
        if ta["bbox"][3] < H * 0.7 or tb["bbox"][1] > H * 0.3:
            continue
        if len(ta["header"]) != len(tb["header"]):
            continue
        t_a, t_b = table_title(ta["caption"]), table_title(tb["caption"])
        if t_b and t_b.lower() != (t_a or "").lower():
            continue
        if tb["header"] == ta["header"] or generic_header(tb["header"]):
            ta["continued_by"], tb["continues_from"] = tb["table_id"], ta["table_id"]
