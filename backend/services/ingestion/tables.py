"""Table extraction.

find_tables() is used to locate table regions. On real annual reports its cell
contents are unreliable for financial statements (labels lost, columns merged),
so numeric tables are rebuilt from word coordinates: rows by y position, value
columns from the right edges of numbers, header text assigned to columns by x.
"""
import re
from statistics import median

NUM = re.compile(r"^\(?[-–—]?\d[\d,]*(\.\d+)?\)?%?$")
NOTE_SUFFIX = re.compile(r"^\(\w{1,3}\)$")
DASHES = {"-", "–", "—"}
YEARISH = re.compile(r"^((19|20)\d{2}|\d{1,2}(st|nd|rd|th)?,?|\d{2}-\d{2}|FY\d{2,4}(-\d{2})?)$", re.I)
HEADER_WORDS = re.compile(
    r"(?i)\b(particulars|note|notes|schedule|as at|as on|year ended|for the (year|period|quarter)|"
    r"march|december|september|june|fy|quarter ended|half year)\b"
)
UNITS_RE = re.compile(
    r"(?i)\(?[^()\n]{0,30}(?:₹|`|rs\.?|inr|rupees)\s*(?:in\s+)?[‘’'`]?"
    r"(?:000s?|thousands?|lakhs?|lacs?|crores?|crs?\b\.?|millions?|mn\b|billions?|bn\b)[^()\n]{0,40}\)?"
)


def is_num(tok):
    return tok in DASHES or bool(NUM.match(tok))


def find_units(*texts):
    for t in texts:
        if not t:
            continue
        m = UNITS_RE.search(t)
        if m:
            return " ".join(m.group(0).split()).strip("() ")
    return ""


def group_rows(words, tol=None):
    if not words:
        return []
    heights = [w[3] - w[1] for w in words]
    tol = tol or max(2.0, 0.45 * median(heights))
    ws = sorted(words, key=lambda w: (w[1] + w[3]) / 2)
    rows, cur, cur_y = [], [], None
    for w in ws:
        yc = (w[1] + w[3]) / 2
        if cur_y is None or abs(yc - cur_y) <= tol:
            cur.append(w)
            cur_y = yc if cur_y is None else (cur_y * (len(cur) - 1) + yc) / len(cur)
        else:
            rows.append(sorted(cur, key=lambda w: w[0]))
            cur, cur_y = [w], yc
    rows.append(sorted(cur, key=lambda w: w[0]))
    return rows


def merge_note_suffixes(row):
    out = []
    for w in row:
        if out and NOTE_SUFFIX.match(w[4]) and is_num(out[-1][4]) and w[0] - out[-1][2] < 8:
            p = out[-1]
            out[-1] = (p[0], p[1], w[2], max(p[3], w[3]), p[4] + " " + w[4])
        else:
            out.append(w)
    return out


def trailing_numeric(row):
    i = len(row)
    while i > 0 and is_num(row[i - 1][4].split(" ")[0]):
        i -= 1
    return i


def cluster(values, tol):
    values = sorted(values)
    groups = []
    for v in values:
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return groups


def row_text(row):
    return " ".join(w[4] for w in row)


TITLE_ROW = re.compile(
    r"(?i)\b(balance sheet|profit and loss|profit & loss|cash flows?|statement of|statement)\b.*"
    r"\b(as at|as on|for the (?:year|period)|year (?:ended|ending)|ending on)\b")


def is_header_row(row):
    txt = row_text(row)
    toks = [w[4] for w in row]
    if TITLE_ROW.search(txt) and not re.search(r"(?i)\b(particulars|note)\b", txt):
        return False
    if any(YEARISH.match(t) and len(t) >= 4 for t in toks):
        return True
    return bool(HEADER_WORDS.search(txt)) and trailing_numeric(row) >= len(row) - 0 or (
        bool(HEADER_WORDS.search(txt)) and not any(is_num(t) and not YEARISH.match(t) for t in toks)
    )


def is_data_row(row):
    k = trailing_numeric(row)
    vals = [w[4] for w in row[k:]]
    return bool(vals) and any(not YEARISH.match(v) or "," in v for v in vals)


def extend_up(words, bbox, max_gap=30):
    """find_tables often starts below the column headers; take contiguous header rows above the region."""
    x0, y0, x1, y1 = bbox
    above = [w for w in words if (w[1] + w[3]) / 2 < y0 - 2 and w[0] >= x0 - 45 and w[2] <= x1 + 45]
    top = y0
    for r in reversed(group_rows(above)):
        if top - max(w[3] for w in r) > max_gap or not is_header_row(merge_note_suffixes(r)):
            break
        top = min((w[1] + w[3]) / 2 for w in r) - 3
    return top


def grid_table(words, bbox=None):
    if bbox:
        x0, y0, x1, y1 = bbox
        y0 = extend_up(words, bbox)
        bbox = (x0, y0, x1, y1)
        words = [w for w in words if w[0] >= x0 - 45 and w[2] <= x1 + 45 and y0 - 2 <= (w[1] + w[3]) / 2 <= y1 + 2]
    rows = [merge_note_suffixes(r) for r in group_rows(words)]
    rows = [r for r in rows if r]
    if len(rows) < 3:
        return None

    first_data = next((i for i, r in enumerate(rows) if is_data_row(r) and not is_header_row(r)), None)
    if first_data is None:
        return None
    header_idx = [i for i in range(first_data) if is_header_row(rows[i])]
    first_hdr = header_idx[0] if header_idx else first_data
    title_rows = rows[:first_hdr]
    header_rows = [rows[i] for i in header_idx]
    body = [r for i, r in enumerate(rows) if i >= first_hdr and i not in header_idx]

    rights = []
    for r in body:
        if is_data_row(r):
            k = trailing_numeric(r)
            rights += [w[2] for w in r[k:]]
    if not rights:
        return None
    n_data = sum(1 for r in body if is_data_row(r))
    groups = [g for g in cluster(rights, 9) if len(g) >= max(2, 0.2 * n_data)]
    if not groups:
        return None
    anchors = [sum(g) / len(g) for g in groups]
    if len(anchors) > 8:
        return None

    bounds = [(anchors[i] + anchors[i + 1]) / 2 for i in range(len(anchors) - 1)]

    def col_of(xc):
        for i, b in enumerate(bounds):
            if xc < b:
                return i
        return len(anchors) - 1

    label_limit = min(
        (w[0] for r in body if is_data_row(r) for w in r[trailing_numeric(r):]), default=1e9
    )
    label_limit = min(label_limit, anchors[0] - 4)

    ncols = len(anchors)
    headers = [[] for _ in range(ncols)]
    label_header = []
    title_extra = []
    for r in header_rows:
        per = [[] for _ in range(ncols)]
        lab = []
        phrases = []
        for w in r:
            if phrases and w[0] - phrases[-1][2] < 7:
                p = phrases[-1]
                phrases[-1] = (p[0], p[1], w[2], p[3], p[4] + " " + w[4])
            else:
                phrases.append(w)
        colw = min([b - a for a, b in zip(anchors, anchors[1:])] or [100])
        for w in phrases:
            xc = (w[0] + w[2]) / 2
            if w[2] <= min(anchors) - 22 and xc < label_limit - 10:
                lab.append(w[4])
            elif len(w[4].split()) >= 4 and (w[2] - w[0]) > 1.6 * colw:
                title_extra.append(w[4])  # a title fragment such as "FOR THE YEAR ENDED 31ST MARCH 2025"
            else:
                parts = w[4].split(" ")
                cols = [col_of(w[0] + (w[2] - w[0]) * (i + 0.5) / len(parts)) for i in range(len(parts))]
                if len(parts) > 1 and len(set(cols)) > 1 and len(set(cols)) == len(parts):
                    for part, c in zip(parts, cols):  # adjacent column headers that were merged into one phrase
                        per[c].append(part)
                else:
                    per[col_of(xc)].append(w[4])
        label_header += lab
        for i in range(ncols):
            if per[i]:
                headers[i].append(" ".join(per[i]))
    col_names = [" ".join(h) or f"Column {i + 1}" for i, h in enumerate(headers)]
    header = [" ".join(label_header) or "Particulars"] + col_names

    out_rows = []
    for r in body:
        label, cells = [], [""] * ncols
        for w in r:
            xc = w[2]
            near = min(range(ncols), key=lambda i: abs(anchors[i] - xc))
            if is_num(w[4].split(" ")[0]) and abs(anchors[near] - xc) <= 12 and w[0] > label_limit - 6:
                cells[near] = (cells[near] + " " + w[4]).strip()
            else:
                label.append(w[4])
        lab = " ".join(label)
        if not lab and not any(cells):
            continue
        if not lab and out_rows and (not any(out_rows[-1][1:]) or only_note(out_rows[-1][1:])):
            prev = out_rows[-1]
            out_rows[-1] = [prev[0]] + [c if c else p for c, p in zip(cells, prev[1:])]
            continue
        out_rows.append([lab] + cells)
    out_rows = merge_wrapped(out_rows)
    titles = [row_text(r) for r in title_rows] + title_extra
    while out_rows and not any(c.strip() for c in out_rows[0][1:]) and UNITS_RE.search(out_rows[0][0]):
        titles.append(out_rows.pop(0)[0])  # units line printed under the column headers
    if len(out_rows) < 2:
        return None
    return {"header": header, "rows": out_rows, "title_rows": titles, "bbox": bbox}


def only_note(cells):
    filled = [c.strip() for c in cells if c.strip()]
    return len(filled) == 1 and bool(re.fullmatch(r"\d{1,2}( \(\w{1,3}\))?", filled[0]))


TAIL_WORDS = {"limited", "ltd", "ltd.", "private", "pvt", "pvt.", "and", "of", "inc", "inc.", "llc", "llp", "plc"}


def merge_wrapped(rows):
    out = []
    for r in rows:
        label, cells = r[0], r[1:]
        has_vals = any(c.strip() for c in cells)
        first = label.split()[0] if label.split() else ""
        lower_start = first[:1].islower() or first.lower() in TAIL_WORDS
        if out and lower_start:
            prev = out[-1]
            prev_vals = any(c.strip() for c in prev[1:])
            prev_value_cols = [c for c in prev[2:] if c.strip()]
            if has_vals and not prev_value_cols:
                merged = [prev[0] + " " + label] + [c if c.strip() else p for c, p in zip(cells, prev[1:])]
                out[-1] = merged
                continue
            if not has_vals and prev_vals:
                out[-1] = [prev[0] + " " + label] + prev[1:]
                continue
        out.append(r)
    return out


def to_markdown(header, rows):
    def esc(c):
        return (c or "").replace("|", "/").replace("\n", " ").strip()

    lines = ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        r = list(r) + [""] * (len(header) - len(r))
        lines.append("| " + " | ".join(esc(c) for c in r[: len(header)]) + " |")
    return "\n".join(lines)


def numeric_share(cells):
    flat = [c.strip() for row in cells for c in row if c and c.strip()]
    if not flat:
        return 0.0
    return sum(1 for c in flat if is_num(c.split(" ")[0].replace("\n", ""))) / len(flat)


def clean_cell(c):
    return " ".join((c or "").split())


def find_table_regions(page, use_layout=True):
    """Table regions found by PyMuPDF plus their raw cells; use_layout=False skips its ML layout model."""
    out = []
    try:
        tabs = page.find_tables() if use_layout else page.find_tables(use_layout=False)
    except Exception:
        return out
    for t in tabs.tables:
        try:
            cells = [[clean_cell(c) for c in row] for row in t.extract()]
        except Exception:
            cells = []
        out.append({"bbox": tuple(t.bbox), "raw": cells})
    return out


def text_table(raw, page_tokens=None):
    """Use find_tables cells for text-heavy tables when they look healthy.
    find_tables sometimes clips characters ("Limi", "te urc"); if page_tokens (the words really on the page)
    is given, reject the table unless almost every cell word is a real page word. The text then stays as plain text."""
    rows = [r for r in raw if any(r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None
    if sum(1 for r in rows if r and r[0]) < 0.6 * len(rows):
        return None
    if any(c.count(" ") > 120 for r in rows for c in r):
        return None
    if page_tokens is not None:
        toks = [t for r in rows for c in r for t in c.split()]
        if toks and sum(1 for t in toks if t in page_tokens) < 0.97 * len(toks):
            return None
    return {"header": rows[0], "rows": rows[1:], "title_rows": []}
