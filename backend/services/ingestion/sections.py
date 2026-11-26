import re

STATEMENT_RE = re.compile(
    r"(?i)^(?:(standalone|consolidated)\s+)?"
    r"(balance sheet|statement of profit (?:and|&) loss|profit and loss account|"
    r"statement of cash flows?|cash flow statement|statement of changes in equity|"
    r"revenue account|schedules? (?:to|forming)|notes? (?:to|forming)|"
    r"independent auditor.?s? report|directors.? report|board.?s report|"
    r"management discussion and analysis|corporate governance report|business responsibility)"
)
SCOPE_RE = re.compile(r"(?i)\b(standalone|consolidated)\b")


def despace_line(text):
    """'S TA N D A L O N E' style text: collapse when most tokens are 1-2 letters."""
    toks = text.split()
    if len(toks) >= 5 and sum(1 for t in toks if len(t) <= 2) >= 0.7 * len(toks):
        return None
    return text


def body_font_size(sizes):
    return sizes.most_common(1)[0][0] if sizes else 10.0


def classify_heading(text, size, bold, body):
    t = " ".join(text.split())
    if not t or len(t) > 140:
        return None
    if re.fullmatch(r"[\d\W]+", t):
        return None
    words = len(t.split())
    if STATEMENT_RE.match(t.replace("  ", " ")) and words <= 14:
        return "major"
    if size >= body * 1.5 and words <= 16:
        return "major"
    if size >= body * 1.15 and words <= 16:
        return "minor"
    return None


def scope_of(text, default="none"):
    m = SCOPE_RE.search(text or "")
    return m.group(1).lower() if m else default


class SectionTracker:
    def __init__(self):
        self.major = ""
        self.minor = ""
        self.scope = "none"

    def feed(self, text, level):
        t = " ".join(text.split())
        if level == "major":
            self.major, self.minor = t, ""
            s = scope_of(t, "")
            if s:
                self.scope = s
            elif STATEMENT_RE.match(t) is None:
                self.scope = self.scope
        elif level == "minor":
            self.minor = t

    @property
    def path(self):
        return [p for p in (self.major, self.minor) if p]

    @property
    def label(self):
        return " > ".join(self.path) or "(front matter)"
