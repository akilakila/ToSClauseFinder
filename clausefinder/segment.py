"""Turn a policy document (HTML or plain text) into paragraph-level passages."""
import re
from bs4 import BeautifulSoup

BLOCK_TAGS = ["p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "div", "section",
              "tr", "br", "dd", "dt", "blockquote", "article", "td"]

MIN_WORDS = 25    # merge fragments shorter than this into the next block
MAX_WORDS = 200   # split blocks longer than this on sentence boundaries

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\"'])")
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, collapse everything that is not a word character. Used for quote alignment."""
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def _blocks(raw: str) -> list[str]:
    if "<" in raw and ">" in raw:
        soup = BeautifulSoup(raw, "lxml")
        for t in soup(["script", "style"]):
            t.decompose()
        for t in soup.find_all(BLOCK_TAGS):
            t.insert_before("\n\n")
            t.insert_after("\n\n")
        text = soup.get_text()
    else:
        text = raw
    parts = re.split(r"\n\s*\n|\n(?=\s*[A-Z0-9][\w.)]*\s)", text)
    return [_WS.sub(" ", p).strip() for p in parts if p and p.strip()]


def _split_long(block: str) -> list[str]:
    words = block.split()
    if len(words) <= MAX_WORDS:
        return [block]
    out, cur = [], []
    for sent in _SENT_SPLIT.split(block):
        n = len(sent.split())
        if cur and sum(len(s.split()) for s in cur) + n > MAX_WORDS:
            out.append(" ".join(cur))
            cur = []
        cur.append(sent)
    if cur:
        out.append(" ".join(cur))
    # a single sentence above MAX_WORDS: hard-split on words
    final = []
    for chunk in out:
        w = chunk.split()
        for i in range(0, len(w), MAX_WORDS):
            final.append(" ".join(w[i:i + MAX_WORDS]))
    return final


def segment(raw: str) -> list[str]:
    """Return passages: blocks merged up to MIN_WORDS, long blocks split near MAX_WORDS."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    merged, buf = [], ""
    for b in _blocks(raw):
        buf = f"{buf} {b}".strip() if buf else b
        if len(buf.split()) >= MIN_WORDS:
            merged.append(buf)
            buf = ""
    if buf:
        if merged and len(buf.split()) < MIN_WORDS:
            merged[-1] = f"{merged[-1]} {buf}"
        else:
            merged.append(buf)
    passages = []
    for m in merged:
        passages.extend(_split_long(m))
    return passages
