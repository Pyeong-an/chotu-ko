"""Korean punctuation-aware IDs, preserving all original phone positions."""
import re
import frontend

QUESTION, COMMA, EXCLAMATION = range(len(frontend.VOCAB), len(frontend.VOCAB) + 3)
VOCAB = frontend.VOCAB + ["<question>", "<comma>", "<exclamation>"]
_BOUNDARY = re.compile(r"[,.!?…:;\s]+")


def encode(text: str) -> list[int]:
    """Relabel existing pauses only. Decimal points are normalized first."""
    ids = frontend.encode(text)
    normalized = frontend.normalize(text)
    pauses = iter(i for i in range(1, len(ids)) if ids[i] == frontend.SIL)
    for m in _BOUNDARY.finditer(normalized):
        marks = m[0]
        if not m.start() or marks.isspace():
            continue
        idx = next(pauses)
        if "?" in marks:
            ids[idx] = QUESTION
        elif "!" in marks:
            ids[idx] = EXCLAMATION
        elif any(c in marks for c in ",:;") and "." not in marks:
            ids[idx] = COMMA
    return ids
