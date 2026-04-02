from __future__ import annotations
import re
import unicodedata


_WS = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_NOISE_LINE = re.compile(
    r"^(subscribe|sign in|log in|cookie|privacy policy|terms of|©|in brief)$",
    re.IGNORECASE,
)
_TIME_AGO_ONLY = re.compile(r"^\d+\s*(hrs?|hours?|mins?)\s+ago$", re.IGNORECASE)
_AUTHOR_LINE = re.compile(r"^[A-Z][a-zA-Z'-]+\s+[A-Z][a-zA-Z'-]+$")
_SECTION_LABEL = re.compile(
    r"^(venture|social|apps|world|europe|business|in brief|top headlines|live|latest|us|uk|asia|tech)$",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    lines = []

    for line in normalized.splitlines():
        line = _WS.sub(" ", line).strip()
        line = line.replace("\ufffd", "'")
        if not line or _NOISE_LINE.match(line):
            continue
        if _TIME_AGO_ONLY.match(line) or _AUTHOR_LINE.match(line) or _SECTION_LABEL.match(line):
            continue
        if len(line) < 4:
            continue
        lines.append(line)

    cleaned_lines: list[str] = []

    for line in lines:
        line = re.sub(r"\[\s*\d+\s*\]", " ", line)
        line = re.sub(r"\[\s*[a-z]\s*\]", " ", line, flags=re.IGNORECASE)
        line = _WS.sub(" ", line).strip()
        if line:
            cleaned_lines.append(line)
            
    joined = "\n".join(cleaned_lines)
    return _BLANK_LINES.sub("\n\n", joined).strip()
