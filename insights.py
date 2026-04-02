from __future__ import annotations

import os
import re
from collections import Counter

from openai import APIConnectionError, APIError, APITimeoutError, AuthenticationError, OpenAI, RateLimitError

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_SUMMARY_RE = re.compile(r"SUMMARY:\s*(.+?)(?=KEY_POINTS:|$)", re.DOTALL | re.IGNORECASE)
_POINTS_RE = re.compile(r"KEY_POINTS:\s*(.+)$", re.DOTALL | re.IGNORECASE)
_BULLET_LINE = re.compile(r"^\s*[-*•]\s*(.+)$", re.MULTILINE)

_STOP = frozenset(
    "a an the and or but if in on at to for of with by from as is was are were be been being "
    "it this that these those i you he she we they what which who whom can could should would "
    "will may might must have has had do does did not no nor so than too very just more most "
    "other some such only own same then here there when where why how all both each few most "
    "any into through during before after above below between under again further once".split()
)


def _analysis_prompt(page_title: str, source_url: str, context: str) -> tuple[str, str]:
    system = (
        "You analyze web page text and write clear, factual English. "
        "Do not invent facts not supported by the text."
    )
    user = f"""Source URL: {source_url}
Page title (if any): {page_title}

Below is extracted text from the page. Produce:
1) A concise summary of approximately 100 words (aim for 90–110 words).
2) Exactly five bullet points capturing the most important information.

Respond in exactly this format (use the labels SUMMARY: and KEY_POINTS:):

SUMMARY:
[your summary here, single paragraph]

KEY_POINTS:
- point one
- point two
- point three
- point four
- point five

--- PAGE TEXT ---
{context}
"""
    return system, user


def _word_count(s: str) -> int:
    return len(re.findall(r"[A-Za-z]{2,}", s))


def _is_noise_sentence(s: str) -> bool:
    t = s.strip()
    if _word_count(t) < 8:
        return True
    if re.search(r"\b\d+\s*(hours?|hrs?|mins?)\s+ago\b", t, re.IGNORECASE):
        return True
    if re.match(r"^(live|in brief|social|venture|world|europe|business|apps)\s*$", t, re.IGNORECASE):
        return True
    if len(t) < 45 and t.count(" ") < 5:
        return True
    return False


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if len(p) > 25 and not _is_noise_sentence(p):
            out.append(p)
    return out


def _paragraph_candidates(context: str) -> list[str]:
    out: list[str] = []
    for block in context.split("\n\n"):
        b = block.strip().replace("\n", " ")
        if _word_count(b) >= 10 and len(b) >= 40 and not _is_noise_sentence(b):
            out.append(b)
    return out


def _extractive_fallback(context: str) -> tuple[str, list[str]]:
    sentences = _split_sentences(context)
    if len(sentences) < 4:
        seen = set(sentences)
        for p in _paragraph_candidates(context):
            if p not in seen:
                seen.add(p)
                sentences.append(p)
    if not sentences:
        snippet = context[:600].strip()
        return snippet, [snippet[:120] + "…" if len(snippet) > 120 else snippet] * 5

    words = re.findall(r"[A-Za-z]{3,}", context.lower())
    freq = Counter(w for w in words if w not in _STOP)
    if not freq:
        freq = Counter(words)


    def score(s: str) -> float:
        toks = re.findall(r"[A-Za-z]{3,}", s.lower())
        if not toks:
            return 0.0
        return sum(freq.get(t, 0) for t in toks) / len(toks)

    ranked = sorted(sentences, key=score, reverse=True)
    seen: set[str] = set()
    bullets: list[str] = []

    for s in ranked:
        short = s[:220] + "…" if len(s) > 220 else s
        if short not in seen:
            seen.add(short)
            bullets.append(short)
        if len(bullets) >= 5:
            break
        
    for s in sentences:
        if len(bullets) >= 5:
            break
        short = s[:220] + "…" if len(s) > 220 else s
        if short not in seen:
            seen.add(short)
            bullets.append(short)
    if len(bullets) < 5:
        step = max(len(context) // 6, 80)
        for start in range(0, min(len(context), step * 6), step):
            if len(bullets) >= 5:
                break
            snippet = context[start : start + 160].strip().replace("\n", " ")
            if len(snippet) < 30:
                continue
            if snippet in seen:
                continue
            seen.add(snippet)
            bullets.append(snippet + ("…" if len(snippet) >= 160 else ""))
    while len(bullets) < 5:
        bullets.append("Further detail is available on the source page.")

    summary_parts: list[str] = []
    word_count = 0
    for s in sentences:
        w = len(s.split())
        if word_count + w > 100 and summary_parts:
            break
        summary_parts.append(s)
        word_count += w
        if word_count >= 85:
            break
    summary = " ".join(summary_parts).strip()
    words = summary.split()
    if len(words) > 110:
        summary = " ".join(words[:100]).rstrip(",;:") + "."
    return summary, bullets[:5]


def _parse_llm_response(raw: str) -> tuple[str, list[str]]:
    sm = _SUMMARY_RE.search(raw)
    pm = _POINTS_RE.search(raw)
    summary = (sm.group(1).strip() if sm else raw.strip())
    bullets: list[str] = []
    if pm:
        block = pm.group(1)
        for line in block.splitlines():
            m = _BULLET_LINE.match(line)
            if m:
                bullets.append(m.group(1).strip())
    if len(bullets) < 5:
        for line in raw.splitlines():
            m = _BULLET_LINE.match(line)
            if m and m.group(1).strip() not in bullets:
                bullets.append(m.group(1).strip())
            if len(bullets) >= 5:
                break
    while len(bullets) < 5:
        bullets.append("—")
    return summary, bullets[:5]


def generate_insights(
    context: str,
    *,
    page_title: str,
    source_url: str,
    model: str = "llama-3.3-70b-versatile",
    groq_api_key: str = "",
) -> tuple[str, list[str]]:
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip() or (groq_api_key or "").strip()
    system, user = _analysis_prompt(page_title, source_url, context)

    if not api_key:
        print(
            "No Groq API key (set env GROQ_API_KEY or groq_api_key in config.json); "
            "using extractive NLP fallback for summary and bullets."
        )
        return _extractive_fallback(context)

    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
    except RateLimitError as e:
        print("Groq rate limit or quota hit. Using extractive NLP fallback.")
        if str(e).strip():
            print(f"Details: {e}")
        return _extractive_fallback(context)
    except (AuthenticationError, APITimeoutError, APIConnectionError) as e:
        print(f"Groq request failed ({type(e).__name__}). Using extractive NLP fallback.")
        if str(e).strip():
            print(f"Details: {e}")
        return _extractive_fallback(context)
    except APIError as e:
        print(f"Groq API error ({type(e).__name__}). Using extractive NLP fallback.")
        if str(e).strip():
            print(f"Details: {e}")
        return _extractive_fallback(context)

    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        return _extractive_fallback(context)
    return _parse_llm_response(raw)
