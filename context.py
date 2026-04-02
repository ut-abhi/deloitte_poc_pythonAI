from __future__ import annotations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        return [text]
    step = max(chunk_size - overlap, 1)
    chunks: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if len(piece) >= 80:
            chunks.append(piece)
    return chunks or ([text[:chunk_size]] if text else [])


def prepare_context(
    text: str,
    *,
    char_limit: int,
    rag_query: str,
    top_chunks: int,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    if not text.strip():
        return ""

    chunks = _chunk_text(text, chunk_size, chunk_overlap)
    if not chunks:
        return text[:char_limit].strip()
    if len(chunks) == 1:
        return chunks[0][:char_limit].strip()

    try:
        vectorizer = TfidfVectorizer(max_features=4096, stop_words="english")
        doc_matrix = vectorizer.fit_transform(chunks + [rag_query])
        chunk_vecs = doc_matrix[:-1]
        query_vec = doc_matrix[-1:]
        scores = cosine_similarity(chunk_vecs, query_vec).ravel()
        order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        selected: list[str] = []
        total = 0
        for i in order[: max(top_chunks, 1)]:
            selected.append(chunks[i])
            total += len(chunks[i])
            if total >= char_limit:
                break
        merged = "\n\n".join(selected).strip()
        return merged[:char_limit].strip()
    except Exception:
        return text[:char_limit].strip()
