"""Config helpers + shared scrape → LLM pipeline (CLI + web)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PIPELINE_VERSION = "1.2.0"


def project_root() -> Path:
    return Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"urls": data}
    return data


def _read_groq_key_file(root: Path, relative_path: str) -> str:
    rel = (relative_path or "").strip().replace("\\", "/")
    if not rel or rel.startswith("..") or "/../" in rel:
        return ""
    key_path = (root / rel).resolve()
    try:
        key_path.relative_to(root.resolve())
    except ValueError:
        print(f"Invalid groq_api_key_file: {relative_path}", file=sys.stderr)
        return ""
    if not key_path.is_file():
        return ""
    for line in key_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return ""


def resolve_groq_key_from_config(cfg: dict, root: Path) -> str:
    path_rel = (cfg.get("groq_api_key_file") or "").strip()
    if path_rel:
        return _read_groq_key_file(root, path_rel)
    return str(cfg.get("groq_api_key") or "").strip()


def run_pipeline(urls: list[str], *, config: dict | None = None, root: Path | None = None) -> dict:
    root = root or project_root()
    cfg_path = root / "config.json"
    base = load_config(cfg_path) if cfg_path.is_file() else {}
    cfg = {**base, **(config or {})}
    cfg["urls"] = urls

    char_limit = int(cfg.get("context_char_limit", 2000))
    rag_query = str(cfg.get("rag_query", "main topics highlights"))
    rag_top = int(cfg.get("rag_top_chunks", 5))
    chunk_size = int(cfg.get("chunk_size", 600))
    chunk_overlap = int(cfg.get("chunk_overlap", 120))
    groq_model = str(cfg.get("groq_model", "llama-3.3-70b-versatile"))
    groq_key = resolve_groq_key_from_config(cfg, root)

    from cleaning import clean_text
    from context import prepare_context
    from insights import generate_insights
    from scraper import extract_page

    results: list[dict] = []
    for url in urls:
        url = (url or "").strip()
        if not url:
            continue
        page = extract_page(url)
        if not page or not page.raw_text.strip():
            results.append({"url": url, "ok": False, "error": "Could not fetch or extract page text."})
            continue

        cleaned = clean_text(page.raw_text)
        if not cleaned:
            results.append({"url": url, "ok": False, "error": "No usable text after cleaning."})
            continue

        context = prepare_context(
            cleaned,
            char_limit=char_limit,
            rag_query=rag_query,
            top_chunks=rag_top,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        summary, bullets = generate_insights(
            context,
            page_title=page.title,
            source_url=page.url,
            model=groq_model,
            groq_api_key=groq_key,
        )
        results.append(
            {
                "url": page.url,
                "ok": True,
                "title": page.title or "",
                "summary": summary,
                "bullets": bullets[:5],
                "word_count": len(summary.split()),
                "error": None,
            }
        )

    ok_n = sum(1 for r in results if r.get("ok"))
    return {
        "pipeline_version": PIPELINE_VERSION,
        "groq_model": groq_model,
        "stats": {"total": len(results), "succeeded": ok_n, "failed": len(results) - ok_n},
        "results": results,
    }
