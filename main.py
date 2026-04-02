from __future__ import annotations
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
PIPELINE_VERSION = "1.1.0"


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
        print(f"Invalid groq_api_key_file (must be under project root): {relative_path}", file=sys.stderr)
        return ""
    if not key_path.is_file():
        print(f"Groq key file not found: {key_path}", file=sys.stderr)
        return ""
    text = key_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return ""


def resolve_groq_key_from_config(cfg: dict, root: Path) -> str:
    path_rel = (cfg.get("groq_api_key_file") or "").strip()
    if path_rel:
        return _read_groq_key_file(root, path_rel)
    return str(cfg.get("groq_api_key") or "").strip()


def format_report(url: str, summary: str, bullets: list[str], *, title: str = "") -> str:
    wc = len(summary.split())
    lines: list[str] = [f"Website: {url}"]
    if title.strip():
        lines.append(f"Page title: {title}")
    lines.extend(
        [
            "",
            f"Summary (~{wc} words):",
            summary,
            "",
            "Key Points:",
        ]
    )
    for b in bullets[:5]:
        lines.append(f"• {b}")
    return "\n".join(lines)


def _write_artifacts(
    root: Path,
    *,
    cfg: dict,
    llm_model: str,
    char_limit: int,
    sections: list[str],
    ok: int,
    failed: int,
    urls_total: int,
) -> Path:
    out_dir = root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    header = "\n".join(
        [
            "# Web intelligence agent — run report",
            "",
            f"| Field | Value |",
            f"| --- | --- |",
            f"| Generated | {stamp} |",
            f"| Pipeline | v{PIPELINE_VERSION} |",
            f"| LLM | Groq (`{llm_model}`) |",
            f"| Context strategy | TF–IDF chunk retrieval (cap {char_limit} chars) |",
            f"| URLs configured | {urls_total} |",
            f"| Processed OK | {ok} |",
            f"| Failed / skipped | {failed} |",
            "",
            "---",
            "",
        ]
    )
    body = "\n\n---\n\n".join(sections)
    md = header + body + "\n"

    latest = out_dir / "latest_report.md"
    latest.write_text(md, encoding="utf-8")
    stamped = out_dir / f"report_{ts}.md"
    stamped.write_text(md, encoding="utf-8")

    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "generated_utc": stamp,
        "llm": "groq",
        "groq_model": llm_model,
        "context_char_limit": char_limit,
        "urls_total": urls_total,
        "succeeded": ok,
        "failed": failed,
        "config_snapshot": {
            "urls": cfg.get("urls"),
            "context_char_limit": cfg.get("context_char_limit"),
        },
    }
    (out_dir / "latest_run.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return latest


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

    root = Path(__file__).resolve().parent
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        print(f"Missing {cfg_path}", file=sys.stderr)
        return 1

    cfg = load_config(cfg_path)
    urls = cfg.get("urls") or []
    if not urls:
        print("No URLs in config.", file=sys.stderr)
        return 1

    write_reports = bool(cfg.get("write_reports", True))

    char_limit = int(cfg.get("context_char_limit", 2000))
    rag_query = str(cfg.get("rag_query", "main topics highlights"))
    rag_top = int(cfg.get("rag_top_chunks", 5))
    chunk_size = int(cfg.get("chunk_size", 600))
    chunk_overlap = int(cfg.get("chunk_overlap", 120))
    groq_model = str(cfg.get("groq_model", "llama-3.3-70b-versatile"))
    groq_key_from_config = resolve_groq_key_from_config(cfg, root)

    from cleaning import clean_text
    from context import prepare_context
    from insights import generate_insights
    from scraper import extract_page

    print(f"Web intelligence agent v{PIPELINE_VERSION}")
    print("Loaded URLs:", urls)
    print(f"Context: TF–IDF chunks → up to {char_limit} chars for LLM")
    print(f"LLM: Groq ({groq_model})")
    if (os.environ.get("GROQ_API_KEY") or "").strip():
        print("Groq key: from environment variable GROQ_API_KEY")
    elif groq_key_from_config:
        fp = (cfg.get("groq_api_key_file") or "").strip()
        if fp:
            print(f"Groq key: from file {fp}")
        else:
            print("Groq key: from config (inline groq_api_key — prefer groq_api_key_file)")
    else:
        print("Groq key: not set (extractive fallback unless you set env or secrets file)")
    if write_reports:
        print(f"Reports: {root / 'output'}")
    print()

    report_sections: list[str] = []
    ok = 0
    failed = 0

    for url in urls:
        print("=" * 60)
        print(f"Processing: {url}")
        print("=" * 60)

        page = extract_page(url)
        if not page or not page.raw_text.strip():
            print("Failed to extract content\n")
            failed += 1
            if write_reports:
                report_sections.append(f"## Skipped\n\n**URL:** {url}\n\n**Reason:** Could not fetch or extract page text.")
            continue

        cleaned = clean_text(page.raw_text)
        if not cleaned:
            print("No text after cleaning\n")
            failed += 1
            if write_reports:
                report_sections.append(
                    f"## Skipped\n\n**URL:** {url}\n\n**Reason:** No usable text after cleaning."
                )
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
            groq_api_key=groq_key_from_config,
        )

        ok += 1
        print()
        print(format_report(url, summary, bullets, title=page.title))
        print()

        if write_reports:
            report_sections.append(format_report(url, summary, bullets, title=page.title))

    print("=" * 60)
    print(
        f"Run complete — sources: {len(urls)} | insights generated: {ok} | skipped: {failed}"
    )
    print("=" * 60)

    if write_reports and report_sections:
        latest = _write_artifacts(
            root,
            cfg=cfg,
            llm_model=groq_model,
            char_limit=char_limit,
            sections=report_sections,
            ok=ok,
            failed=failed,
            urls_total=len(urls),
        )
        print(f"Written: {latest}")
        print(f"Written: {latest.parent / 'latest_run.json'}")

    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
