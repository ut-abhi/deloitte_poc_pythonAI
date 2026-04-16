from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from pipeline import PIPELINE_VERSION, load_config, project_root, resolve_groq_key_from_config, run_pipeline


def format_report(url: str, summary: str, bullets: list[str], *, title: str = "") -> str:
    wc = len(summary.split())
    lines: list[str] = [f"Website: {url}"]
    if title.strip():
        lines.append(f"Page title: {title}")
    lines.extend(["", f"Summary (~{wc} words):", summary, "", "Key Points:"])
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
            f"| Generated | {stamp} |",
            f"| Pipeline | v{PIPELINE_VERSION} |",
            f"| Model | Groq `{llm_model}` |",
            f"| URLs | {urls_total} | OK {ok} | Failed {failed} |",
            "",
            "---",
            "",
        ]
    )
    md = header + "\n\n---\n\n".join(sections) + "\n"
    latest = out_dir / "latest_report.md"
    latest.write_text(md, encoding="utf-8")
    (out_dir / f"report_{ts}.md").write_text(md, encoding="utf-8")
    (out_dir / "latest_run.json").write_text(
        json.dumps(
            {
                "pipeline_version": PIPELINE_VERSION,
                "generated_utc": stamp,
                "groq_model": llm_model,
                "succeeded": ok,
                "failed": failed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return latest


def _results_to_sections(results: list[dict]) -> list[str]:
    out: list[str] = []
    for r in results:
        if r.get("ok"):
            out.append(
                format_report(r["url"], r["summary"], r["bullets"], title=r.get("title") or "")
            )
        else:
            out.append(f"## Skipped\n\n{r['url']}\n\n{r.get('error', '')}")
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

    root = project_root()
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
    groq_model = str(cfg.get("groq_model", "llama-3.3-70b-versatile"))
    groq_key = resolve_groq_key_from_config(cfg, root)

    print(f"Web intelligence agent v{PIPELINE_VERSION}")
    print("URLs:", urls)
    print(f"Groq: {groq_model}")
    if (os.environ.get("GROQ_API_KEY") or "").strip():
        print("Key: env GROQ_API_KEY")
    elif groq_key:
        print("Key: file or config")
    else:
        print("Key: not set (extractive fallback)")
    if write_reports:
        print("Reports:", root / "output")
    print()

    out = run_pipeline(urls, config=cfg, root=root)
    stats = out["stats"]

    for r in out["results"]:
        print("=" * 50, r["url"], "=" * 50)
        if r.get("ok"):
            print(format_report(r["url"], r["summary"], r["bullets"], title=r.get("title") or ""), "\n")
        else:
            print(r.get("error"), "\n")

    print(f"Done — {stats['succeeded']} ok, {stats['failed']} failed")

    if write_reports and out["results"]:
        latest = _write_artifacts(
            root,
            cfg=cfg,
            llm_model=groq_model,
            char_limit=char_limit,
            sections=_results_to_sections(out["results"]),
            ok=stats["succeeded"],
            failed=stats["failed"],
            urls_total=stats["total"],
        )
        print("Written:", latest)

    return 0 if stats["succeeded"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
