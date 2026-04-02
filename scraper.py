from __future__ import annotations
import re
from dataclasses import dataclass
import requests
from bs4 import BeautifulSoup


@dataclass
class PageContent:
    url: str
    title: str
    raw_text: str


def _meta_content(soup: BeautifulSoup, prop: str, *, key: str = "property") -> str:
    tag = soup.find("meta", attrs={key: prop})
    if tag and tag.get("content"):
        return str(tag["content"]).strip()
    return ""


def extract_page(url: str, timeout: float = 15.0) -> PageContent | None:
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,image/apng,*/*;q=0.8"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Upgrade-Insecure-Requests": "1",
        }
        response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        if response.encoding is None or response.encoding.lower() == "iso-8859-1":
            response.encoding = response.apparent_encoding or "utf-8"
        if response.status_code != 200:
            print(f"Failed to fetch {url}: HTTP {response.status_code}")
            return None

        soup = BeautifulSoup(response.content, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "template"]):
            tag.decompose()

        title = (
            _meta_content(soup, "og:title")
            or (soup.title.string.strip() if soup.title and soup.title.string else "")
            or ""
        )

        main = None
        if "wikipedia.org" in url:
            main = soup.select_one("#mw-content-text .mw-parser-output") or soup.select_one(
                "#mw-content-text"
            )
            if main:
                for sel in (
                    "#toc",
                    ".toc",
                    ".navbox",
                    ".noprint",
                    ".mw-editsection",
                    "table.metadata",
                    ".catlinks",
                    ".mw-jump-link",
                    ".hatnote",
                    ".shortdescription",
                    "div.side-box",
                    "table.sidebar",
                    ".sidebar",
                ):
                    for el in main.select(sel):
                        el.decompose()
                paras = main.find_all("p", recursive=True)
                chunks = [p.get_text(" ", strip=True) for p in paras if p.get_text(strip=True)]
                text = "\n\n".join(chunks)
            else:
                main = None
        if main is None or "wikipedia.org" not in url:
            if main is None:
                main = soup.find("main") or soup.find("article") or soup.find("body")
            if main:
                text = main.get_text(separator="\n", strip=True)
            else:
                text = soup.get_text(separator="\n", strip=True)

        text = re.sub(r"\n{3,}", "\n\n", text)
        return PageContent(url=url, title=title, raw_text=text.strip())
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return None
