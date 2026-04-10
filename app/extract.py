from __future__ import annotations

import re
from typing import Optional

from bs4 import BeautifulSoup

from app.schema import ProductSchema


def _first_non_empty(*vals: Optional[str]) -> Optional[str]:
    for v in vals:
        if v:
            v2 = v.strip()
            if v2:
                return v2
    return None


def _cleanup_text(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[，,]{2,}", "，", s)
    s = re.sub(r"[。\.]{2,}", "。", s)
    return s.strip()


def _pick_meta_description(soup: BeautifulSoup) -> Optional[str]:
    for sel in (
        'meta[name="description"]',
        'meta[property="og:description"]',
        'meta[name="Description"]',
    ):
        t = soup.select_one(sel)
        if t and t.get("content"):
            v = t["content"].strip()
            if v:
                return v
    return None


def _extract_main_text(soup: BeautifulSoup) -> str:
    for tag in soup.select("script,style,noscript,svg,canvas,header,footer,nav,aside,form"):
        tag.decompose()
    main = soup.select_one("main") or soup.select_one("article")
    root = main if main else soup.body if soup.body else soup
    text = root.get_text("\n", strip=True)
    return _cleanup_text(text)


def _summarize(text: str, max_chars: int = 420) -> Optional[str]:
    t = _cleanup_text(text)
    if not t:
        return None
    t = re.sub(r"\s+", " ", t)
    if len(t) <= max_chars:
        return t
    return t[:max_chars].rstrip() + "..."


def extract_from_html(html: str, url: str) -> ProductSchema:
    soup = BeautifulSoup(html, "lxml")

    title = None
    og_title = soup.select_one('meta[property="og:title"]')
    if og_title and og_title.get("content"):
        title = og_title["content"]

    h1 = soup.select_one("h1")
    title_tag = soup.select_one("title")
    title = _first_non_empty(title, h1.get_text(" ", strip=True) if h1 else None, title_tag.get_text(" ", strip=True) if title_tag else None)

    text = _extract_main_text(soup)
    meta_desc = _pick_meta_description(soup)
    description = _first_non_empty(meta_desc, _summarize(text))

    # Try to locate a Taobao itemId-like token
    external_id = None
    m = re.search(r"(?:id|itemId)=(\d{6,})", url)
    if m:
        external_id = m.group(1)
    if not external_id:
        m2 = re.search(r'"itemId"\s*:\s*"(\d{6,})"', html)
        if m2:
            external_id = m2.group(1)

    # Price extraction is tricky on Taobao (often dynamic). MVP: best-effort regex.
    price = None
    m3 = re.search(r'"price"\s*:\s*"(\d+(?:\.\d+)?)"', html)
    if m3:
        try:
            price = float(m3.group(1))
        except ValueError:
            price = None

    ps = ProductSchema(
        external_id=external_id,
        title=title,
        price=price,
        currency="CNY",
        description=description,
        specs={},
        page_text=text[:20000],  # keep it bounded for DB
        meta={"source_url": url},
    )
    return ps

