from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote_plus
from urllib.parse import urlparse

from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str((BASE_DIR / ".playwright").resolve()))

from playwright.sync_api import sync_playwright


def _base_domain(host: str) -> str:
    h = (host or "").split(":")[0].strip().lower()
    parts = [p for p in h.split(".") if p]
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return h


def _apply_cookie_header(context, url: str, cookie_header: str) -> None:
    host = urlparse(url).netloc.lower()
    base = _base_domain(host)
    domain = f".{base}" if base else host

    cookies = []
    for part in cookie_header.split(";"):
        s = part.strip()
        if not s or "=" not in s:
            continue
        name, value = s.split("=", 1)
        name = name.strip()
        value = value.strip()
        if not name:
            continue
        cookies.append({"name": name, "value": value, "domain": domain, "path": "/"})

    if cookies:
        try:
            context.add_cookies(cookies)
        except Exception:
            pass

    headers = {
        "cookie": cookie_header,
        "referer": url,
        "accept-language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    context.set_extra_http_headers(headers)


@dataclass
class FetchConfig:
    storage_state_path: Optional[str] = None
    cookie_header: Optional[str] = None
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
    timeout_ms: int = 45000
    headless: bool = True


def _load_storage_state(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"storage_state not found: {path}")
    return json.loads(p.read_text(encoding="utf-8"))


def fetch_html(url: str, cfg: FetchConfig) -> str:
    """
    Fetch fully rendered HTML with Playwright (Chromium).
    Some sites may require login; pass storage_state or cookie_header.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=cfg.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-features=IsolateOrigins,site-per-process",
            ],
        )

        context_kwargs = {
            "user_agent": cfg.user_agent,
            "locale": "zh-CN",
            "timezone_id": "Asia/Shanghai",
            "viewport": {"width": 1365, "height": 768},
        }
        if cfg.storage_state_path:
            context_kwargs["storage_state"] = _load_storage_state(cfg.storage_state_path)

        context = browser.new_context(**context_kwargs)
        if cfg.cookie_header:
            _apply_cookie_header(context, url, cfg.cookie_header)

        page = context.new_page()
        page.add_init_script(
            """
Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
Object.defineProperty(navigator, 'languages', { get: () => ['zh-CN','zh','en'] });
Object.defineProperty(navigator, 'platform', { get: () => 'Win32' });
"""
        )
        page.set_default_timeout(cfg.timeout_ms)
        page.goto(url, wait_until="domcontentloaded")
        try:
            page.wait_for_load_state("networkidle", timeout=min(12000, cfg.timeout_ms))
        except Exception:
            pass
        page.wait_for_timeout(2500)
        title = ""
        try:
            title = page.title()
        except Exception:
            title = ""
        current_url = ""
        try:
            current_url = page.url
        except Exception:
            current_url = url
        current_host = urlparse(current_url).netloc.lower()

        html = page.content()
        if (
            ("Turnstile" in title)
            or ("cf-turnstile" in html)
            or ("Just a moment" in title)
            or ("Checking your browser" in html)
            or ("cloudflare" in html.lower())
        ):
            raise ValueError("cloudflare_turnstile")
        if "jd.com" in urlparse(url).netloc.lower():
            if "passport.jd.com" in current_host or "欢迎登录" in title:
                raise ValueError("jd_login_required")
            if ("京东验证" in title) or ("验证" in title) or ("验证码" in html) or ("安全验证" in html):
                raise ValueError("jd_antibot_challenge")
        if "amazon" in urlparse(url).netloc.lower():
            if (
                ("Robot Check" in title)
                or ("Sorry! Something went wrong!" in title)
                or ("captchacharacters" in html)
                or ("下のボタンをクリックしてショッピングを続けてください" in html)
                or ("请输入您在图片中看到的字符" in html)
                or ("Sorry, we just need to make sure you're not a robot" in html)
                or ("To discuss automated access to Amazon data" in html)
            ):
                raise ValueError("amazon_antibot_challenge")

        context.close()
        browser.close()
        return html


def _extract_jd_fields(page) -> Dict[str, Any]:
    js = """
() => {
  const pick = (sels) => {
    for (const sel of sels) {
      const el = document.querySelector(sel);
      if (!el) continue;
      const tag = (el.tagName || '').toLowerCase();
      if (tag === 'meta') {
        const c = (el.getAttribute('content') || '').replace(/\\s+/g, ' ').trim();
        if (c) return c;
      }
      const t = (el.textContent || '').replace(/\\s+/g, ' ').trim();
      if (t) return t;
    }
    return '';
  };

  const rawDocTitle = (document.title || '').replace(/\\s+/g,' ').trim();
  let docTitle = rawDocTitle;
  if (docTitle.includes('-')) docTitle = docTitle.split('-')[0].trim();
  const titleCand = pick(['meta[property=\"og:title\"]', '.itemInfo-wrap .sku-name', '#name .sku-name', '.product-intro .sku-name']);
  const title = titleCand || docTitle;

  const brand = pick([
    '#parameter-brand a',
    '.p-parameter-brand a',
    'a[href*=\"brand\"]',
    'meta[name=\"keywords\"]',
  ]);

  const slogan = pick(['#p-ad', '.p-ad', '.slogans', '.p-tag']);

  const bullets = [];
  const liSels = [
    '.p-parameter-list li',
    '#parameter2 li',
    '.parameter2 li',
    '.goods-intro li',
  ];
  for (const sel of liSels) {
    document.querySelectorAll(sel).forEach((li) => {
      const t = (li.textContent || '').replace(/\\s+/g,' ').trim();
      if (t && t.length <= 80 && bullets.length < 10) bullets.push(t);
    });
    if (bullets.length) break;
  }

  const price = pick(['.p-price .price', '#jd-price', '#priceblock_ourprice', '.summary-price .p-price']);
  return { title, brand, slogan, bullets, price };
}
"""
    try:
        v = page.evaluate(js)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _extract_amazon_fields(page) -> Dict[str, Any]:
    js = """
() => {
  const norm = (s) => (s || '').replace(/\\s+/g,' ').trim();
  const pickText = (sels) => {
    for (const sel of sels) {
      const el = document.querySelector(sel);
      if (!el) continue;
      const t = norm(el.textContent);
      if (t) return t;
    }
    return '';
  };
  const pickAttr = (sel, attr) => {
    const el = document.querySelector(sel);
    if (!el) return '';
    const v = el.getAttribute(attr);
    return norm(v);
  };

  const title = pickText(['#productTitle', '#title span', 'h1#title', 'h1']);
  let brand = pickText(['#bylineInfo', '#bylineInfo_feature_div', 'a#bylineInfo', 'a#sellerProfileTriggerId']);
  if (brand.startsWith('Visit the ')) brand = brand.replace('Visit the ', '').replace(' Store', '').trim();
  if (brand.startsWith('Brand:')) brand = brand.replace('Brand:', '').trim();

  const bullets = [];
  document.querySelectorAll('#feature-bullets li span.a-list-item').forEach((el) => {
    const t = norm(el.textContent);
    if (t && t.length <= 200 && bullets.length < 10) bullets.push(t);
  });

  let price = pickText([
    '#corePrice_feature_div span.a-offscreen',
    '#priceblock_ourprice',
    '#priceblock_dealprice',
    '#price_inside_buybox',
    'span.a-price span.a-offscreen',
  ]);

  let desc = pickAttr('meta[name=\"description\"]', 'content');
  if (!desc) desc = pickAttr('meta[property=\"og:description\"]', 'content');
  return { title, brand, bullets, price, description: desc };
}
"""
    try:
        v = page.evaluate(js)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _extract_amazon_specs(page) -> Dict[str, str]:
    js = """
() => {
  const norm = (s) => (s || '').replace(/\\s+/g,' ').trim();
  const out = {};
  const add = (k,v) => {
    const kk = norm(k);
    const vv = norm(v);
    if (!kk || !vv) return;
    if (!(kk in out)) out[kk] = vv;
  };

  const parseTable = (sel) => {
    document.querySelectorAll(sel + ' tr').forEach((tr) => {
      const th = tr.querySelector('th');
      const td = tr.querySelector('td');
      if (th && td) add(th.textContent, td.textContent);
    });
  };

  const parseDl = (sel) => {
    document.querySelectorAll(sel + ' dt').forEach((dt) => {
      const dd = dt.nextElementSibling;
      if (dd && dd.tagName && dd.tagName.toLowerCase() === 'dd') add(dt.textContent, dd.textContent);
    });
  };

  const parseDetailBullets = () => {
    document.querySelectorAll('#detailBullets_feature_div li').forEach((li) => {
      const txt = norm(li.textContent);
      const m = txt.match(/^([^:]{1,40}):\\s*(.+)$/);
      if (m) add(m[1], m[2]);
    });
  };

  parseTable('#productDetails_techSpec_section_1');
  parseTable('#productDetails_techSpec_section_2');
  parseTable('#productDetails_detailBullets_sections1');
  parseTable('#productOverview_feature_div table');
  parseDl('#technicalSpecifications_section_1');
  parseDetailBullets();

  return out;
}
"""
    try:
        v = page.evaluate(js)
        if isinstance(v, dict):
            return {str(k): str(vv) for k, vv in v.items() if k and vv}
        return {}
    except Exception:
        return {}


def fetch_html_with_specs(url: str, cfg: FetchConfig) -> tuple[str, dict[str, str], Dict[str, Any], Dict[str, Any]]:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=cfg.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-features=IsolateOrigins,site-per-process",
            ],
        )

        context_kwargs = {
            "user_agent": cfg.user_agent,
            "locale": "zh-CN",
            "timezone_id": "Asia/Shanghai",
            "viewport": {"width": 1365, "height": 768},
        }
        if cfg.storage_state_path:
            context_kwargs["storage_state"] = _load_storage_state(cfg.storage_state_path)

        context = browser.new_context(**context_kwargs)
        if cfg.cookie_header:
            _apply_cookie_header(context, url, cfg.cookie_header)

        page = context.new_page()
        page.add_init_script(
            """
Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
Object.defineProperty(navigator, 'languages', { get: () => ['zh-CN','zh','en'] });
Object.defineProperty(navigator, 'platform', { get: () => 'Win32' });
"""
        )
        page.set_default_timeout(cfg.timeout_ms)
        page.goto(url, wait_until="domcontentloaded")
        try:
            page.wait_for_load_state("networkidle", timeout=min(12000, cfg.timeout_ms))
        except Exception:
            pass
        page.wait_for_timeout(2500)

        specs: dict[str, str] = {}
        fields: Dict[str, Any] = {}
        meta: Dict[str, Any] = {"requested_url": url}
        title = ""
        try:
            title = page.title()
        except Exception:
            title = ""
        current_url = ""
        try:
            current_url = page.url
        except Exception:
            current_url = url
        current_host = urlparse(current_url).netloc.lower()
        meta["final_url"] = current_url
        meta["page_title"] = title
        meta["final_host"] = current_host

        if "jd.com" in urlparse(url).netloc.lower():
            if "passport.jd.com" in current_host or "欢迎登录" in title:
                raise ValueError("jd_login_required")
            html_probe = page.content()
            if ("京东验证" in title) or ("验证" in title) or ("验证码" in html_probe) or ("安全验证" in html_probe):
                raise ValueError("jd_antibot_challenge")
        if "amazon" in urlparse(url).netloc.lower():
            html_probe = page.content()
            if (
                ("Robot Check" in title)
                or ("Sorry! Something went wrong!" in title)
                or ("captchacharacters" in html_probe)
                or ("下のボタンをクリックしてショッピングを続けてください" in html_probe)
                or ("请输入您在图片中看到的字符" in html_probe)
                or ("Sorry, we just need to make sure you're not a robot" in html_probe)
                or ("To discuss automated access to Amazon data" in html_probe)
            ):
                raise ValueError("amazon_antibot_challenge")
        if (
            ("Turnstile" in title)
            or ("cf-turnstile" in page.content())
            or ("Just a moment" in title)
            or ("Checking your browser" in page.content())
            or ("cloudflare" in page.content().lower())
        ):
            raise ValueError("cloudflare_turnstile")

        try:
            if "jd.com" in current_host:
                try:
                    page.wait_for_selector(".sku-name, #name h1", timeout=6000)
                except Exception:
                    pass
                try:
                    fields = _extract_jd_fields(page)
                except Exception:
                    fields = {}
                spec_source = "none"
                try:
                    specs = _extract_jd_specs(page)
                except Exception:
                    specs = {}
                if not specs:
                    sku_id = _infer_jd_sku_id(current_url)
                    if sku_id:
                        try:
                            specs = _extract_jd_specs_mobile(browser, cfg, sku_id)
                            if specs:
                                spec_source = "jd_mobile"
                        except Exception:
                            specs = specs or {}
                else:
                    spec_source = "jd_pc"
                meta["spec_source"] = spec_source
                meta["spec_count"] = len(specs or {})
            elif "tmall.com" in current_host:
                try:
                    specs = _extract_tmall_specs(page)
                except Exception:
                    specs = {}
                meta["spec_source"] = "tmall_dom" if specs else "none"
                meta["spec_count"] = len(specs or {})
            elif "amazon" in current_host:
                try:
                    fields = _extract_amazon_fields(page)
                except Exception:
                    fields = {}
                try:
                    specs = _extract_amazon_specs(page)
                except Exception:
                    specs = {}
                meta["spec_source"] = "amazon_dom" if specs else "none"
                meta["spec_count"] = len(specs or {})
        except Exception:
            specs = specs or {}
            fields = fields or {}

        html = page.content()
        if "jd.com" in current_host:
            if not (fields.get("title") or page.locator(".sku-name").count() > 0 or page.locator("#name h1").count() > 0):
                raise ValueError("jd_not_item_page")

        context.close()
        browser.close()
        return html, specs, fields, meta


def _try_click_tab(page, texts: list[str]) -> None:
    for t in texts:
        loc = page.locator(f"text={t}").first
        try:
            if loc.count() > 0:
                loc.click(timeout=2500)
                page.wait_for_timeout(800)
                return
        except Exception:
            continue


def _extract_kv_from_dom(page, selectors: list[str]) -> dict[str, str]:
    js = """
() => {
  const selectors = arguments[0];
  const out = {};
  const norm = (s) => (s || '').replace(/\\s+/g,' ').trim();
  const add = (k,v) => {
    const kk = norm(k);
    const vv = norm(v);
    if (!kk || !vv) return;
    if (!(kk in out)) out[kk] = vv;
  };

  const parseTable = (root) => {
    root.querySelectorAll('tr').forEach((tr) => {
      const th = tr.querySelector('th');
      const tds = Array.from(tr.querySelectorAll('td'));
      if (th && tds.length) {
        const k = th.innerText;
        const v = tds.map((x) => x.innerText).join(' ').trim();
        add(k, v);
      }
    });
  };

  const parseDl = (root) => {
    const dts = Array.from(root.querySelectorAll('dt'));
    dts.forEach((dt) => {
      const dd = dt.nextElementSibling;
      if (dd && dd.tagName && dd.tagName.toLowerCase() === 'dd') {
        add(dt.innerText, dd.innerText);
      }
    });
  };

  const parseLi = (root) => {
    root.querySelectorAll('li').forEach((li) => {
      const txt = norm(li.innerText);
      if (!txt) return;
      const m = txt.match(/^([^：:]{1,30})[：:]+\\s*(.+)$/);
      if (m) add(m[1], m[2]);
    });
  };

  for (const sel of selectors) {
    document.querySelectorAll(sel).forEach((el) => {
      if (el.querySelector('table')) parseTable(el);
      if (el.querySelector('dl')) parseDl(el);
      parseLi(el);
    });
  }

  return out;
}
"""
    return page.evaluate(js, selectors)


def _infer_jd_sku_id(url: str) -> Optional[str]:
    m = re.search(r"/(\d{6,})\.html", url or "")
    if m:
        return m.group(1)
    m2 = re.search(r"(?:sku|skuid|skuId|id)=(\d{6,})", url or "", flags=re.IGNORECASE)
    if m2:
        return m2.group(1)
    return None


def _filter_specs(specs: dict[str, str]) -> dict[str, str]:
    if not specs:
        return {}
    drop_keys = {
        "到店安装",
        "服务",
        "售后",
        "配送",
        "店铺",
        "客服",
        "评价",
        "优惠",
        "活动",
        "更多",
        "保障",
        "说明",
        "滑动查看详情",
    }
    out: dict[str, str] = {}
    for k, v in specs.items():
        kk = (k or "").strip()
        vv = (v or "").strip()
        if not kk or not vv:
            continue
        if kk.isdigit():
            continue
        if vv == kk:
            continue
        if len(kk) > 20 or len(vv) > 120:
            continue
        if any(d in kk for d in drop_keys):
            continue
        if "http" in vv.lower():
            continue
        out[kk] = vv
    return out


def _extract_kv_from_span_pairs(page) -> dict[str, str]:
    js = """
() => {
  const norm = (s) => (s || '').replace(/\\s+/g,' ').trim();
  const containers = Array.from(document.querySelectorAll('[role=\"dialog\"], .popup, .dialog, .drawer, .layer, [class*=\"popup\"], [class*=\"dialog\"], [class*=\"drawer\"], [class*=\"layer\"]'));
  containers.push(document.body);

  const getPairs = (root) => {
    const out = {};
    const add = (k,v) => {
      const kk = norm(k);
      const vv = norm(v);
      if (!kk || !vv) return;
      if (kk.length > 20 || vv.length > 120) return;
      if (!(kk in out)) out[kk] = vv;
    };

    root.querySelectorAll('li,div').forEach((row) => {
      const spans = Array.from(row.querySelectorAll('span')).filter((s) => norm(s.textContent));
      if (spans.length >= 2) {
        add(spans[0].textContent, spans[1].textContent);
      }
    });
    return out;
  };

  let best = {};
  let bestCount = 0;
  for (const c of containers) {
    const pairs = getPairs(c);
    const n = Object.keys(pairs).length;
    if (n > bestCount) {
      best = pairs;
      bestCount = n;
    }
  }
  return best;
}
"""
    try:
        v = page.evaluate(js)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _extract_jd_specs(page) -> dict[str, str]:
    try:
        page.evaluate("window.scrollTo(0, document.body.scrollHeight * 0.6)")
    except Exception:
        pass
    _try_click_tab(page, ["规格与包装", "规格参数", "参数", "商品参数"])
    try:
        page.wait_for_selector(".Ptable, #detail .Ptable, #parameter2, .p-parameter", timeout=4500)
    except Exception:
        pass
    specs = _filter_specs(_extract_kv_from_dom(page, [".Ptable", "#parameter2", ".p-parameter", "#detail", ".detail"]))
    return specs


def _extract_jd_specs_mobile(browser, cfg: FetchConfig, sku_id: str) -> dict[str, str]:
    context_kwargs = {
        "user_agent": cfg.user_agent,
        "locale": "zh-CN",
        "timezone_id": "Asia/Shanghai",
        "viewport": {"width": 390, "height": 844},
    }
    if cfg.storage_state_path:
        context_kwargs["storage_state"] = _load_storage_state(cfg.storage_state_path)

    context = browser.new_context(**context_kwargs)
    try:
        if cfg.cookie_header:
            _apply_cookie_header(context, f"https://item.m.jd.com/product/{sku_id}.html", cfg.cookie_header)

        page = context.new_page()
        page.set_default_timeout(cfg.timeout_ms)
        page.goto(f"https://item.m.jd.com/product/{sku_id}.html", wait_until="domcontentloaded")
        try:
            page.wait_for_load_state("networkidle", timeout=min(15000, cfg.timeout_ms))
        except Exception:
            pass
        page.wait_for_timeout(9000)
        _try_click_tab(page, ["参数", "商品参数", "规格参数", "规格"])
        page.wait_for_timeout(1500)
        raw = _extract_kv_from_span_pairs(page)
        return _filter_specs(raw)
    finally:
        try:
            context.close()
        except Exception:
            pass


def _extract_tmall_specs(page) -> dict[str, str]:
    try:
        page.evaluate("window.scrollTo(0, document.body.scrollHeight * 0.6)")
        page.wait_for_timeout(800)
    except Exception:
        pass
    _try_click_tab(page, ["规格参数", "参数", "商品参数"])
    try:
        page.wait_for_selector("#J_AttrUL, .attributes-list, #attributes", timeout=3500)
    except Exception:
        pass
    return _extract_kv_from_dom(page, ["#J_AttrUL", ".attributes-list", "#attributes", "#detail"])


def resolve_official_url(brand: str, model: str, cfg: FetchConfig) -> str:
    urls = resolve_official_url_candidates(brand, model, cfg)
    if urls:
        return urls[0]
    raise ValueError("failed_to_resolve_official_url")


def resolve_official_url_candidates(brand: str, model: str, cfg: FetchConfig, limit: int = 12) -> list[str]:
    query = f"{brand} {model} 官网 产品 参数"

    candidates = [
        ("https://duckduckgo.com/html/?q=", "a.result__a"),
        ("https://www.bing.com/search?q=", "li.b_algo h2 a"),
    ]

    blocked_hosts = {
        "support.apple.com",
        "account.apple.com",
        "support.google.com",
        "accounts.google.com",
        "support.microsoft.com",
        "account.microsoft.com",
        "login.microsoftonline.com",
    }

    def ok(href: str) -> bool:
        if not href.startswith("http"):
            return False
        p = urlparse(href)
        if p.netloc.lower() in blocked_hosts:
            return False
        if p.path in {"", "/"}:
            return False
        host = p.netloc.lower()
        path = p.path or ""
        if host.endswith("apple.com"):
            segs = [s for s in path.split("/") if s]
            if len(segs) <= 1:
                return False
        if any(seg in p.path.lower() for seg in ("/login", "/signin", "/account", "/support")):
            return False
        return True

    def score(href: str) -> int:
        p = urlparse(href)
        host = p.netloc.lower()
        path = (p.path or "").lower()
        s = 0

        b = (brand or "").strip().lower()
        if b and b in host:
            s += 3
        if b == "apple" and host.endswith("apple.com"):
            s += 4

        model_norm = " ".join((model or "").strip().split()).lower()
        model_tokens = [t for t in re.split(r"[^a-z0-9\u4e00-\u9fff]+", model_norm) if t]
        alpha = [t for t in model_tokens if any(ch.isalpha() or ("\u4e00" <= ch <= "\u9fff") for ch in t)]
        nums = [t for t in model_tokens if t.isdigit()]

        for n in nums:
            if n in path:
                s += 3
        for a in alpha:
            if len(a) >= 3 and a in path:
                s += 2

        if "iphone" in alpha and any(n in nums for n in ["16", "15", "14", "13", "12"]):
            if "iphone" in path:
                s += 2

        segs = [x for x in path.split("/") if x]
        if len(segs) <= 1:
            s -= 10

        return s

    out: list[str] = []
    seen: set[str] = set()
    last_error: Optional[Exception] = None
    for base, selector in candidates:
        try:
            html = fetch_html(f"{base}{quote_plus(query)}", cfg)
            soup = BeautifulSoup(html, "lxml")
            links = soup.select(selector)
            for a in links:
                href = (a.get("href") or "").strip()
                if not ok(href):
                    continue
                k = href.split("#", 1)[0]
                if k in seen:
                    continue
                seen.add(k)
                out.append(k)
                if len(out) >= limit:
                    out.sort(key=score, reverse=True)
                    return out
        except Exception as e:
            last_error = e

    if out:
        out.sort(key=score, reverse=True)
        return out
    if last_error:
        raise last_error
    return []


def resolve_marketplace_product_candidates(site: str, brand: str, model: str, cfg: FetchConfig, limit: int = 12) -> list[str]:
    s = (site or "").strip().lower()
    q = f"{brand} {model}".strip()
    if not q:
        return []

    def abs_url(href: str, default_scheme: str = "https:") -> str:
        h = (href or "").strip()
        if h.startswith("//"):
            return default_scheme + h
        return h

    def uniq(urls: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for u in urls:
            if not u:
                continue
            k = u.split("#", 1)[0]
            if k in seen:
                continue
            seen.add(k)
            out.append(k)
        return out

    if s in {"jd", "jingdong"}:
        html = fetch_html(f"https://search.jd.com/Search?keyword={quote_plus(q)}", cfg)
        soup = BeautifulSoup(html, "lxml")
        items = soup.select("li.gl-item")
        scored: list[tuple[int, str]] = []
        for li in items:
            a = li.select_one(".p-name a") or li.select_one(".p-name em a")
            if not a:
                continue
            href = abs_url(a.get("href") or "")
            if "item.jd.com" not in href:
                continue
            shop = ""
            shop_a = li.select_one(".p-shop a")
            if shop_a:
                shop = shop_a.get_text(" ", strip=True)
            score = 0
            if "自营" in li.get_text(" ", strip=True):
                score += 3
            if "旗舰店" in shop or "官方" in shop:
                score += 4
            if brand and brand.lower() in (shop or "").lower():
                score += 2
            scored.append((score, href))
            if len(scored) >= 40:
                break
        scored.sort(key=lambda x: x[0], reverse=True)
        return uniq([u for _, u in scored])[:limit]

    if s in {"tmall", "tianmao"}:
        html = fetch_html(f"https://list.tmall.com/search_product.htm?q={quote_plus(q)}", cfg)
        soup = BeautifulSoup(html, "lxml")
        products = soup.select(".product, .product-iWrap")
        scored: list[tuple[int, str]] = []
        for p in products:
            a = p.select_one("a[href*='detail.tmall.com']") or p.select_one("a[href*='item.taobao.com/item.htm']")
            if not a:
                continue
            href = abs_url(a.get("href") or "", default_scheme="https:")
            if "tmall.com" not in href and "taobao.com" not in href:
                continue
            shop = ""
            shop_a = p.select_one(".productShop a, .shopname a")
            if shop_a:
                shop = shop_a.get_text(" ", strip=True)
            score = 0
            if "旗舰店" in shop:
                score += 5
            if "官方" in shop:
                score += 2
            if brand and brand.lower() in shop.lower():
                score += 1
            scored.append((score, href))
            if len(scored) >= 60:
                break
        scored.sort(key=lambda x: x[0], reverse=True)
        return uniq([u for _, u in scored])[:limit]

    if s in {"taobao"}:
        html = fetch_html(f"https://s.taobao.com/search?q={quote_plus(q)}", cfg)
        soup = BeautifulSoup(html, "lxml")
        links = soup.select("a[href*='item.taobao.com/item.htm']")
        urls = []
        for a in links:
            href = abs_url(a.get("href") or "", default_scheme="https:")
            if "item.taobao.com/item.htm" in href:
                urls.append(href)
            if len(urls) >= limit * 3:
                break
        return uniq(urls)[:limit]

    if s in {"amazon", "amazon.com", "amazon_us"}:
        def from_amazon_search() -> list[str]:
            html = fetch_html(f"https://www.amazon.com/s?k={quote_plus(q)}", cfg)
            soup = BeautifulSoup(html, "lxml")
            urls: list[str] = []

            for it in soup.select("div.s-result-item[data-asin]"):
                asin = (it.get("data-asin") or "").strip()
                if not asin or len(asin) != 10:
                    continue
                a = it.select_one("h2 a[href]") or it.select_one("a.a-link-normal[href*='/dp/']")
                href = a.get("href") if a else ""
                if "/dp/" in (href or ""):
                    m = re.search(r"/dp/([A-Z0-9]{10})", href)
                    if m:
                        asin = m.group(1)
                urls.append(f"https://www.amazon.com/dp/{asin}")
                if len(urls) >= limit * 2:
                    break

            if not urls:
                for m in re.finditer(r"/dp/([A-Z0-9]{10})", html):
                    urls.append(f"https://www.amazon.com/dp/{m.group(1)}")
                    if len(urls) >= limit * 2:
                        break

            return uniq(urls)[:limit]

        def from_search_engines() -> list[str]:
            se_queries = [
                ("https://duckduckgo.com/html/?q=", "a.result__a"),
                ("https://www.bing.com/search?q=", "li.b_algo h2 a"),
            ]
            se_q = f"site:amazon.com /dp/ {q}"
            out: list[str] = []
            for base, selector in se_queries:
                try:
                    html = fetch_html(f"{base}{quote_plus(se_q)}", cfg)
                except Exception:
                    continue
                soup = BeautifulSoup(html, "lxml")
                for a in soup.select(selector):
                    href = (a.get("href") or "").strip()
                    if "/dp/" not in href:
                        continue
                    m = re.search(r"/dp/([A-Z0-9]{10})", href)
                    if not m:
                        continue
                    out.append(f"https://www.amazon.com/dp/{m.group(1)}")
                    if len(out) >= limit:
                        return uniq(out)[:limit]
            return uniq(out)[:limit]

        try:
            urls = from_amazon_search()
        except Exception:
            urls = []
        if not urls:
            urls = from_search_engines()
        return urls[:limit]

    return []
