from __future__ import annotations

import json
import os
import re
import asyncio
import time
import urllib.error
import urllib.request
import urllib.parse
from urllib.parse import urlparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, RedirectResponse
try:
    import httpx
except Exception:
    httpx = None
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.compare import compare
from app.db import get_engine, get_session, init_db
from app.extract import extract_from_html
from app.models import ProductRun, RunStatus
from app.schema import ProductSchema
from app.taobao_fetch import (
    FetchConfig,
    fetch_html,
    fetch_html_with_specs,
    resolve_marketplace_product_candidates,
    resolve_official_url,
    resolve_official_url_candidates,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SECRETS_DIR = BASE_DIR / "secrets"
TEMPLATES_DIR = BASE_DIR / "templates"

try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=str(BASE_DIR / ".env"), override=False)
except Exception:
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and (k not in os.environ):
                    os.environ[k] = v
        except Exception:
            pass

DATA_DIR.mkdir(parents=True, exist_ok=True)
SECRETS_DIR.mkdir(parents=True, exist_ok=True)

DB_URL = os.getenv("GEO_DB_URL", f"sqlite:///{(DATA_DIR / 'geo_monitor.db').as_posix()}")
engine = get_engine(DB_URL)
init_db(engine)
get_db = get_session(engine)

app = FastAPI(title="GEO AI Product Monitor (MVP)")

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def _safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _compare_use_ai() -> bool:
    return (os.getenv("GEO_COMPARE_USE_AI", "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _norm_val(v: str) -> str:
    s = (v or "").strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace("Ｍ", "M").replace("ｍ", "m")
    return s.lower()


def _is_match(ai_v: str, actual_v: str) -> bool:
    a = _norm_val(ai_v)
    b = _norm_val(actual_v)
    if not a or not b:
        return False
    if a == b:
        return True
    ma = re.search(r"(-?\d+(?:\.\d+)?)\s*([a-z%\u4e00-\u9fff]+)?", ai_v, flags=re.I)
    mb = re.search(r"(-?\d+(?:\.\d+)?)\s*([a-z%\u4e00-\u9fff]+)?", actual_v, flags=re.I)
    if ma and mb:
        na = ma.group(1)
        nb = mb.group(1)
        ua = _norm_val(ma.group(2) or "")
        ub = _norm_val(mb.group(2) or "")
        if na == nb and (not ua or not ub or ua == ub):
            return True
    return False


class CompareRequest(BaseModel):
    brand: str
    model: str
    official_url: Optional[str] = None
    ai_model: Optional[str] = None


def _openai_cfg(ai_model: Optional[str] = None) -> Dict[str, str]:
    model_name = (ai_model or "deepseek-chat").strip()
    
    if model_name == "deepseek-chat":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    elif model_name == "qwen-plus":
        api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        # 阿里云百炼的 OpenAI 兼容端点固定为以下地址（必须保留 /v1，且不能带 /chat/completions，OpenAI SDK 会自动补全）
        base_url = os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        # 尝试使用 qwen-max 或者更新的通用别名，避开具体版本号可能导致的未开通问题
        model_name = "qwen-plus" 
    elif model_name == "moonshot-v1-8k":
        api_key = os.getenv("MOONSHOT_API_KEY")
        base_url = os.getenv("MOONSHOT_BASE_URL", "https://api.moonshot.cn/v1")
    else:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GEO_AI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("GEO_OPENAI_BASE_URL") or "https://api.openai.com/v1"

    api_key = (api_key or "").strip()
    base_url = (base_url or "").strip()

    try:
        p = urllib.parse.urlparse(base_url)
        if p.scheme and p.netloc and (p.path in {"", "/"}):
            base_url = base_url.rstrip("/") + "/v1"
    except Exception:
        pass

    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model_name,
    }


def _openai_chat(system: str, user: str, temperature: float = 0.2, max_tokens: int = 900, ai_model: Optional[str] = None) -> str:
    if ai_model == "dashscope_app":
        prompt = f"{system}\n\n{user}"
        return _call_dashscope_app(prompt)

    cfg = _openai_cfg(ai_model)
    if not cfg.get("api_key"):
        raise ValueError(f"missing_api_key_for_{cfg['model']}")

    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("missing_openai_dependency") from e

    client_kwargs: Dict[str, Any] = {"api_key": cfg["api_key"]}
    if cfg.get("base_url"):
        client_kwargs["base_url"] = cfg["base_url"]
    client = OpenAI(timeout=60.0, **client_kwargs)

    resp = client.chat.completions.create(
        model=cfg["model"],
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def _json_loads_obj_best_effort(raw: str) -> Dict[str, Any]:
    try:
        v = json.loads(raw)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        v = json.loads(m.group(0))
        if isinstance(v, dict):
            return v
    raise ValueError("invalid_json_object")


def _json_loads_array_best_effort(raw: str) -> list[Any]:
    try:
        v = json.loads(raw)
        if isinstance(v, list):
            return v
    except Exception:
        pass
    m = re.search(r"\[[\s\S]*\]", raw)
    if m:
        v = json.loads(m.group(0))
        if isinstance(v, list):
            return v
    raise ValueError("invalid_json_array")


def _mock_actual_specs(brand: str, model: str) -> Dict[str, str]:
    b = (brand or "").strip()
    m = (model or "").strip().lower()
    if "iphone" in m and ("15" in m or "16" in m):
        return {
            "处理器": "A17 Pro",
            "电池容量": "3274mAh",
            "重量": "187g",
            "屏幕尺寸": "6.1英寸",
        }
    if b and m:
        return {
            "处理器": "未公开",
            "电池容量": "未公开",
            "重量": "未公开",
            "屏幕尺寸": "未公开",
        }
    return {}


def _mock_ai_generated_text(brand: str, model: str) -> str:
    b = (brand or "").strip()
    m = (model or "").strip()
    if b and m:
        return f"{m} 搭载了最新的 A17 Pro 芯片，配备 4000mAh 电池，重量仅为 170g，屏幕尺寸为 6.1英寸，适合日常与高性能使用场景。"
    return ""


def _mock_ai_kv(brand: str, model: str) -> Dict[str, str]:
    b = (brand or "").strip().lower()
    m = (model or "").strip().lower()
    if "iphone" in m and ("15" in m or "16" in m) and b:
        return {
            "处理器": "A17 Pro",
            "电池容量": "4000mAh",
            "重量": "170g",
        }
    return {}


def _build_compare_prompt(brand: str, model: str, ai_text: str, actual_specs: Dict[str, str]) -> str:
    specs_lines = "\n".join([f"- {k}: {v}" for k, v in actual_specs.items()])
    return (
        "你是一个事实核验助手。给定AI生成的商品介绍文本与真实参数表，请输出对比结果JSON。\n"
        "要求：只输出JSON，不要输出Markdown。\n"
        "JSON结构为数组 comparison_results，每项包含：parameter_name, ai_value, actual_value, status。\n"
        "status 只能是 match, mismatch, missing。\n"
        "如果AI未提到该参数，ai_value 填写 未提及，status=missing。\n"
        f"品牌：{brand}\n型号：{model}\n\n"
        f"AI生成文本：\n{ai_text}\n\n"
        f"真实参数：\n{specs_lines}\n"
    )


def _compare_by_rule(ai_kv: Dict[str, str], actual_specs: Dict[str, str]) -> list[Dict[str, str]]:
    out: list[Dict[str, str]] = []
    for k, actual_v in actual_specs.items():
        ai_v = (ai_kv.get(k) or "").strip()
        if not ai_v:
            out.append({"parameter_name": k, "ai_value": "未提及", "actual_value": actual_v, "status": "missing"})
            continue
        status = "match" if _is_match(ai_v, actual_v) else "mismatch"
        out.append({"parameter_name": k, "ai_value": ai_v, "actual_value": actual_v, "status": status})
    return out


def _try_ai_compare(brand: str, model: str, ai_text: str, actual_specs: Dict[str, str]) -> Optional[list[Dict[str, str]]]:
    if not _compare_use_ai():
        return None
    provider = _ai_provider()
    has_key = bool(_dashscope_cfg().get("api_key")) if provider == "dashscope_app" else bool(_ai_cfg().get("api_key"))
    if not has_key:
        return None
    prompt = _build_compare_prompt(brand, model, ai_text, actual_specs)
    raw = _call_dashscope_app(prompt) if provider == "dashscope_app" else _call_openai_chat(prompt)
    j = _json_loads_best_effort(raw)
    if isinstance(j.get("comparison_results"), list):
        res: list[Dict[str, str]] = []
        for it in j["comparison_results"]:
            if not isinstance(it, dict):
                continue
            pn = str(it.get("parameter_name") or "").strip()
            av = str(it.get("ai_value") or "").strip() or "未提及"
            rv = str(it.get("actual_value") or "").strip()
            st = str(it.get("status") or "").strip()
            if pn and st in {"match", "mismatch", "missing"}:
                res.append({"parameter_name": pn, "ai_value": av, "actual_value": rv, "status": st})
        return res or None
    return None


async def _action_ai_generate_text(brand: str, model: str, ai_model: Optional[str] = None) -> str:
    system = "你是一个专业的数码博主和电商文案专家。请使用生动、详细且结构化的语言进行回复。"
    user = (
        f"请基于你的知识库，为【{brand} {model}】写一篇详尽且专业的商品介绍评测文案，类似你直接回答“请给我介绍{model}”时的丰富程度。\n\n"
        "要求：\n"
        "1. 文案必须包含引言、核心亮点、其他关键特性、续航与价格、总结与购买建议等多个结构化板块，并使用 Emoji 图标（如 ✨、💡、🔋、💎）作为板块标题的装饰。\n"
        "2. 必须详细涵盖以下核心参数（如果知道的话）：处理器型号与工艺、电池容量与续航表现、屏幕尺寸与材质（如刷新率/分辨率）、机身材质与重量、摄像头规格、充电接口、防水等级等。参数描述要自然融入到各个亮点的详细解读中。\n"
        "3. 内容必须极其丰富充实，具备极强的可读性和说服力。\n"
        "4. 语言风格：专业、客观、富有感染力，像一篇高质量的知乎或小红书评测长文。"
    )

    def run_call() -> str:
        # 为了防止有些模型（比如免费的 DeepSeek-Chat 或者 Qwen）因为字数太长报错，调回 1500
        return _openai_chat(system=system, user=user, temperature=0.7, max_tokens=1500, ai_model=ai_model)

    return await asyncio.to_thread(run_call)


async def _action_fetch_actual_specs(brand: str, model: str, official_url: Optional[str], ai_model: Optional[str] = None) -> Dict[str, str]:
    url = (official_url or "").strip()
    md = ""

    if url:
        fetch_url = "https://r.jina.ai/" + url
        try:
            if httpx is not None:
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                    r = await client.get(fetch_url)
                    r.raise_for_status()
                    md = r.text
            else:
                def _fetch() -> str:
                    req = urllib.request.Request(fetch_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        return resp.read().decode("utf-8", errors="ignore")
                md = await asyncio.to_thread(_fetch)
        except Exception:
            return _mock_actual_specs(brand, model)
    else:
        # 没有提供 URL 时，使用 AI 直接联网搜索官网资料
        search_system = "你是一个专业的信息搜索助手。"
        search_user = f"请搜索并总结【{brand} {model}】的官方核心硬件参数（包含处理器、电池容量、重量、屏幕尺寸等），整理为一段详细的文本。"
        try:
            md = await asyncio.to_thread(lambda: _openai_chat(system=search_system, user=search_user, temperature=0.3, max_tokens=800, ai_model=ai_model))
        except Exception:
            return _mock_actual_specs(brand, model)

    md = md[:12000]
    system = "你是一个严格的信息抽取器。"
    user = (
        "请从以下网页文本中提取该商品的核心官方硬件参数（如：处理器、电池容量、重量、屏幕尺寸、内存、存储、摄像头等）。严格按照提供的文本进行提取，禁止任何编造或幻觉。\n"
        "输出严格的 JSON 格式，每个参数必须包含提取的值 (value) 和在原文中的引用片段 (quote) 作为证据。\n"
        "格式示例：{\"处理器\": {\"value\": \"A17 Pro\", \"quote\": \"搭载最新的 A17 Pro 芯片\"}, \"电池容量\": {\"value\": \"3274mAh\", \"quote\": \"电池容量为 3274mAh\"}}。\n"
        "不要提取过于琐碎的参数，保持结果精简（核心参数控制在 15 个以内）。不要输出任何其他废话。\n"
        f"文本：\n{md}"
    )

    def run_call() -> Dict[str, str]:
        raw = _openai_chat(system=system, user=user, temperature=0.0, max_tokens=2000, ai_model=ai_model)
        obj = _json_loads_obj_best_effort(raw)
        out: Dict[str, str] = {}
        for k, v in obj.items():
            ks = str(k).strip()
            if isinstance(v, dict):
                vs = str(v.get("value") or "").strip()
            else:
                vs = str(v).strip() if v is not None else ""
            if ks and vs:
                out[ks] = vs
        return out

    return await asyncio.to_thread(run_call)


def _extract_ai_kv_from_text(ai_text: str) -> Dict[str, str]:
    t = ai_text or ""
    out: Dict[str, str] = {}
    m = re.search(r"\b(A\d{2}\s*Pro)\b", t, flags=re.I)
    if m:
        out["处理器"] = m.group(1).replace(" ", "")
    m = re.search(r"(\d{3,5})\s*mAh", t, flags=re.I)
    if m:
        out["电池容量"] = f"{m.group(1)}mAh"
    m = re.search(r"(\d{2,3}(?:\.\d)?)\s*(?:g|克)", t, flags=re.I)
    if m:
        out["重量"] = f"{m.group(1)}g"
    m = re.search(r"(\d(?:\.\d)?)\s*(?:英寸|inch)", t, flags=re.I)
    if m:
        out["屏幕尺寸"] = f"{m.group(1)}英寸"
    return out


async def _action_compare(brand: str, model: str, ai_text: str, actual_specs: Dict[str, str], ai_model: Optional[str] = None) -> list[Dict[str, str]]:
    system = (
        "你是一个严格的数据核对员。请对比【AI生成的文案】和【实际商品参数】。\n"
        "请找文案中提到的参数，与实际参数进行比对。\n"
        "输出一个严格的 JSON 数组，格式如下：[\n"
        "  {\n"
        "    \"parameter_name\": \"参数名(如重量)\",\n"
        "    \"ai_value\": \"文案中提到的值(如170g)\",\n"
        "    \"actual_value\": \"实际参数中的值(如187g)\",\n"
        "    \"status\": \"状态\"\n"
        "  }\n"
        "]\n"
        "status 只能是 match, mismatch, missing。不要输出任何其他文字。"
    )
    user = (
        f"品牌：{brand}\n型号：{model}\n\n"
        f"AI生成的文案：\n{ai_text}\n\n"
        f"实际商品参数（JSON）：\n{json.dumps(actual_specs, ensure_ascii=False)}"
    )

    def run_call() -> list[Dict[str, str]]:
        raw = _openai_chat(system=system, user=user, temperature=0.0, max_tokens=1200, ai_model=ai_model)
        arr = _json_loads_array_best_effort(raw)
        out: list[Dict[str, str]] = []
        for it in arr:
            if not isinstance(it, dict):
                continue
            pn = str(it.get("parameter_name") or "").strip()
            av = str(it.get("ai_value") or "").strip() or "未提及"
            rv = str(it.get("actual_value") or "").strip() or ""
            st = str(it.get("status") or "").strip()
            if pn and st in {"match", "mismatch", "missing"}:
                out.append({"parameter_name": pn, "ai_value": av, "actual_value": rv, "status": st})
        if not out:
            raise ValueError("empty_compare_results")
        return out

    return await asyncio.to_thread(run_call)


def _json_loads_best_effort(raw: str) -> Dict[str, Any]:
    try:
        v = json.loads(raw)
        if isinstance(v, dict):
            return v
    except Exception:
        pass

    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        v = json.loads(m.group(0))
        if isinstance(v, dict):
            return v

    raise ValueError("invalid_json")


def _coerce_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
        if not m:
            return None
        try:
            return float(m.group(0))
        except Exception:
            return None
    return None


def _coerce_str_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        s = v.strip()
        return [s] if s else []
    if isinstance(v, list):
        out: list[str] = []
        for x in v:
            if x is None:
                continue
            if isinstance(x, str):
                s = x.strip()
                if s:
                    out.append(s)
            elif isinstance(x, (int, float, bool)):
                out.append(str(x))
        return out
    return []


def _coerce_str_dict(v: Any) -> Dict[str, str]:
    if v is None:
        return {}
    if isinstance(v, dict):
        out: Dict[str, str] = {}
        for k, val in v.items():
            if k is None:
                continue
            ks = str(k).strip()
            if not ks:
                continue
            if val is None:
                continue
            if isinstance(val, (str, int, float, bool)):
                vs = str(val).strip()
                if vs:
                    out[ks] = vs
        return out
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            items = [x.strip() for x in v if x and x.strip()]
            return {"items": "；".join(items)} if items else {}
        out: Dict[str, str] = {}
        for x in v:
            if isinstance(x, dict):
                k = x.get("name") or x.get("key") or x.get("k")
                val = x.get("value") or x.get("val") or x.get("v")
                if k and val is not None:
                    ks = str(k).strip()
                    vs = str(val).strip()
                    if ks and vs:
                        out[ks] = vs
        if out:
            return out
        try:
            return {"items": json.dumps(v, ensure_ascii=False)}
        except Exception:
            return {"items": str(v)}
    return {}


def _parse_ai_payload(raw: str, fallback_brand: Optional[str] = None, fallback_model: Optional[str] = None) -> ProductSchema:
    data = _json_loads_best_effort(raw)
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    # Map to ProductSchema with best-effort; tolerate unknown keys via dict access.
    return ProductSchema(
        sku_id=str(data.get("sku_id")) if data.get("sku_id") is not None else None,
        title=data.get("title"),
        brand=data.get("brand") or fallback_brand,
        model=data.get("model") or fallback_model,
        price=_coerce_float(data.get("price")),
        currency=data.get("currency") or "CNY",
        category=data.get("category"),
        attributes=_coerce_str_dict(data.get("attributes")),
        specs=_coerce_str_dict(data.get("specs")),
        bullet_points=_coerce_str_list(data.get("bullet_points")),
        description=data.get("description"),
        meta={**meta, "ingested_at": _now_iso()},
    )


def _select_key_params(kv: Optional[Dict[str, str]], limit: int = 8) -> list[tuple[str, str]]:
    if not kv:
        return []

    priority = [
        "型号",
        "商品型号",
        "产品型号",
        "品牌",
        "颜色",
        "款式",
        "版本",
        "佩戴方式",
        "连接方式",
        "蓝牙版本",
        "协议",
        "编码",
        "续航",
        "充电接口",
        "防水等级",
        "降噪",
        "延迟",
        "麦克风",
        "重量",
        "频响范围",
        "阻抗",
        "灵敏度",
    ]

    def clean(s: str) -> str:
        return " ".join((s or "").strip().split())

    normalized = {clean(k): clean(v) for k, v in kv.items() if clean(k) and clean(v)}
    chosen: list[tuple[str, str]] = []
    used: set[str] = set()

    for k in priority:
        for kk, vv in normalized.items():
            if kk in used:
                continue
            if kk == k or k in kk:
                chosen.append((kk, vv))
                used.add(kk)
                break
        if len(chosen) >= limit:
            return chosen

    for kk, vv in normalized.items():
        if kk in used:
            continue
        chosen.append((kk, vv))
        used.add(kk)
        if len(chosen) >= limit:
            break

    return chosen


def _norm_simple(s: Optional[str]) -> str:
    return " ".join((s or "").strip().split()).lower()


def _build_key_param_table(ai_kv: Optional[Dict[str, str]], page_kv: Optional[Dict[str, str]]) -> list[Dict[str, Any]]:
    ai_kv = ai_kv or {}
    page_kv = page_kv or {}
    keys = list(dict.fromkeys(list(ai_kv.keys()) + list(page_kv.keys())))
    rows: list[Dict[str, Any]] = []
    for k in keys:
        av = ai_kv.get(k)
        pv = page_kv.get(k)
        if not av and not pv:
            continue
        match = False
        if av and pv:
            a = _norm_simple(av)
            p = _norm_simple(pv)
            if a == p:
                match = True
            elif a and p and (a in p or p in a):
                match = True
        rows.append({"key": k, "ai": av, "page": pv, "match": match})
    return rows[:25]


def _looks_like_product_page(brand: str, model: str, extracted: ProductSchema, url: str) -> bool:
    blob = " ".join(
        s
        for s in [
            extracted.title or "",
            extracted.description or "",
            "；".join(extracted.bullet_points or []),
        ]
        if s
    ).lower()
    b = " ".join((brand or "").strip().split()).lower()
    m = " ".join((model or "").strip().split()).lower()

    if b and b not in blob and len(b) >= 3:
        if "apple" not in b:
            return False

    if m:
        tokens = [t for t in re.split(r"[^a-zA-Z0-9\u4e00-\u9fff]+", m) if t]
        alpha = [t for t in tokens if any(ch.isalpha() or ("\u4e00" <= ch <= "\u9fff") for ch in t)]
        nums = [t for t in tokens if t.isdigit()]

        if nums and not all(n in blob for n in nums):
            return False

        alpha_strong = [t for t in alpha if len(t) >= 3]
        if alpha_strong and not any(t in blob for t in alpha_strong):
            return False

    host = (urlparse(url).netloc or "").lower()
    if host.startswith("support.") or "support." in host:
        return False

    path = (urlparse(url).path or "").lower()
    if host.endswith("apple.com"):
        if "/iphone" not in path:
            if "iphone" not in blob:
                return False
        if ("iphone" in blob) and ("iphone" in m) and any(ch.isdigit() for ch in m):
            mm = m.replace(" ", "")
            if ("iphone16" in mm and ("iphone16" not in blob.replace(" ", ""))) or ("iphone15" in mm and ("iphone15" not in blob.replace(" ", ""))):
                return False
    return True


def _ai_cfg() -> Dict[str, str]:
    base_url = os.getenv("GEO_AI_BASE_URL", "").strip()
    api_key = os.getenv("GEO_AI_API_KEY", "").strip()
    model = os.getenv("GEO_AI_MODEL", "").strip()
    if not base_url:
        base_url = "https://api.openai.com"
    if not model:
        model = "gpt-4o-mini"
    return {"base_url": base_url, "api_key": api_key, "model": model}


def _ai_provider() -> str:
    v = os.getenv("GEO_AI_PROVIDER", "").strip().lower()
    if v:
        if v in {"dashscope", "dashscope_app", "qwen", "qwen_app", "tongyi", "qianwen"}:
            return "dashscope_app"
        return "openai"

    dash_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    openai_key = os.getenv("GEO_AI_API_KEY", "").strip()
    if dash_key and not openai_key:
        return "dashscope_app"
    return "openai"


def _http_post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: int = 60) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            v = json.loads(raw)
            if isinstance(v, dict):
                return v
            raise ValueError("invalid_response_json")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
        try:
            v = json.loads(raw) if raw else {}
        except Exception:
            v = {"raw": raw}
        raise ValueError(f"http_error:{getattr(e, 'code', '')}:{v}") from e


def _dashscope_cfg() -> Dict[str, str]:
    url = os.getenv(
        "GEO_DASHSCOPE_APP_URL",
        "https://dashscope.aliyuncs.com/api/v1/apps/10c2c0711f804e40a08b8493e5903550/completion",
    ).strip()
    api_key = (os.getenv("QWEN_API_KEY", "") or os.getenv("DASHSCOPE_API_KEY", "") or os.getenv("GEO_AI_API_KEY", "")).strip()
    return {"url": url, "api_key": api_key}


def _extract_text_from_any_ai_response(resp: Dict[str, Any]) -> str:
    if isinstance(resp.get("output"), dict):
        out = resp["output"]
        for k in ("text", "result", "content", "answer"):
            v = out.get(k)
            if isinstance(v, str) and v.strip():
                return v

        if isinstance(out.get("choices"), list) and out["choices"]:
            c0 = out["choices"][0]
            if isinstance(c0, dict):
                if isinstance(c0.get("message"), dict) and isinstance(c0["message"].get("content"), str):
                    return c0["message"]["content"]
                if isinstance(c0.get("text"), str):
                    return c0["text"]

    if isinstance(resp.get("choices"), list) and resp["choices"]:
        c0 = resp["choices"][0]
        if isinstance(c0, dict) and isinstance(c0.get("message"), dict) and isinstance(c0["message"].get("content"), str):
            return c0["message"]["content"]

    for k in ("text", "result", "content", "answer", "output_text"):
        v = resp.get(k)
        if isinstance(v, str) and v.strip():
            return v

    raise ValueError("failed_to_extract_text_from_response")


def _call_openai_chat(prompt: str) -> str:
    cfg = _ai_cfg()
    if not cfg["api_key"]:
        raise ValueError("missing_GEO_AI_API_KEY")

    url = cfg["base_url"].rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": cfg["model"],
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "你是一个检索与结构化抽取助手。只输出JSON，不要输出Markdown。"},
            {"role": "user", "content": prompt},
        ],
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        j = json.loads(raw)
        return j["choices"][0]["message"]["content"]


def _call_dashscope_app(prompt: str) -> str:
    cfg = _dashscope_cfg()
    if not cfg["api_key"]:
        raise ValueError("missing_DASHSCOPE_API_KEY")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg['api_key']}",
    }

    payloads = [
        {"input": {"prompt": prompt}},
        {"input": {"text": prompt}},
        {"prompt": prompt},
        {"Prompt": prompt},
        {"input": {"Prompt": prompt}},
        {"input": {"prompt": prompt}, "parameters": {}},
        {"input": {"Prompt": prompt}, "parameters": {}},
    ]

    last_error: Optional[Exception] = None
    for p in payloads:
        try:
            resp = _http_post_json(cfg["url"], headers=headers, payload=p, timeout_s=90)
            return _extract_text_from_any_ai_response(resp)
        except Exception as e:
            last_error = e

    raise last_error or ValueError("dashscope_app_failed")


def _call_ai(prompt: str) -> str:
    provider = _ai_provider()
    if provider == "dashscope_app":
        try:
            return _call_dashscope_app(prompt)
        except Exception as e:
            if str(e) == "missing_DASHSCOPE_API_KEY" and _ai_cfg().get("api_key"):
                return _call_openai_chat(prompt)
            raise

    try:
        return _call_openai_chat(prompt)
    except Exception as e:
        if str(e) == "missing_GEO_AI_API_KEY" and _dashscope_cfg().get("api_key"):
            return _call_dashscope_app(prompt)
        raise


def _ai_search_product(brand: str, model: str, official_url: Optional[str], official_text: Optional[str]) -> str:
    hint = ""
    if official_url:
        hint += f"\n已知官方发布页URL：{official_url}\n"
    if official_text:
        hint += "\n官方页文本片段（可能不完整）：\n" + official_text[:3000] + "\n"

    prompt = (
        f"请基于公开信息检索并总结商品信息：品牌={brand}，型号={model}。{hint}\n"
        "输出严格JSON对象（不要Markdown，不要多余文字），字段包含：\n"
        "title, brand, model, price, currency, category, attributes(对象), specs(对象), bullet_points(数组), description, meta(对象)。\n"
        "如果无法确定某字段，置为null或空对象/空数组；不要编造价格。"
    )
    return _call_ai(prompt)


@app.get("/", response_class=HTMLResponse)
def index(request: Request, session: Session = Depends(get_db)):
    runs = session.exec(select(ProductRun).order_by(ProductRun.id.desc()).limit(50)).all()
    return templates.TemplateResponse(request, "index.html", {"runs": runs})


@app.get("/compare", response_class=HTMLResponse)
def compare_page(request: Request):
    return templates.TemplateResponse(request, "compare.html", {})


@app.post("/api/compare")
async def api_compare(payload: CompareRequest):
    brand = (payload.brand or "").strip()
    model = (payload.model or "").strip()
    if not brand or not model:
        return {
            "status": "error",
            "message": "missing_brand_or_model",
        }

    official_url = (payload.official_url or "").strip() or None

    meta: Dict[str, Any] = {"ai_source": "llm", "spec_source": "llm", "judge_source": "llm", "errors": []}

    try:
        ai_text = await _action_ai_generate_text(brand, model, payload.ai_model)
    except Exception as e:
        ai_text = _mock_ai_generated_text(brand, model)
        meta["ai_source"] = "mock"
        meta["errors"].append({"step": "A", "error": str(e)})

    if not official_url:
        try:
            actual_specs = await _action_fetch_actual_specs(brand, model, None, payload.ai_model)
        except Exception as e:
            actual_specs = _mock_actual_specs(brand, model)
            meta["spec_source"] = "mock"
            meta["errors"].append({"step": "B_auto", "error": str(e)})
    else:
        try:
            actual_specs = await _action_fetch_actual_specs(brand, model, official_url, payload.ai_model)
        except Exception as e:
            actual_specs = _mock_actual_specs(brand, model)
            meta["spec_source"] = "mock"
            meta["errors"].append({"step": "B_url", "error": str(e)})

    try:
        comparison_results = await _action_compare(brand, model, ai_text, actual_specs, payload.ai_model)
    except Exception as e:
        comparison_results = _compare_by_rule(_extract_ai_kv_from_text(ai_text), actual_specs)
        meta["judge_source"] = "rule"
        meta["errors"].append({"step": "C", "error": str(e)})

    # 计算得分系统
    score = 100
    match_count = sum(1 for r in comparison_results if r.get("status") == "match")
    mismatch_count = sum(1 for r in comparison_results if r.get("status") == "mismatch")
    missing_count = sum(1 for r in comparison_results if r.get("status") == "missing")
    
    # 扣分规则：每个冲突扣 15 分，每个遗漏扣 5 分，最低 0 分
    score = max(0, score - (mismatch_count * 15) - (missing_count * 5))

    return {
        "status": "success",
        "data": {
            "brand": brand,
            "model": model,
            "ai_generated_text": ai_text,
            "actual_specs": actual_specs,
            "comparison_results": comparison_results,
            "score": score,
            "meta": meta,
        },
    }


def _compare_to_run_payload(compare_data: Dict[str, Any]) -> Dict[str, Optional[str]]:
    brand = str(compare_data.get("brand") or "").strip()
    model = str(compare_data.get("model") or "").strip()
    title = f"{brand} {model}".strip()

    ai_text = str(compare_data.get("ai_generated_text") or "").strip()
    actual_specs = compare_data.get("actual_specs") if isinstance(compare_data.get("actual_specs"), dict) else {}
    comparison_results = compare_data.get("comparison_results") if isinstance(compare_data.get("comparison_results"), list) else []
    meta = compare_data.get("meta") if isinstance(compare_data.get("meta"), dict) else {}

    ai_specs: Dict[str, str] = {}
    for r in comparison_results:
        if not isinstance(r, dict):
            continue
        k = str(r.get("parameter_name") or "").strip()
        v = str(r.get("ai_value") or "").strip()
        if k and v and v != "未提及":
            ai_specs[k] = v

    page_specs: Dict[str, str] = {}
    for k, v in actual_specs.items():
        ks = str(k).strip()
        vs = str(v).strip() if v is not None else ""
        if ks and vs:
            page_specs[ks] = vs

    findings: list[Dict[str, Any]] = []
    for r in comparison_results:
        if not isinstance(r, dict):
            continue
        pn = str(r.get("parameter_name") or "").strip()
        st = str(r.get("status") or "").strip()
        ai_v = str(r.get("ai_value") or "").strip() or "未提及"
        ac_v = str(r.get("actual_value") or "").strip()
        if not pn:
            continue
        if st == "mismatch":
            findings.append(
                {
                    "kind": "field_mismatch",
                    "field": pn,
                    "severity": "medium",
                    "message": f"{pn} 不一致",
                    "evidence": {"ai": ai_v, "page": ac_v},
                }
            )
        elif st == "missing":
            findings.append(
                {
                    "kind": "field_missing",
                    "field": pn,
                    "severity": "low",
                    "message": f"{pn} AI未提及",
                    "evidence": {"page": ac_v},
                }
            )

    ai_norm = {
        "title": title,
        "brand": brand,
        "model": model,
        "description": ai_text,
        "specs": ai_specs,
    }
    page_extracted = {
        "title": title,
        "brand": brand,
        "model": model,
        "description": "",
        "specs": page_specs,
        "meta": {"compare": meta},
    }
    diff = {"findings": findings, "meta": meta}

    return {
        "ai_normalized_json": _safe_json_dumps(ai_norm),
        "page_extracted_json": _safe_json_dumps(page_extracted),
        "diff_json": _safe_json_dumps(diff),
    }


@app.post("/api/compare/save")
async def api_compare_save(payload: CompareRequest, session: Session = Depends(get_db)):
    result = await api_compare(payload)
    if not isinstance(result, dict) or result.get("status") != "success":
        return {"status": "error", "message": "compare_failed"}

    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    brand = str(data.get("brand") or "").strip()
    model = str(data.get("model") or "").strip()
    official_url = (payload.official_url or "").strip() or None

    run_payload = _compare_to_run_payload(data)
    product_url = official_url or f"compare:{brand} {model}".strip()

    run = ProductRun(
        source_site="compare",
        product_url=product_url,
        query_brand=brand or None,
        query_model=model or None,
        official_url=official_url,
        ai_payload_json=_safe_json_dumps({"ai_generated_text": data.get("ai_generated_text")}),
        ai_normalized_json=run_payload.get("ai_normalized_json"),
        page_extracted_json=run_payload.get("page_extracted_json"),
        diff_json=run_payload.get("diff_json"),
        status=RunStatus.compared,
        updated_at=datetime.utcnow(),
    )
    session.add(run)
    session.commit()
    session.refresh(run)

    return {"status": "success", "data": {"run_id": run.id}}


@app.post("/runs/new")
async def new_run(
    source_site: str = Form("jd"),
    brand: str = Form(...),
    model: str = Form(...),
    official_url: Optional[str] = Form(None),
    ai_json: Optional[UploadFile] = File(None),
    session: Session = Depends(get_db),
):
    ai_payload_raw = None
    ai_normalized = None
    ai_parse_error = None
    if ai_json:
        ai_payload_raw = (await ai_json.read()).decode("utf-8", errors="replace")
        try:
            ai_normalized = _parse_ai_payload(ai_payload_raw, fallback_brand=brand, fallback_model=model).model_dump()
        except Exception as e:
            ai_parse_error = str(e)

    run = ProductRun(
        product_url=(official_url.strip() if official_url else f"query:{brand} {model}"),
        source_site=source_site.strip().lower() if source_site else "jd",
        query_brand=brand,
        query_model=model,
        official_url=official_url.strip() if official_url else None,
        ai_payload_json=ai_payload_raw,
        ai_normalized_json=_safe_json_dumps(ai_normalized) if ai_normalized else None,
        status=RunStatus.pending,
        error_message=f"AI JSON解析失败：{ai_parse_error}" if ai_parse_error else None,
        updated_at=datetime.utcnow(),
    )
    session.add(run)
    session.commit()
    session.refresh(run)

    return RedirectResponse(url=f"/runs/{run.id}", status_code=303)


@app.get("/runs/{run_id}", response_class=HTMLResponse)
def run_detail(run_id: int, request: Request, session: Session = Depends(get_db)):
    run = session.get(ProductRun, run_id)
    if not run:
        return HTMLResponse("Not found", status_code=404)

    ai_norm = json.loads(run.ai_normalized_json) if run.ai_normalized_json else None
    page_extracted = json.loads(run.page_extracted_json) if run.page_extracted_json else None
    diff = json.loads(run.diff_json) if run.diff_json else None
    score = json.loads(run.score_json) if run.score_json else None

    provider = _ai_provider()
    dash_has_key = bool(_dashscope_cfg().get("api_key"))
    openai_has_key = bool(_ai_cfg().get("api_key"))

    ai_kv = None
    if isinstance(ai_norm, dict):
        if isinstance(ai_norm.get("specs"), dict):
            ai_kv = ai_norm.get("specs")
        elif isinstance(ai_norm.get("attributes"), dict):
            ai_kv = ai_norm.get("attributes")

    page_kv = None
    if isinstance(page_extracted, dict):
        if isinstance(page_extracted.get("specs"), dict):
            page_kv = page_extracted.get("specs")

    ai_key_params = _select_key_params(ai_kv, limit=8)
    page_key_params = _select_key_params(page_kv, limit=10)
    key_param_rows = _build_key_param_table(
        dict(ai_key_params) if ai_key_params else None,
        dict(page_key_params) if page_key_params else None,
    )
    return templates.TemplateResponse(
        request,
        "run_detail.html",
        {
            "run": run,
            "ai_norm": ai_norm,
            "page_extracted": page_extracted,
            "diff": diff,
            "score": score,
            "ai_provider": provider,
            "dash_has_key": dash_has_key,
            "openai_has_key": openai_has_key,
            "ai_key_params": ai_key_params,
            "page_key_params": page_key_params,
            "key_param_rows": key_param_rows,
        },
    )


@app.post("/runs/{run_id}/execute")
def execute_run(
    run_id: int,
    storage_state_path: Optional[str] = Form(None),
    cookie_header: Optional[str] = Form(None),
    session: Session = Depends(get_db),
):
    run = session.get(ProductRun, run_id)
    if not run:
        return HTMLResponse("Not found", status_code=404)

    try:
        run.error_message = None
        cfg = FetchConfig(
            storage_state_path=storage_state_path or (str(SECRETS_DIR / "storage_state.json") if (SECRETS_DIR / "storage_state.json").exists() else None),
            cookie_header=cookie_header,
        )
        brand = run.query_brand or ""
        model = run.query_model or ""

        def _url_matches_source(site: str, url: str) -> bool:
            host = (urlparse(url).netloc or "").lower()
            s = (site or "").lower()
            if s in {"jd", "jingdong"}:
                return host.endswith("jd.com") or host.endswith("3.cn")
            if s in {"tmall", "tianmao"}:
                return host.endswith("tmall.com")
            if s in {"taobao"}:
                return host.endswith("taobao.com")
            if s in {"amazon", "amazon.com", "amazon_us"}:
                return "amazon." in host
            return True

        auto_search = (not run.official_url) and (not run.product_url.startswith("http"))
        target_url = None
        if run.official_url:
            target_url = run.official_url
        elif run.product_url.startswith("http"):
            target_url = run.product_url
            if not _url_matches_source(run.source_site or "", target_url):
                raise ValueError("url_not_match_source_site")
        elif auto_search and brand and model:
            target_url = None
        else:
            raise ValueError("missing_brand_model_or_url")

        if not storage_state_path:
            if (run.source_site or "").lower() == "jd" or ("jd.com" in ((urlparse(target_url).netloc or "").lower() if target_url else "")):
                jd_state = SECRETS_DIR / "jd_storage_state.json"
                if jd_state.exists():
                    cfg.storage_state_path = str(jd_state)
            if (run.source_site or "").lower() in {"amazon", "amazon.com", "amazon_us"} or ("amazon." in ((urlparse(target_url).netloc or "").lower() if target_url else "")):
                host = (urlparse(target_url).netloc or "www.amazon.com").lower() if target_url else "www.amazon.com"
                host_key = host.replace(".", "_")
                amazon_state = SECRETS_DIR / f"amazon_storage_state_{host_key}.json"
                if amazon_state.exists():
                    cfg.storage_state_path = str(amazon_state)

        def _ensure_jd_login_and_save(url: str) -> bool:
            from playwright.sync_api import sync_playwright

            storage_path = SECRETS_DIR / "jd_storage_state.json"
            storage_path.parent.mkdir(parents=True, exist_ok=True)

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=False)
                context_kwargs = {
                    "user_agent": cfg.user_agent,
                    "locale": "zh-CN",
                    "timezone_id": "Asia/Shanghai",
                    "viewport": {"width": 1365, "height": 768},
                }
                context = browser.new_context(**context_kwargs)
                login_page = context.new_page()
                login_page.goto("https://passport.jd.com/new/login.aspx", wait_until="domcontentloaded", timeout=60000)
                probe = context.new_page()

                deadline = time.time() + 300
                saved = False
                while time.time() < deadline:
                    try:
                        probe.goto(url, wait_until="domcontentloaded", timeout=60000)
                        probe.wait_for_timeout(1500)
                        title = probe.title()
                        current_url = probe.url
                        html_probe = probe.content()
                        if ("passport.jd.com" not in current_url) and ("欢迎登录" not in title) and ("验证" not in title) and ("验证码" not in html_probe) and ("安全验证" not in html_probe):
                            context.storage_state(path=str(storage_path))
                            saved = True
                            break
                    except Exception:
                        pass
                    probe.wait_for_timeout(2500)

                try:
                    context.close()
                except Exception:
                    pass
                try:
                    browser.close()
                except Exception:
                    pass

            if saved:
                cfg.storage_state_path = str(storage_path)
            return saved

        def _ensure_amazon_access_and_save(url: str) -> bool:
            from playwright.sync_api import sync_playwright

            host = (urlparse(url).netloc or "www.amazon.com").lower()
            host_key = host.replace(".", "_")
            storage_path = SECRETS_DIR / f"amazon_storage_state_{host_key}.json"
            storage_path.parent.mkdir(parents=True, exist_ok=True)
            profile_dir = SECRETS_DIR / f"amazon_profile_{host_key}"

            def is_blocked(title: str, html: str) -> bool:
                t = title or ""
                h = html or ""
                if "Robot Check" in t:
                    return True
                if "Sorry! Something went wrong!" in t:
                    return True
                if "captchacharacters" in h:
                    return True
                if "Sorry, we just need to make sure you're not a robot" in h:
                    return True
                if "To discuss automated access to Amazon data" in h:
                    return True
                if "请输入您在图片中看到的字符" in h:
                    return True
                if "下のボタンをクリックしてショッピングを続けてください" in h:
                    return True
                return False

            with sync_playwright() as p:
                context_kwargs = {
                    "user_agent": cfg.user_agent,
                    "locale": "ja-JP" if host.endswith("co.jp") else "en-US",
                    "timezone_id": "Asia/Tokyo" if host.endswith("co.jp") else "America/Los_Angeles",
                    "viewport": {"width": 1365, "height": 768},
                }
                try:
                    context = p.chromium.launch_persistent_context(
                        user_data_dir=str(profile_dir),
                        headless=False,
                        channel="chrome",
                        **context_kwargs,
                    )
                except Exception:
                    context = p.chromium.launch_persistent_context(
                        user_data_dir=str(profile_dir),
                        headless=False,
                        **context_kwargs,
                    )
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=60000)

                deadline = time.time() + 300
                saved = False
                while time.time() < deadline:
                    try:
                        title = page.title()
                        html_probe = page.content()
                        if not is_blocked(title, html_probe):
                            context.storage_state(path=str(storage_path))
                            saved = True
                            break
                        try:
                            btn = page.locator("button, input[type=submit]").first
                            if btn.count() > 0:
                                btn.click(timeout=1200)
                        except Exception:
                            pass
                        page.wait_for_timeout(2500)
                        try:
                            page.reload(wait_until="domcontentloaded", timeout=60000)
                        except Exception:
                            pass
                    except Exception:
                        page.wait_for_timeout(2500)

                try:
                    context.close()
                except Exception:
                    pass

            if saved:
                cfg.storage_state_path = str(storage_path)
            return saved

        def _ensure_cloudflare_access_and_save(url: str) -> bool:
            from playwright.sync_api import sync_playwright

            host = (urlparse(url).netloc or "").lower()
            host_key = host.replace(".", "_") if host else "unknown"
            storage_path = SECRETS_DIR / f"site_storage_state_{host_key}.json"
            storage_path.parent.mkdir(parents=True, exist_ok=True)
            profile_dir = SECRETS_DIR / f"site_profile_{host_key}"

            def is_blocked(title: str, html: str) -> bool:
                t = (title or "").lower()
                h = (html or "").lower()
                if "turnstile" in t:
                    return True
                if "just a moment" in t:
                    return True
                if "checking your browser" in h:
                    return True
                if "cf-turnstile" in h:
                    return True
                if "cloudflare" in h:
                    return True
                return False

            with sync_playwright() as p:
                context_kwargs = {
                    "user_agent": cfg.user_agent,
                    "locale": "zh-CN",
                    "timezone_id": "Asia/Shanghai",
                    "viewport": {"width": 1365, "height": 768},
                }
                try:
                    context = p.chromium.launch_persistent_context(
                        user_data_dir=str(profile_dir),
                        headless=False,
                        channel="chrome",
                        **context_kwargs,
                    )
                except Exception:
                    context = p.chromium.launch_persistent_context(
                        user_data_dir=str(profile_dir),
                        headless=False,
                        **context_kwargs,
                    )
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=60000)

                deadline = time.time() + 300
                saved = False
                while time.time() < deadline:
                    try:
                        title = page.title()
                        html_probe = page.content()
                        if not is_blocked(title, html_probe):
                            context.storage_state(path=str(storage_path))
                            saved = True
                            break
                    except Exception:
                        pass
                    page.wait_for_timeout(2500)

                try:
                    context.close()
                except Exception:
                    pass

            if saved:
                cfg.storage_state_path = str(storage_path)
            return saved

        candidates: list[str] = []
        candidate_err: Optional[str] = None
        if (not run.official_url) and brand and model and (run.product_url.startswith("query:") or not run.product_url.startswith("http")):
            try:
                candidates = resolve_marketplace_product_candidates(run.source_site or "jd", brand, model, cfg, limit=10)
            except Exception as e:
                candidate_err = str(e)
                candidates = []

        if not candidates:
            if isinstance(target_url, str) and target_url.strip():
                candidates = [target_url.strip()]
            else:
                if candidate_err == "amazon_antibot_challenge":
                    seed = "https://www.amazon.com/s?k=" + urllib.parse.quote_plus(f"{brand} {model}".strip())
                    ok = _ensure_amazon_access_and_save(seed)
                    if not ok:
                        raise ValueError("amazon_verify_timeout")
                    candidates = resolve_marketplace_product_candidates(run.source_site or "amazon", brand, model, cfg, limit=10)
                if (run.source_site or "jd") == "jd" and candidate_err in {"jd_login_required", "jd_antibot_challenge"}:
                    ok = _ensure_jd_login_and_save(f"https://search.jd.com/Search?keyword={brand}%20{model}")
                    if ok:
                        candidates = resolve_marketplace_product_candidates(run.source_site or "jd", brand, model, cfg, limit=10)
                if not candidates:
                    raise ValueError(f"no_candidate_urls:{run.source_site or 'jd'}")

        html = ""
        specs_kv = {}
        page_fields = {}
        fetch_meta = {}
        chosen_url = None
        chosen_extracted = None

        last_exc: Optional[Exception] = None
        for u in candidates[:10]:
            if not u:
                continue
            try:
                try:
                    h, s, f, meta = fetch_html_with_specs(u, cfg)
                except Exception as e:
                    msg = str(e)
                    host = (urlparse(u).netloc or "").lower()
                    if "jd.com" in host and msg in {"jd_login_required", "jd_antibot_challenge", "jd_not_item_page"}:
                        ok = _ensure_jd_login_and_save(u)
                        if not ok:
                            raise ValueError("jd_login_timeout") from e
                        h, s, f, meta = fetch_html_with_specs(u, cfg)
                    elif "amazon." in host and msg == "amazon_antibot_challenge":
                        ok = _ensure_amazon_access_and_save(u)
                        if not ok:
                            raise ValueError("amazon_verify_timeout") from e
                        h, s, f, meta = fetch_html_with_specs(u, cfg)
                    elif msg == "cloudflare_turnstile":
                        ok = _ensure_cloudflare_access_and_save(u)
                        if not ok:
                            raise ValueError("cloudflare_verify_timeout") from e
                        h, s, f, meta = fetch_html_with_specs(u, cfg)
                    else:
                        raise

                ex = extract_from_html(h, u)
                if isinstance(meta, dict):
                    ex.meta = {**(ex.meta or {}), **{"fetch": meta}}

                if _looks_like_product_page(brand, model, ex, u):
                    html, specs_kv, page_fields, fetch_meta = h, s, f, meta
                    chosen_url = u
                    chosen_extracted = ex
                    break

                if chosen_url is None:
                    html, specs_kv, page_fields, fetch_meta = h, s, f, meta
                    chosen_url = u
                    chosen_extracted = ex
            except Exception as e:
                last_exc = e
                continue

        if not chosen_url and last_exc:
            raise last_exc
        if chosen_url:
            target_url = chosen_url
            run.product_url = chosen_url
            run.updated_at = datetime.utcnow()
            session.add(run)
            session.commit()
        run.page_html = html
        run.status = RunStatus.fetched
        run.updated_at = datetime.utcnow()
        session.add(run)
        session.commit()

        extracted = chosen_extracted or extract_from_html(html, target_url)
        if page_fields:
            t = page_fields.get("title")
            if isinstance(t, str) and t.strip():
                extracted.title = t.strip()
            b = page_fields.get("brand")
            if isinstance(b, str) and b.strip():
                extracted.brand = b.strip()
            bullets = page_fields.get("bullets")
            if isinstance(bullets, list):
                extracted.bullet_points = [str(x).strip() for x in bullets if isinstance(x, str) and x.strip()]
            slogan = page_fields.get("slogan")
            if isinstance(slogan, str) and slogan.strip():
                extracted.description = slogan.strip()
        if specs_kv:
            extracted.specs = specs_kv
            if not extracted.model:
                for k in ("型号", "商品型号", "产品型号", "货号", "SKU", "商品编号"):
                    v = specs_kv.get(k)
                    if v:
                        extracted.model = v
                        break
        if brand and not extracted.brand:
            extracted.brand = brand
        if model and not extracted.model:
            extracted.model = model
        run.page_extracted_json = _safe_json_dumps(extracted.model_dump())
        run.status = RunStatus.extracted
        run.updated_at = datetime.utcnow()
        session.add(run)
        session.commit()

        ai = None
        should_regen_ai = False
        if run.ai_normalized_json:
            try:
                ai_data = json.loads(run.ai_normalized_json)
                if isinstance(ai_data, dict) and isinstance(ai_data.get("meta"), dict):
                    note = ai_data["meta"].get("note")
                    err = ai_data["meta"].get("error")
                    if note == "ai_search_failed" or (isinstance(err, str) and err.startswith("missing_")):
                        should_regen_ai = True
                if not should_regen_ai and isinstance(ai_data, dict):
                    ai = ProductSchema(**ai_data)
                else:
                    ai = None
            except Exception:
                should_regen_ai = True
                ai = None

        if ai is None:
            ai_raw = None
            try:
                ai_raw = _ai_search_product(brand=brand, model=model, official_url=target_url, official_text=extracted.page_text)
                ai_obj = _parse_ai_payload(ai_raw, fallback_brand=brand, fallback_model=model)
            except Exception as e:
                ai_obj = ProductSchema(brand=brand or None, model=model or None, meta={"note": "ai_search_failed", "error": str(e)})

            run.ai_payload_json = ai_raw
            run.ai_normalized_json = _safe_json_dumps(ai_obj.model_dump())
            run.updated_at = datetime.utcnow()
            session.add(run)
            session.commit()
            ai = ai_obj
        page = ProductSchema(**json.loads(run.page_extracted_json))

        diff, score = compare(ai, page)
        run.diff_json = _safe_json_dumps(diff)
        run.score_json = _safe_json_dumps(score)
        run.status = RunStatus.compared
        run.updated_at = datetime.utcnow()
        session.add(run)
        session.commit()

    except Exception as e:
        run.status = RunStatus.failed
        msg = str(e)
        if msg == "url_not_match_source_site":
            msg = "手动填写的商品URL与所选渠道不匹配。请切换渠道，或填写该渠道下的商品链接。"
        if msg == "jd_antibot_challenge":
            msg = "京东触发了风控验证页（反爬）。请在执行时填写 Cookie Header，或提供已登录的 storage_state.json，再重试。"
        if msg == "jd_login_required":
            msg = "京东返回了登录页（需要登录态）。请在执行时填写 Cookie Header，或提供已登录的 storage_state.json，再重试。"
        if msg == "jd_not_item_page":
            msg = "京东未返回商品详情页（可能仍被重定向/风控）。请确认 storage_state.json 有效，并在浏览器里先能打开该商品页后再重试。"
        if msg == "jd_login_timeout":
            msg = "已弹出京东登录窗口，但在规定时间内未检测到可用登录态（可能未完成登录或仍触发风控）。请再次点击开始执行重试。"
        if msg.startswith("no_candidate_urls:"):
            site = msg.split(":", 1)[1] if ":" in msg else "jd"
            msg = f"未能在渠道 {site} 搜索到可用的商品链接（可能被风控/网络失败/搜索页面结构变化）。建议稍后重试，或手动填写商品URL。"
        if msg == "amazon_antibot_challenge":
            msg = "亚马逊触发了机器人验证（Robot Check/CAPTCHA），当前抓取被拦截。建议更换网络/降低频率，或手动提供可访问的商品URL重试。"
        if msg == "amazon_verify_timeout":
            msg = "已弹出亚马逊验证窗口，但在规定时间内未通过验证（仍是 Robot Check/继续购物/验证码页）。请再次点击开始执行重试。"
        if msg == "cloudflare_turnstile":
            msg = "目标站点触发了 Cloudflare/Turnstile 防护（出现 Turnstile check/Just a moment 页面），当前抓取无法继续。请更换来源站点或手动提供可访问的商品页URL。"
        if msg == "cloudflare_verify_timeout":
            msg = "已弹出站点验证窗口，但在规定时间内仍未通过 Cloudflare/Turnstile 校验。请降低频率/更换网络后重试，或换来源站点。"
        run.error_message = msg
        run.updated_at = datetime.utcnow()
        session.add(run)
        session.commit()

    return RedirectResponse(url=f"/runs/{run.id}", status_code=303)


@app.post("/runs/{run_id}/review")
def review_run(
    run_id: int,
    label: str = Form(...),
    tags: Optional[str] = Form(None),
    note: Optional[str] = Form(None),
    session: Session = Depends(get_db),
):
    run = session.get(ProductRun, run_id)
    if not run:
        return HTMLResponse("Not found", status_code=404)
    run.review_label = label
    run.review_tags = tags
    run.review_note = note
    run.updated_at = datetime.utcnow()
    session.add(run)
    session.commit()
    return RedirectResponse(url=f"/runs/{run.id}", status_code=303)

