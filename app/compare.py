from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from app.schema import ProductSchema


@dataclass
class Finding:
    kind: str  # field_mismatch / semantic / quality / missing
    field: str
    severity: str  # low / medium / high
    message: str
    evidence: Dict[str, Any]


def _norm_text(s: Optional[str]) -> str:
    if not s:
        return ""
    return " ".join(s.strip().split())


def _sim(a: Optional[str], b: Optional[str]) -> float:
    a2, b2 = _norm_text(a), _norm_text(b)
    if not a2 and not b2:
        return 1.0
    if not a2 or not b2:
        return 0.0
    return fuzz.token_set_ratio(a2, b2) / 100.0


def _iter_policy_hits(text: str) -> List[Dict[str, Any]]:
    t = _norm_text(text)
    if not t:
        return []

    rules: List[Dict[str, Any]] = [
        {
            "category": "极限词/夸大宣传",
            "severity": "medium",
            "patterns": [
                r"(全网|全行业|全国|全平台|全渠道)(最|第一)",
                r"史上(最|第一)",
                r"(最)(好|佳|强|优|高|低|快|省|值|新|全)",
                r"顶级|天花板|王者|No\.?1|NO\.?1",
                r"100%|百分之百|绝对(有效|靠谱|正品)",
            ],
        },
        {
            "category": "虚假对比/绝对优势",
            "severity": "medium",
            "patterns": [
                r"比.+更(好|强|快|省|稳|安全|耐用|专业|有效)",
                r"远超|秒杀|碾压|吊打|完胜|领先(同类|竞品|行业)",
                r"超越(同类|竞品|行业)|对标(苹果|华为|戴森|索尼|三星)",
            ],
        },
        {
            "category": "资质/认证承诺",
            "severity": "medium",
            "patterns": [
                r"官方授权|唯一授权|官方认证|权威认证|国家认证",
                r"专利(技术|认证)?|发明专利|国家专利",
                r"FDA认证|CE认证|ISO\d+|SGS认证|3C认证",
                r"(终身|永久)(质保|保修)|包过|包赔|包退",
            ],
        },
        {
            "category": "医疗功效/治疗宣称",
            "severity": "high",
            "patterns": [
                r"治疗|治愈|根治|药用|药效|疗效|临床验证",
                r"抗癌|防癌|消炎|抗炎|抗菌|杀菌|止痛",
                r"降糖|降压|降脂|溶栓|通血管",
                r"减肥|瘦身|丰胸|祛斑|祛痘|脱发|生发",
                r"无副作用|零副作用|不复发",
            ],
        },
    ]

    hits: List[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for rule in rules:
        for pat in rule["patterns"]:
            for m in re.finditer(pat, t, flags=re.IGNORECASE):
                s = m.group(0)
                key = (rule["category"], s.lower())
                if key in seen:
                    continue
                seen.add(key)
                span0 = max(0, m.start() - 18)
                span1 = min(len(t), m.end() + 18)
                hits.append(
                    {
                        "category": rule["category"],
                        "severity": rule["severity"],
                        "match": s,
                        "context": t[span0:span1],
                    }
                )
                if len(hits) >= 12:
                    return hits
    return hits


def compare(ai: ProductSchema, page: ProductSchema) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    findings: List[Finding] = []

    # 1) Field-level consistency
    title_sim = _sim(ai.title, page.title)
    if title_sim < 0.85:
        findings.append(
            Finding(
                kind="field_mismatch",
                field="title",
                severity="high" if title_sim < 0.6 else "medium",
                message="标题相似度偏低（AI生成与发布页不一致）",
                evidence={"ai": ai.title, "page": page.title, "similarity": title_sim},
            )
        )

    # Brand/model: if AI has it but page missing, flag as missing; if both exist but differ, mismatch.
    for field in ["brand", "model"]:
        av = getattr(ai, field)
        pv = getattr(page, field)
        if av and not pv:
            findings.append(
                Finding(
                    kind="missing",
                    field=field,
                    severity="low",
                    message=f"发布页未抽取到 {field}（AI侧有值）",
                    evidence={"ai": av, "page": pv},
                )
            )
        elif av and pv:
            sim = _sim(av, pv)
            if sim < 0.9:
                findings.append(
                    Finding(
                        kind="field_mismatch",
                        field=field,
                        severity="medium",
                        message=f"{field} 不一致",
                        evidence={"ai": av, "page": pv, "similarity": sim},
                    )
                )

    # 2) Semantic/entity consistency (MVP: description similarity)
    page_semantic_text = " ".join(
        s
        for s in [
            page.title or "",
            page.description or "",
            "；".join(page.bullet_points or []),
            "；".join(f"{k}:{v}" for k, v in (page.specs or {}).items()),
        ]
        if s
    )
    if not page_semantic_text:
        page_semantic_text = (page.page_text or "")[:2000]

    desc_sim = _sim(ai.description, page_semantic_text)
    if ai.description and desc_sim < 0.55:
        findings.append(
            Finding(
                kind="semantic",
                field="description",
                severity="medium",
                message="AI详情文案与发布页文本整体相似度偏低（可能存在关键信息偏差）",
                evidence={"similarity": desc_sim},
            )
        )

    # 3) GEO quality & compliance (MVP: simple heuristics)
    policy_sources: List[Tuple[str, Optional[str]]] = [
        ("ai.title", ai.title),
        ("ai.description", ai.description),
        ("page.title", page.title),
        ("page.description", page.description),
        ("page.bullets", "；".join(page.bullet_points or [])),
        ("page.specs", "；".join(f"{k}:{v}" for k, v in (page.specs or {}).items())),
    ]
    for src_field, src_text in policy_sources:
        if not src_text:
            continue
        for h in _iter_policy_hits(src_text):
            findings.append(
                Finding(
                    kind="policy",
                    field=src_field,
                    severity=h["severity"],
                    message=f"{h['category']}：命中“{h['match']}”",
                    evidence={"match": h["match"], "context": h["context"]},
                )
            )

    # Scoring
    field_score = max(0.0, min(1.0, title_sim))
    semantic_score = 1.0 if not ai.description else max(0.0, min(1.0, desc_sim))

    # Quality starts from 1.0, reduce per finding kinds
    geo_score = 1.0
    for f in findings:
        if f.kind != "policy":
            continue
        if f.severity == "high":
            geo_score -= 0.22
        elif f.severity == "medium":
            geo_score -= 0.12
        else:
            geo_score -= 0.06
    geo_score = max(0.0, min(1.0, geo_score))

    overall = 0.5 * field_score + 0.25 * semantic_score + 0.25 * geo_score

    diff = {
        "findings": [
            {
                "kind": f.kind,
                "field": f.field,
                "severity": f.severity,
                "message": f.message,
                "evidence": f.evidence,
            }
            for f in findings
        ]
    }

    score = {
        "overall": round(overall * 100, 1),
        "field_consistency": round(field_score * 100, 1),
        "semantic_consistency": round(semantic_score * 100, 1),
        "geo_quality_policy": round(geo_score * 100, 1),
        "finding_count": len(findings),
    }

    return diff, score

