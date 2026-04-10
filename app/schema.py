from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ProductSchema(BaseModel):
    # Identifiers
    sku_id: Optional[str] = None
    external_id: Optional[str] = None  # e.g., taobao itemId if found

    # Core fields
    title: Optional[str] = None
    brand: Optional[str] = None
    model: Optional[str] = None

    price: Optional[float] = None
    currency: Optional[str] = "CNY"

    category: Optional[str] = None

    # Structured attributes
    attributes: Dict[str, str] = Field(default_factory=dict)
    specs: Dict[str, str] = Field(default_factory=dict)

    bullet_points: List[str] = Field(default_factory=list)
    description: Optional[str] = None

    # Raw text snapshot for semantic checks
    page_text: Optional[str] = None

    # Provenance / confidence (MVP: free-form)
    meta: Dict[str, Any] = Field(default_factory=dict)

