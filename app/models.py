from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from sqlmodel import Field, SQLModel


class RunStatus(str, Enum):
    pending = "pending"
    fetched = "fetched"
    extracted = "extracted"
    compared = "compared"
    failed = "failed"


class ProductRun(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)

    created_at: datetime = Field(default_factory=datetime.utcnow, index=True)
    updated_at: datetime = Field(default_factory=datetime.utcnow, index=True)

    source_site: str = Field(default="taobao", index=True)
    product_url: str = Field(index=True)
    query_brand: Optional[str] = Field(default=None, index=True)
    query_model: Optional[str] = Field(default=None, index=True)
    official_url: Optional[str] = None

    ai_payload_json: Optional[str] = None  # raw JSON string uploaded
    ai_normalized_json: Optional[str] = None  # normalized ProductSchema JSON

    page_html: Optional[str] = None
    page_extracted_json: Optional[str] = None  # extracted ProductSchema JSON

    diff_json: Optional[str] = None
    score_json: Optional[str] = None

    status: RunStatus = Field(default=RunStatus.pending, index=True)
    error_message: Optional[str] = None

    review_label: Optional[str] = Field(default=None, index=True)  # ok / bad / unsure
    review_tags: Optional[str] = None  # comma-separated tags for MVP
    review_note: Optional[str] = None

