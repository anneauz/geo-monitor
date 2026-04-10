from __future__ import annotations

from sqlalchemy import inspect, text
from sqlmodel import Session, SQLModel, create_engine


def get_engine(db_url: str):
    return create_engine(db_url, echo=False)


def init_db(engine) -> None:
    SQLModel.metadata.create_all(engine)
    try:
        from app.models import ProductRun

        table_name = getattr(ProductRun, "__tablename__", None) or "productrun"
        inspector = inspect(engine)
        cols = {c["name"] for c in inspector.get_columns(table_name)}

        to_add = []
        if "query_brand" not in cols:
            to_add.append("query_brand VARCHAR")
        if "query_model" not in cols:
            to_add.append("query_model VARCHAR")
        if "official_url" not in cols:
            to_add.append("official_url VARCHAR")

        if to_add:
            with engine.begin() as conn:
                for col_def in to_add:
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_def}"))
    except Exception:
        pass


def get_session(engine):
    def _get_session():
        with Session(engine) as session:
            yield session

    return _get_session

