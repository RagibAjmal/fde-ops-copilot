from __future__ import annotations

import os
from collections.abc import Generator

from dotenv import load_dotenv
from sqlmodel import Session, create_engine

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://fde_admin:fde_dev_password@localhost:5432/fde_ops",
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    echo=False,
)


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped PostgreSQL session per request."""
    with Session(engine) as session:
        yield session