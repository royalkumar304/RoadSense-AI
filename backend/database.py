"""Database configuration and session management for RoadSense AI."""
import os
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_DB_PATH = (PROJECT_ROOT / "data" / "roadsense.db").resolve()
DATABASE_URL = os.getenv("ROADSENSE_DB_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

if DATABASE_URL.startswith("sqlite:///"):
    sqlite_file = Path(DATABASE_URL.replace("sqlite:///", "", 1))
    if not sqlite_file.is_absolute():
        sqlite_file = (PROJECT_ROOT / sqlite_file).resolve()
        DATABASE_URL = f"sqlite:///{sqlite_file.as_posix()}"
    sqlite_file.parent.mkdir(parents=True, exist_ok=True)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db() -> Generator:
    """Provide a transactional database session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
