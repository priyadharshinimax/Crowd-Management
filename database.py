from contextlib import contextmanager
from typing import Generator

from sqlalchemy import Column, DateTime, Integer, String, Float, create_engine
from sqlalchemy import Column, DateTime, Integer, String, Float, Boolean, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
import datetime
import hashlib
import os
import secrets

# Create absolute path to data folder so it doesn't break depending on where you run it from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def _resolve_db_path() -> str:
    """Resolve SQLite path from env var or default to data/crowd_data.db."""
    configured = os.getenv("SQLITE_DB_PATH", "").strip()
    if configured:
        if os.path.isabs(configured):
            return configured
        return os.path.join(BASE_DIR, configured)
    return os.path.join(DATA_DIR, "crowd_data.db")


DB_PATH = _resolve_db_path()

SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class CrowdRecord(Base):
    __tablename__ = "crowd_records"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.now, index=True) # Using local laptop time
    count = Column(Integer, nullable=False)
    density = Column(String, nullable=False)
    prediction = Column(String, nullable=False)
    alert = Column(String, nullable=True)
    confidence = Column(Float, nullable=True)
    is_accurate = Column(Integer, nullable=False, default=0)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.datetime.now, index=True) # Using local laptop time
    username = Column(String, nullable=False, unique=True, index=True)
    password_hash = Column(String, nullable=False)
    password_salt = Column(String, nullable=False)
    role = Column(String, nullable=False, default="organizer")
    is_active = Column(Integer, nullable=False, default=1)

Base.metadata.create_all(bind=engine)
print(f"✓ Database initialized at: {DB_PATH}")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_session() -> Generator:
    """Context-managed database session for app/service layers."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_record(db, count: int, density: str, prediction: str, alert: str | None, confidence: float | None = None) -> CrowdRecord:
    """Create and persist a crowd detection record."""
    # Normalize to native Python int so SQLite always stores this as INTEGER.
    normalized_count = int(count)
    
    if not density:
        raise ValueError("density cannot be empty")
    if not prediction:
        raise ValueError("prediction cannot be empty")

    record = CrowdRecord(
        count=normalized_count,
        density=density,
        prediction=prediction,
        alert=alert,
        confidence=confidence,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_latest_record(db) -> CrowdRecord | None:
    return db.query(CrowdRecord).order_by(CrowdRecord.timestamp.desc()).first()


def get_recent_records(db, limit: int = 50) -> list[CrowdRecord]:
    return (
        db.query(CrowdRecord)
        .order_by(CrowdRecord.timestamp.desc())
        .limit(limit)
        .all()
    )


def get_record_count(db) -> int:
    """Get total number of records in database."""
    return db.query(CrowdRecord).count()


def verify_database():
    """Verify database connection and table creation."""
    try:
        with get_session() as db:
            count = get_record_count(db)
            print(f"✓ Database connection OK - {count} records found")
            return True
    except Exception as e:
        print(f"✗ Database error: {e}")
        return False


def _hash_password(password: str, salt_hex: str) -> str:
    """Return a PBKDF2-HMAC-SHA256 hash encoded as hex."""
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        120_000,
    )
    return derived.hex()


def create_user(db, username: str, password: str, role: str = "organizer") -> User:
    """Create user with salted password hash."""
    normalized_username = username.strip().lower()
    if not normalized_username:
        raise ValueError("username cannot be empty")
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    if role not in {"admin", "organizer"}:
        raise ValueError("role must be admin or organizer")

    exists = db.query(User).filter(User.username == normalized_username).first()
    if exists:
        raise ValueError("username already exists")

    salt_hex = secrets.token_hex(16)
    password_hash = _hash_password(password, salt_hex)
    user = User(
        username=normalized_username,
        password_hash=password_hash,
        password_salt=salt_hex,
        role=role,
        is_active=1,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_user_by_username(db, username: str) -> User | None:
    normalized_username = username.strip().lower()
    return db.query(User).filter(User.username == normalized_username).first()


def verify_user_password(user: User, password: str) -> bool:
    """Validate plaintext password against stored user hash."""
    candidate_hash = _hash_password(password, user.password_salt)
    return secrets.compare_digest(candidate_hash, user.password_hash)


def get_users(db, limit: int = 200) -> list[User]:
    return db.query(User).order_by(User.created_at.desc()).limit(limit).all()
