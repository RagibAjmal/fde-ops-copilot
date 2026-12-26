from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jwt import PyJWKClient
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from database import engine, get_session
from models import User

load_dotenv()

logger = logging.getLogger("fde_ops_copilot.auth")

UserRole = Literal["viewer", "engineer", "admin"]
DocAccessRole = Literal["public", "engineering", "admin"]

VALID_ACCESS_ROLES: tuple[str, ...] = ("public", "engineering", "admin")

# Role hierarchy: which document access_role tags each user role is allowed to read
ROLE_ACCESS_MAP: dict[str, list[str]] = {
    "viewer": ["public"],
    "engineer": ["public", "engineering"],
    "admin": ["public", "engineering", "admin"],
}

AUTH_MODE = os.getenv("AUTH_MODE", "local").strip().lower()  # "local" | "oidc"
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

# Recommended Argon2 password hasher from pwdlib
password_hash = PasswordHash.recommended()

# Powers FastAPI's Bearer extraction + Swagger UI's Authorize button
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")

# Lazy-initialized JWKS client for enterprise OIDC/SSO (Entra ID / Okta / Auth0)
_jwks_client: PyJWKClient | None = None


class AuthenticatedUser(BaseModel):
    username: str
    full_name: str
    role: UserRole
    disabled: bool = False
    auth_mode: str = "local"
    allowed_doc_roles: list[str] = Field(default_factory=list)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    role: UserRole
    allowed_doc_roles: list[str]


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9._-]+$")
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=1, max_length=100)
    role: UserRole = "viewer"


def _get_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret:
        logger.warning(
            "JWT_SECRET_KEY is not set in .env; using insecure dev fallback. "
            "Set JWT_SECRET_KEY before deploying!"
        )
        return "dev-only-insecure-secret-change-me-in-env"
    return secret


def _get_jwks_client() -> PyJWKClient:
    global _jwks_client
    if _jwks_client is None:
        jwks_url = os.getenv("OIDC_JWKS_URL", "").strip()
        if not jwks_url:
            raise RuntimeError("OIDC_JWKS_URL must be set when AUTH_MODE=oidc.")
        _jwks_client = PyJWKClient(jwks_url, cache_keys=True)
    return _jwks_client


def allowed_doc_roles_for(role: str) -> list[str]:
    return list(ROLE_ACCESS_MAP.get(role, ["public"]))


def validate_doc_access_role(access_role: str) -> str:
    cleaned = access_role.strip().lower()
    if cleaned not in VALID_ACCESS_ROLES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Invalid access_role '{access_role}'. "
                f"Must be one of: {', '.join(VALID_ACCESS_ROLES)}."
            ),
        )
    return cleaned


def _to_authenticated_user(user: User) -> AuthenticatedUser:
    role: UserRole = user.role if user.role in ROLE_ACCESS_MAP else "viewer"  # type: ignore[assignment]
    return AuthenticatedUser(
        username=user.username,
        full_name=user.full_name,
        role=role,
        disabled=user.disabled,
        auth_mode="local",
        allowed_doc_roles=allowed_doc_roles_for(role),
    )


def seed_demo_users() -> None:
    """
    Seed 3 local dev accounts into Postgres (only in AUTH_MODE=local).
    Assumes Alembic migrations (`alembic upgrade head`) have already created `users`.
    """
    if AUTH_MODE != "local":
        logger.info("AUTH_MODE=%s; skipping local demo user seeding.", AUTH_MODE)
        return

    demo_users = [
        ("viewer", "Ops Viewer", "viewer", "viewer123"),
        ("engineer", "SRE Engineer", "engineer", "engineer123"),
        ("admin", "Platform Admin", "admin", "admin123"),
    ]

    seeded = 0
    with Session(engine) as session:
        for username, full_name, role, raw_pw in demo_users:
            existing = session.exec(select(User).where(User.username == username)).first()
            if existing is None:
                session.add(
                    User(
                        username=username,
                        full_name=full_name,
                        role=role,
                        hashed_password=password_hash.hash(raw_pw),
                        disabled=False,
                    )
                )
                seeded += 1
        session.commit()

    logger.info("Postgres auth ready (AUTH_MODE=local, newly seeded demo users: %d)", seeded)


def create_user(session: Session, req: CreateUserRequest) -> AuthenticatedUser:
    existing = session.exec(select(User).where(User.username == req.username)).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"User '{req.username}' already exists.",
        )

    db_user = User(
        username=req.username,
        full_name=req.full_name,
        role=req.role,
        hashed_password=password_hash.hash(req.password),
        disabled=False,
    )
    session.add(db_user)
    session.commit()
    session.refresh(db_user)
    return _to_authenticated_user(db_user)


def authenticate_user(
    session: Session, username: str, password: str
) -> AuthenticatedUser | None:
    db_user = session.exec(select(User).where(User.username == username)).first()
    if db_user is None:
        return None
    if not password_hash.verify(password, db_user.hashed_password):
        return None
    return _to_authenticated_user(db_user)


def create_access_token(
    user: AuthenticatedUser,
    expires_minutes: int | None = None,
) -> tuple[str, int]:
    mins = expires_minutes or JWT_EXPIRE_MINUTES
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=mins)
    payload = {
        "sub": user.username,
        "role": user.role,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    token = jwt.encode(payload, _get_jwt_secret(), algorithm=JWT_ALGORITHM)
    return token, mins * 60


def _verify_oidc_token(token: str) -> AuthenticatedUser:
    """Enterprise SSO path: verify RS256 JWT against Entra ID / Okta public JWKS."""
    signing_key = _get_jwks_client().get_signing_key_from_jwt(token)
    payload = jwt.decode(
        token,
        signing_key.key,
        algorithms=["RS256"],
        audience=os.getenv("OIDC_AUDIENCE") or None,
        issuer=os.getenv("OIDC_ISSUER") or None,
    )
    roles = [str(r).lower() for r in payload.get("roles", [])]
    role: UserRole = (
        "admin" if "admin" in roles else ("engineer" if "engineer" in roles else "viewer")
    )
    username = str(payload.get("preferred_username") or payload.get("sub") or "sso-user")
    full_name = str(payload.get("name") or username)
    return AuthenticatedUser(
        username=username,
        full_name=full_name,
        role=role,
        disabled=False,
        auth_mode="oidc",
        allowed_doc_roles=allowed_doc_roles_for(role),
    )


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    session: Annotated[Session, Depends(get_session)],
) -> AuthenticatedUser:
    """Validate Bearer JWT (local HS256 or enterprise OIDC RS256) and return active user."""
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if AUTH_MODE == "oidc":
        try:
            return _verify_oidc_token(token)
        except (InvalidTokenError, RuntimeError):
            raise credentials_exc

    try:
        payload = jwt.decode(token, _get_jwt_secret(), algorithms=[JWT_ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise credentials_exc
    except InvalidTokenError:
        raise credentials_exc

    db_user = session.exec(select(User).where(User.username == str(username))).first()
    if db_user is None:
        raise credentials_exc
    if db_user.disabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled.",
        )
    return _to_authenticated_user(db_user)


def require_roles(*allowed_roles: UserRole):
    """FastAPI RBAC dependency factory: e.g. Depends(require_roles('engineer', 'admin'))."""

    async def _role_checker(
        current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    ) -> AuthenticatedUser:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Role '{current_user.role}' is not permitted for this action. "
                    f"Required: {', '.join(allowed_roles)}."
                ),
            )
        return current_user

    return _role_checker