import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from bson import ObjectId
from fastapi import Depends, HTTPException, Response, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from motor.motor_asyncio import AsyncIOMotorDatabase
from passlib.context import CryptContext

from app.core.config import Settings, get_settings
from app.db.mongodb import get_database

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")

REFRESH_COOKIE_NAME = "refresh_token"


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def new_session_id() -> str:
    """Generate a unique session nonce stored on the user doc for server-side revocation."""
    return str(uuid.uuid4())


def _create_token(
    subject: str,
    token_type: str,
    session_id: str,
    settings: Settings,
    extra_claims: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Create a JWT with NO 'exp' claim so it remains valid until the user signs out
    or signs in again (which rotates/clears active_session_id in MongoDB).
    """
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "sub": subject,
        "type": token_type,
        "sid": session_id,
        "iat": int(now.timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def create_access_token(
    user_id: str,
    session_id: str,
    settings: Optional[Settings] = None,
) -> str:
    cfg = settings or get_settings()
    return _create_token(
        subject=user_id,
        token_type="access",
        session_id=session_id,
        settings=cfg,
    )


def create_refresh_token(
    user_id: str,
    session_id: str,
    settings: Optional[Settings] = None,
) -> str:
    cfg = settings or get_settings()
    return _create_token(
        subject=user_id,
        token_type="refresh",
        session_id=session_id,
        settings=cfg,
    )


def decode_token(token: str, expected_type: str, settings: Optional[Settings] = None) -> Dict[str, Any]:
    cfg = settings or get_settings()
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token,
            cfg.JWT_SECRET_KEY,
            algorithms=[cfg.JWT_ALGORITHM],
            options={"verify_exp": False},
        )
    except JWTError as exc:
        raise credentials_exception from exc

    subject = payload.get("sub")
    token_type = payload.get("type")
    if not subject or token_type != expected_type:
        raise credentials_exception
    return payload


PERSISTENT_COOKIE_MAX_AGE_SECONDS = 10 * 365 * 24 * 60 * 60  # 10 years (revoked on logout/re-login)


def set_refresh_cookie(response: Response, refresh_token: str, settings: Settings) -> None:
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        max_age=PERSISTENT_COOKIE_MAX_AGE_SECONDS,
        path="/api/v1/auth",
    )


def clear_refresh_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        path="/api/v1/auth",
    )


def serialize_user_public(user_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Return user fields safe for API responses (never includes password_hash)."""
    return {
        "id": str(user_doc["_id"]),
        "email": user_doc["email"],
        "name": user_doc["name"],
        "created_at": user_doc["created_at"],
    }


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncIOMotorDatabase = Depends(get_database),
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    payload = decode_token(token, expected_type="access", settings=settings)
    user_id = payload["sub"]

    if not ObjectId.is_valid(user_id):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = await db["users"].find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    active_session_id = user.get("active_session_id")
    token_session_id = payload.get("sid")
    if not active_session_id or token_session_id != active_session_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been invalidated. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
