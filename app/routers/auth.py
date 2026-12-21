from datetime import datetime, timezone
from typing import Any, Dict

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError

from app.core.config import Settings, get_settings
from app.core.limiter import limiter
from app.core.security import (
    REFRESH_COOKIE_NAME,
    clear_refresh_cookie,
    create_access_token,
    create_refresh_token,
    decode_token,
    get_current_user,
    hash_password,
    new_session_id,
    serialize_user_public,
    set_refresh_cookie,
    verify_password,
)
from app.db.mongodb import get_database
from app.schemas.auth import (
    LoginRequest,
    MessageResponse,
    RegisterRequest,
    TokenResponse,
    UserPublic,
)

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("5/minute")
async def register(
    request: Request,
    response: Response,
    payload: RegisterRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
    settings: Settings = Depends(get_settings),
):
    normalized_email = payload.email.lower()
    existing = await db["users"].find_one({"email": normalized_email})
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    session_id = new_session_id()
    user_doc: Dict[str, Any] = {
        "email": normalized_email,
        "name": payload.name,
        "password_hash": hash_password(payload.password),
        "active_session_id": session_id,
        "created_at": datetime.now(timezone.utc),
    }

    try:
        result = await db["users"].insert_one(user_doc)
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    user_doc["_id"] = result.inserted_id
    user_id = str(result.inserted_id)

    access_token = create_access_token(user_id=user_id, session_id=session_id, settings=settings)
    refresh_token = create_refresh_token(user_id=user_id, session_id=session_id, settings=settings)
    set_refresh_cookie(response, refresh_token, settings)

    return TokenResponse(
        access_token=access_token,
        expires_in=None,
        user=UserPublic(**serialize_user_public(user_doc)),
    )


@router.post("/login", response_model=TokenResponse)
@limiter.limit("10/minute")
async def login(
    request: Request,
    response: Response,
    payload: LoginRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
    settings: Settings = Depends(get_settings),
):
    normalized_email = payload.email.lower()
    user = await db["users"].find_one({"email": normalized_email})
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Rotate active_session_id so any previously issued token is invalidated on re-login
    session_id = new_session_id()
    await db["users"].update_one(
        {"_id": user["_id"]},
        {"$set": {"active_session_id": session_id}},
    )

    user_id = str(user["_id"])
    access_token = create_access_token(user_id=user_id, session_id=session_id, settings=settings)
    refresh_token = create_refresh_token(user_id=user_id, session_id=session_id, settings=settings)
    set_refresh_cookie(response, refresh_token, settings)

    return TokenResponse(
        access_token=access_token,
        expires_in=None,
        user=UserPublic(**serialize_user_public(user)),
    )


@router.post("/refresh", response_model=TokenResponse)
@limiter.limit("20/minute")
async def refresh_access_token(
    request: Request,
    response: Response,
    db: AsyncIOMotorDatabase = Depends(get_database),
    settings: Settings = Depends(get_settings),
):
    refresh_token = request.cookies.get(REFRESH_COOKIE_NAME)
    if not refresh_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token missing.",
        )

    token_payload = decode_token(refresh_token, expected_type="refresh", settings=settings)
    user_id = token_payload["sub"]

    if not ObjectId.is_valid(user_id):
        clear_refresh_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token.",
        )

    user = await db["users"].find_one({"_id": ObjectId(user_id)})
    if not user:
        clear_refresh_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found.",
        )

    active_session_id = user.get("active_session_id")
    if not active_session_id or token_payload.get("sid") != active_session_id:
        clear_refresh_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been invalidated. Please sign in again.",
        )

    new_access_token = create_access_token(
        user_id=user_id, session_id=active_session_id, settings=settings
    )
    new_refresh_token = create_refresh_token(
        user_id=user_id, session_id=active_session_id, settings=settings
    )
    set_refresh_cookie(response, new_refresh_token, settings)

    return TokenResponse(
        access_token=new_access_token,
        expires_in=None,
        user=UserPublic(**serialize_user_public(user)),
    )


@router.post("/logout", response_model=MessageResponse)
@limiter.limit("20/minute")
async def logout(
    request: Request,
    response: Response,
    db: AsyncIOMotorDatabase = Depends(get_database),
    settings: Settings = Depends(get_settings),
):
    # Revoke active session via either Bearer access token or refresh cookie
    auth_header = request.headers.get("Authorization", "")
    user_id: str | None = None

    if auth_header.startswith("Bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        try:
            payload = decode_token(token, expected_type="access", settings=settings)
            user_id = payload.get("sub")
        except HTTPException:
            pass

    if not user_id:
        refresh_token = request.cookies.get(REFRESH_COOKIE_NAME)
        if refresh_token:
            try:
                payload = decode_token(refresh_token, expected_type="refresh", settings=settings)
                user_id = payload.get("sub")
            except HTTPException:
                pass

    if user_id and ObjectId.is_valid(user_id):
        await db["users"].update_one(
            {"_id": ObjectId(user_id)},
            {"$set": {"active_session_id": None}},
        )

    clear_refresh_cookie(response, settings)
    return MessageResponse(message="Logged out successfully.")


@router.get("/me", response_model=UserPublic)
@limiter.limit("60/minute")
async def get_me(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return UserPublic(**serialize_user_public(current_user))
