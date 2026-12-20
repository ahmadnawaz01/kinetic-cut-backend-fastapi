import math
import uuid
from datetime import date as date_cls, datetime, timezone
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import DESCENDING

from app.core.config import Settings, get_settings
from app.core.security import get_current_user
from app.db.mongodb import get_database
from app.schemas.log import (
    ConfirmLogRequest,
    DailyLogResponse,
    LogEntryResponse,
    PaginatedHistoryResponse,
    ParseMealPreviewResponse,
    ParseTextRequest,
)
from app.services.gemini_service import (
    normalize_audio_mime_type,
    parse_meal_text,
    transcribe_audio,
)

router = APIRouter(prefix="/logs", tags=["Meal Logs"])


def _serialize_daily_log(doc: Dict[str, Any]) -> DailyLogResponse:
    entries = [LogEntryResponse(**entry) for entry in doc.get("entries", [])]
    return DailyLogResponse(
        id=str(doc["_id"]),
        user_id=doc["user_id"],
        date=doc["date"],
        entries=entries,
        total_calories=round(float(doc.get("total_calories", 0.0)), 1),
        day_deficit=(
            round(float(doc["day_deficit"]), 1)
            if doc.get("day_deficit") is not None
            else None
        ),
        created_at=doc["created_at"],
        updated_at=doc["updated_at"],
    )


async def _get_active_goal_tdee(db: AsyncIOMotorDatabase, user_id: str) -> Optional[float]:
    goal = await db["goals"].find_one({"user_id": user_id, "is_active": True}, {"tdee": 1})
    return float(goal["tdee"]) if goal and goal.get("tdee") is not None else None


@router.post("/parse-voice", response_model=ParseMealPreviewResponse)
async def parse_voice_meal(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
):
    del current_user  # Auth enforced by dependency

    normalized_mime = normalize_audio_mime_type(file.content_type)
    if normalized_mime is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported audio MIME type: {file.content_type!r}. "
                "Supported formats: audio/webm, audio/mp4, audio/aac, audio/m4a, audio/wav, audio/ogg."
            ),
        )

    # Read up to max_bytes + 1 to enforce size limit without buffering unbounded uploads
    max_bytes = settings.MAX_AUDIO_UPLOAD_BYTES
    audio_bytes = await file.read(max_bytes + 1)
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )
    if len(audio_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio file exceeds the maximum allowed size of 10 MB.",
        )

    raw_text = await transcribe_audio(audio_bytes=audio_bytes, mime_type=normalized_mime)
    parsed_meal = await parse_meal_text(raw_text)
    return ParseMealPreviewResponse(raw_text=raw_text, parsed_meal=parsed_meal)


@router.post("/parse-text", response_model=ParseMealPreviewResponse)
async def parse_text_meal(
    payload: ParseTextRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    del current_user  # Auth enforced by dependency

    parsed_meal = await parse_meal_text(payload.text)
    return ParseMealPreviewResponse(raw_text=payload.text, parsed_meal=parsed_meal)


@router.post("/confirm", response_model=DailyLogResponse, status_code=status.HTTP_201_CREATED)
async def confirm_meal_log(
    payload: ConfirmLogRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    user_id = str(current_user["_id"])
    now = datetime.now(timezone.utc)

    entry: Dict[str, Any] = {
        "entry_id": str(uuid.uuid4()),
        "source": payload.source,
        "raw_text": payload.raw_text,
        "items": [item.model_dump() for item in payload.items],
        "calories": round(float(payload.calories), 1),
        "protein_g": round(float(payload.protein_g), 1),
        "carbs_g": round(float(payload.carbs_g), 1),
        "fat_g": round(float(payload.fat_g), 1),
        "created_at": now,
    }

    existing_doc = await db["daily_logs"].find_one({"user_id": user_id, "date": payload.date})
    active_tdee = await _get_active_goal_tdee(db, user_id)

    if existing_doc is None:
        total_calories = round(entry["calories"], 1)
        day_deficit = round(active_tdee - total_calories, 1) if active_tdee is not None else None
        new_doc: Dict[str, Any] = {
            "user_id": user_id,
            "date": payload.date,
            "entries": [entry],
            "total_calories": total_calories,
            "day_deficit": day_deficit,
            "created_at": now,
            "updated_at": now,
        }
        result = await db["daily_logs"].insert_one(new_doc)
        new_doc["_id"] = result.inserted_id
        return _serialize_daily_log(new_doc)

    updated_entries = list(existing_doc.get("entries", [])) + [entry]
    total_calories = round(sum(float(e.get("calories", 0.0)) for e in updated_entries), 1)
    day_deficit = round(active_tdee - total_calories, 1) if active_tdee is not None else None

    await db["daily_logs"].update_one(
        {"_id": existing_doc["_id"], "user_id": user_id},
        {
            "$set": {
                "entries": updated_entries,
                "total_calories": total_calories,
                "day_deficit": day_deficit,
                "updated_at": now,
            }
        },
    )
    updated_doc = await db["daily_logs"].find_one({"_id": existing_doc["_id"], "user_id": user_id})
    return _serialize_daily_log(updated_doc)  # type: ignore[arg-type]


@router.get("/history", response_model=PaginatedHistoryResponse)
async def get_logs_history(
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    user_id = str(current_user["_id"])
    query = {"user_id": user_id}

    total = await db["daily_logs"].count_documents(query)
    skip = (page - 1) * limit
    cursor = db["daily_logs"].find(query).sort("date", DESCENDING).skip(skip).limit(limit)
    docs = await cursor.to_list(length=limit)

    total_pages = math.ceil(total / limit) if total > 0 else 0
    return PaginatedHistoryResponse(
        page=page,
        limit=limit,
        total=total,
        total_pages=total_pages,
        items=[_serialize_daily_log(doc) for doc in docs],
    )


@router.delete("/{log_date}/entries/{entry_id}", response_model=DailyLogResponse)
async def delete_log_entry(
    log_date: str,
    entry_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    try:
        date_cls.fromisoformat(log_date)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Date must be a valid calendar date in YYYY-MM-DD format.",
        ) from exc

    user_id = str(current_user["_id"])
    existing_doc = await db["daily_logs"].find_one({"user_id": user_id, "date": log_date})
    if not existing_doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Daily log not found for the specified date.",
        )

    entries = existing_doc.get("entries", [])
    remaining_entries = [e for e in entries if e.get("entry_id") != entry_id]
    if len(remaining_entries) == len(entries):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Log entry not found.",
        )

    active_tdee = await _get_active_goal_tdee(db, user_id)
    total_calories = round(sum(float(e.get("calories", 0.0)) for e in remaining_entries), 1)
    day_deficit = round(active_tdee - total_calories, 1) if active_tdee is not None else None
    now = datetime.now(timezone.utc)

    await db["daily_logs"].update_one(
        {"_id": existing_doc["_id"], "user_id": user_id},
        {
            "$set": {
                "entries": remaining_entries,
                "total_calories": total_calories,
                "day_deficit": day_deficit,
                "updated_at": now,
            }
        },
    )
    updated_doc = await db["daily_logs"].find_one({"_id": existing_doc["_id"], "user_id": user_id})
    return _serialize_daily_log(updated_doc)  # type: ignore[arg-type]
