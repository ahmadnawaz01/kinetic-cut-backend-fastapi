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
    ActivityConfirmRequest,
    ActivityEntry,
    ConfirmLogRequest,
    DailyLogResponse,
    LogEntryResponse,
    PaginatedHistoryResponse,
    ParseActivityResponse,
    ParseMealPreviewResponse,
    ParseTextRequest,
)
from app.services.gemini_service import (
    normalize_audio_mime_type,
    parse_activity_text,
    parse_meal_text,
    transcribe_audio,
)
from app.services.math_engine import calculate_day_deficit

router = APIRouter(prefix="/logs", tags=["Meal & Activity Logs"])


def _serialize_daily_log(doc: Dict[str, Any]) -> DailyLogResponse:
    entries = [LogEntryResponse(**entry) for entry in doc.get("entries", [])]
    activity_entries = [ActivityEntry(**entry) for entry in doc.get("activity_entries", [])]
    return DailyLogResponse(
        id=str(doc["_id"]),
        user_id=doc["user_id"],
        date=doc["date"],
        entries=entries,
        total_calories=round(float(doc.get("total_calories", 0.0)), 1),
        activity_entries=activity_entries,
        total_calories_burned=round(float(doc.get("total_calories_burned", 0.0)), 1),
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


async def _get_active_goal_weight_kg(db: AsyncIOMotorDatabase, user_id: str) -> Optional[float]:
    goal = await db["goals"].find_one(
        {"user_id": user_id, "is_active": True},
        {"current_weight_kg": 1},
    )
    return (
        float(goal["current_weight_kg"])
        if goal and goal.get("current_weight_kg") is not None
        else None
    )


async def _validate_and_read_audio(file: UploadFile, settings: Settings) -> tuple[bytes, str]:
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
    return audio_bytes, normalized_mime


def _validate_log_date_param(log_date: str) -> None:
    try:
        date_cls.fromisoformat(log_date)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Date must be a valid calendar date in YYYY-MM-DD format.",
        ) from exc


# ---------------------------------------------------------------------------
# Meal Logging (Two-Step Parse & Confirm)
# ---------------------------------------------------------------------------


@router.post("/parse-voice", response_model=ParseMealPreviewResponse)
async def parse_voice_meal(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
):
    del current_user  # Auth enforced by dependency

    audio_bytes, normalized_mime = await _validate_and_read_audio(file, settings)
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
        total_calories_burned = 0.0
        day_deficit = (
            calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
            if active_tdee is not None
            else None
        )
        new_doc: Dict[str, Any] = {
            "user_id": user_id,
            "date": payload.date,
            "entries": [entry],
            "total_calories": total_calories,
            "activity_entries": [],
            "total_calories_burned": total_calories_burned,
            "day_deficit": day_deficit,
            "created_at": now,
            "updated_at": now,
        }
        result = await db["daily_logs"].insert_one(new_doc)
        new_doc["_id"] = result.inserted_id
        return _serialize_daily_log(new_doc)

    updated_entries = list(existing_doc.get("entries", [])) + [entry]
    total_calories = round(sum(float(e.get("calories", 0.0)) for e in updated_entries), 1)
    total_calories_burned = round(float(existing_doc.get("total_calories_burned", 0.0)), 1)
    day_deficit = (
        calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
        if active_tdee is not None
        else None
    )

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


# ---------------------------------------------------------------------------
# Activity Logging (Two-Step Parse & Confirm)
# ---------------------------------------------------------------------------


@router.post("/activity/parse-voice", response_model=ParseActivityResponse)
async def parse_voice_activity(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
    settings: Settings = Depends(get_settings),
):
    user_id = str(current_user["_id"])
    audio_bytes, normalized_mime = await _validate_and_read_audio(file, settings)
    raw_text = await transcribe_audio(audio_bytes=audio_bytes, mime_type=normalized_mime)
    weight_kg = await _get_active_goal_weight_kg(db, user_id)
    parsed_activity = await parse_activity_text(raw_text, weight_kg=weight_kg)
    return ParseActivityResponse(raw_text=raw_text, parsed_activity=parsed_activity)


@router.post("/activity/parse-text", response_model=ParseActivityResponse)
async def parse_text_activity(
    payload: ParseTextRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    user_id = str(current_user["_id"])
    weight_kg = await _get_active_goal_weight_kg(db, user_id)
    parsed_activity = await parse_activity_text(payload.text, weight_kg=weight_kg)
    return ParseActivityResponse(raw_text=payload.text, parsed_activity=parsed_activity)


@router.post("/activity/confirm", response_model=DailyLogResponse, status_code=status.HTTP_201_CREATED)
async def confirm_activity_log(
    payload: ActivityConfirmRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    user_id = str(current_user["_id"])
    now = datetime.now(timezone.utc)

    activity_entry: Dict[str, Any] = {
        "activity_id": str(uuid.uuid4()),
        "source": payload.source,
        "raw_text": payload.raw_text,
        "activities": [item.model_dump() for item in payload.activities],
        "calories_burned": round(float(payload.calories_burned), 1),
        "created_at": now,
    }

    existing_doc = await db["daily_logs"].find_one({"user_id": user_id, "date": payload.date})
    active_tdee = await _get_active_goal_tdee(db, user_id)

    if existing_doc is None:
        total_calories = 0.0
        total_calories_burned = round(activity_entry["calories_burned"], 1)
        day_deficit = (
            calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
            if active_tdee is not None
            else None
        )
        new_doc: Dict[str, Any] = {
            "user_id": user_id,
            "date": payload.date,
            "entries": [],
            "total_calories": total_calories,
            "activity_entries": [activity_entry],
            "total_calories_burned": total_calories_burned,
            "day_deficit": day_deficit,
            "created_at": now,
            "updated_at": now,
        }
        result = await db["daily_logs"].insert_one(new_doc)
        new_doc["_id"] = result.inserted_id
        return _serialize_daily_log(new_doc)

    updated_activities = list(existing_doc.get("activity_entries", [])) + [activity_entry]
    total_calories = round(float(existing_doc.get("total_calories", 0.0)), 1)
    total_calories_burned = round(
        sum(float(a.get("calories_burned", 0.0)) for a in updated_activities), 1
    )
    day_deficit = (
        calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
        if active_tdee is not None
        else None
    )

    await db["daily_logs"].update_one(
        {"_id": existing_doc["_id"], "user_id": user_id},
        {
            "$set": {
                "activity_entries": updated_activities,
                "total_calories_burned": total_calories_burned,
                "day_deficit": day_deficit,
                "updated_at": now,
            }
        },
    )
    updated_doc = await db["daily_logs"].find_one({"_id": existing_doc["_id"], "user_id": user_id})
    return _serialize_daily_log(updated_doc)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# History & Selective Day Lookup
# ---------------------------------------------------------------------------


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


@router.get("/{log_date}", response_model=DailyLogResponse)
async def get_daily_log_by_date(
    log_date: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    """Fetch meals and activities for any specific YYYY-MM-DD date owned by the user."""
    _validate_log_date_param(log_date)
    user_id = str(current_user["_id"])

    doc = await db["daily_logs"].find_one({"user_id": user_id, "date": log_date})
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Daily log not found for the specified date.",
        )
    return _serialize_daily_log(doc)


# ---------------------------------------------------------------------------
# Delete Meal & Activity Entries
# ---------------------------------------------------------------------------


@router.delete("/{log_date}/entries/{entry_id}", response_model=DailyLogResponse)
async def delete_log_entry(
    log_date: str,
    entry_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    _validate_log_date_param(log_date)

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
    total_calories_burned = round(float(existing_doc.get("total_calories_burned", 0.0)), 1)
    day_deficit = (
        calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
        if active_tdee is not None
        else None
    )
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


@router.delete("/{log_date}/activities/{activity_id}", response_model=DailyLogResponse)
async def delete_activity_entry(
    log_date: str,
    activity_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    _validate_log_date_param(log_date)

    user_id = str(current_user["_id"])
    existing_doc = await db["daily_logs"].find_one({"user_id": user_id, "date": log_date})
    if not existing_doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Daily log not found for the specified date.",
        )

    activities = existing_doc.get("activity_entries", [])
    remaining_activities = [a for a in activities if a.get("activity_id") != activity_id]
    if len(remaining_activities) == len(activities):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Activity entry not found.",
        )

    active_tdee = await _get_active_goal_tdee(db, user_id)
    total_calories = round(float(existing_doc.get("total_calories", 0.0)), 1)
    total_calories_burned = round(
        sum(float(a.get("calories_burned", 0.0)) for a in remaining_activities), 1
    )
    day_deficit = (
        calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
        if active_tdee is not None
        else None
    )
    now = datetime.now(timezone.utc)

    await db["daily_logs"].update_one(
        {"_id": existing_doc["_id"], "user_id": user_id},
        {
            "$set": {
                "activity_entries": remaining_activities,
                "total_calories_burned": total_calories_burned,
                "day_deficit": day_deficit,
                "updated_at": now,
            }
        },
    )
    updated_doc = await db["daily_logs"].find_one({"_id": existing_doc["_id"], "user_id": user_id})
    return _serialize_daily_log(updated_doc)  # type: ignore[arg-type]
