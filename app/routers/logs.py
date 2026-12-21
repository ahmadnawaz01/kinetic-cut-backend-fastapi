import math
import uuid
from datetime import date as date_cls, datetime, timezone
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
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
    LogSource,
    PaginatedHistoryResponse,
    ParseActivityResponse,
    ParseMealPreviewResponse,
    ParseTextRequest,
    SmartAutoLogResponse,
    SmartParsedEntry,
    SmartTextLogRequest,
)
from app.services.gemini_service import (
    normalize_audio_mime_type,
    parse_activity_text,
    parse_meal_text,
    parse_smart_entry,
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
# Unified Smart Auto-Log (Meal + Activity in One Step)
# ---------------------------------------------------------------------------


async def _apply_smart_entry(
    *,
    db: AsyncIOMotorDatabase,
    user_id: str,
    log_date: str,
    source: LogSource,
    raw_text: str,
    parsed: SmartParsedEntry,
) -> SmartAutoLogResponse:
    if not parsed.meals and not parsed.activities:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Could not detect any meal or activity in your input. Please be more specific.",
        )

    now = datetime.now(timezone.utc)
    new_meal_entries = []
    new_activity_entries = []

    if parsed.meals:
        meal_cals = round(sum(float(m.calories) for m in parsed.meals), 1)
        meal_prot = round(sum(float(m.protein_g) for m in parsed.meals), 1)
        meal_carbs = round(sum(float(m.carbs_g) for m in parsed.meals), 1)
        meal_fat = round(sum(float(m.fat_g) for m in parsed.meals), 1)
        meal_text = parsed.meal_summary.strip() or ", ".join(
            f"{m.quantity} {m.name}".strip() for m in parsed.meals
        )
        new_meal_entries.append(
            {
                "entry_id": str(uuid.uuid4()),
                "source": source,
                "raw_text": meal_text,
                "items": [item.model_dump() for item in parsed.meals],
                "calories": meal_cals,
                "protein_g": meal_prot,
                "carbs_g": meal_carbs,
                "fat_g": meal_fat,
                "created_at": now,
            }
        )
        # Keep parsed totals and summary strictly deterministic
        parsed.meal_summary = meal_text
        parsed.total_meal_calories = meal_cals
        parsed.total_protein_g = meal_prot
        parsed.total_carbs_g = meal_carbs
        parsed.total_fat_g = meal_fat
    else:
        parsed.meal_summary = ""
        parsed.total_meal_calories = 0.0
        parsed.total_protein_g = 0.0
        parsed.total_carbs_g = 0.0
        parsed.total_fat_g = 0.0

    if parsed.activities:
        act_burned = round(sum(float(a.calories_burned) for a in parsed.activities), 1)
        activity_text = parsed.activity_summary.strip() or ", ".join(
            f"{a.name} ({int(round(a.duration_min))} min)" if a.duration_min else a.name
            for a in parsed.activities
        )
        new_activity_entries.append(
            {
                "activity_id": str(uuid.uuid4()),
                "source": source,
                "raw_text": activity_text,
                "activities": [item.model_dump() for item in parsed.activities],
                "calories_burned": act_burned,
                "created_at": now,
            }
        )
        parsed.activity_summary = activity_text
        parsed.total_calories_burned = act_burned
    else:
        parsed.activity_summary = ""
        parsed.total_calories_burned = 0.0

    existing_doc = await db["daily_logs"].find_one({"user_id": user_id, "date": log_date})
    active_tdee = await _get_active_goal_tdee(db, user_id)

    if existing_doc is None:
        total_calories = round(
            sum(float(e["calories"]) for e in new_meal_entries), 1
        )
        total_calories_burned = round(
            sum(float(a["calories_burned"]) for a in new_activity_entries), 1
        )
        day_deficit = (
            calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
            if active_tdee is not None
            else None
        )
        new_doc: Dict[str, Any] = {
            "user_id": user_id,
            "date": log_date,
            "entries": new_meal_entries,
            "total_calories": total_calories,
            "activity_entries": new_activity_entries,
            "total_calories_burned": total_calories_burned,
            "day_deficit": day_deficit,
            "created_at": now,
            "updated_at": now,
        }
        result = await db["daily_logs"].insert_one(new_doc)
        new_doc["_id"] = result.inserted_id
        daily_log = _serialize_daily_log(new_doc)
    else:
        updated_entries = list(existing_doc.get("entries", [])) + new_meal_entries
        updated_activities = list(existing_doc.get("activity_entries", [])) + new_activity_entries
        total_calories = round(sum(float(e.get("calories", 0.0)) for e in updated_entries), 1)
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
                    "entries": updated_entries,
                    "total_calories": total_calories,
                    "activity_entries": updated_activities,
                    "total_calories_burned": total_calories_burned,
                    "day_deficit": day_deficit,
                    "updated_at": now,
                }
            },
        )
        updated_doc = await db["daily_logs"].find_one({"_id": existing_doc["_id"], "user_id": user_id})
        daily_log = _serialize_daily_log(updated_doc)  # type: ignore[arg-type]

    return SmartAutoLogResponse(
        raw_text=raw_text,
        source=source,
        date=log_date,
        meals_added=len(new_meal_entries),
        activities_added=len(new_activity_entries),
        parsed=parsed,
        daily_log=daily_log,
    )


@router.post("/smart/text", response_model=SmartAutoLogResponse, status_code=status.HTTP_201_CREATED)
async def smart_log_text(
    payload: SmartTextLogRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    """Automatically detect, parse, and save both meal and activity calories from a single text message."""
    user_id = str(current_user["_id"])
    log_date = payload.date or date_cls.today().isoformat()
    weight_kg = await _get_active_goal_weight_kg(db, user_id)
    parsed = await parse_smart_entry(payload.text, weight_kg=weight_kg)
    return await _apply_smart_entry(
        db=db,
        user_id=user_id,
        log_date=log_date,
        source="text",
        raw_text=payload.text,
        parsed=parsed,
    )


@router.post("/smart/voice", response_model=SmartAutoLogResponse, status_code=status.HTTP_201_CREATED)
async def smart_log_voice(
    file: UploadFile = File(...),
    date: Optional[str] = Form(default=None, description="Optional YYYY-MM-DD (defaults to today)"),
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
    settings: Settings = Depends(get_settings),
):
    """Transcribe a voice clip and automatically detect, parse, and save both meal and activity calories."""
    if date is not None:
        _validate_log_date_param(date)
    log_date = date or date_cls.today().isoformat()

    user_id = str(current_user["_id"])
    audio_bytes, normalized_mime = await _validate_and_read_audio(file, settings)
    raw_text = await transcribe_audio(audio_bytes=audio_bytes, mime_type=normalized_mime)
    weight_kg = await _get_active_goal_weight_kg(db, user_id)
    parsed = await parse_smart_entry(raw_text, weight_kg=weight_kg)
    return await _apply_smart_entry(
        db=db,
        user_id=user_id,
        log_date=log_date,
        source="voice",
        raw_text=raw_text,
        parsed=parsed,
    )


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
    has_any_log = bool(remaining_entries or existing_doc.get("activity_entries", []))
    day_deficit = (
        calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
        if active_tdee is not None and has_any_log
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
    has_any_log = bool(existing_doc.get("entries", []) or remaining_activities)
    day_deficit = (
        calculate_day_deficit(active_tdee, total_calories, total_calories_burned)
        if active_tdee is not None and has_any_log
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
