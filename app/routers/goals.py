from datetime import date, datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.security import get_current_user
from app.db.mongodb import get_database
from app.schemas.goal import GoalCreateRequest, GoalResponse
from app.services.gemini_service import generate_plan_summary
from app.services.math_engine import calculate_goal_plan

router = APIRouter(prefix="/goals", tags=["Goals"])


def _serialize_goal(goal_doc: Dict[str, Any]) -> GoalResponse:
    return GoalResponse(
        id=str(goal_doc["_id"]),
        user_id=goal_doc["user_id"],
        gender=goal_doc["gender"],
        age=goal_doc["age"],
        height_cm=goal_doc["height_cm"],
        height_feet=goal_doc.get("height_feet"),
        height_inches=goal_doc.get("height_inches"),
        current_weight_kg=goal_doc["current_weight_kg"],
        target_weight_kg=goal_doc["target_weight_kg"],
        current_bf_pct=goal_doc.get("current_bf_pct"),
        target_bf_pct=goal_doc.get("target_bf_pct"),
        activity_level=goal_doc["activity_level"],
        maintenance_mode=goal_doc.get("maintenance_mode", "auto"),
        manual_tdee=goal_doc.get("manual_tdee"),
        manual_daily_deficit_kcal=goal_doc.get("manual_daily_deficit_kcal"),
        manual_daily_calorie_target=goal_doc.get("manual_daily_calorie_target"),
        pace=goal_doc["pace"],
        bmr=goal_doc["bmr"],
        tdee=goal_doc["tdee"],
        daily_calorie_target=goal_doc["daily_calorie_target"],
        daily_deficit_target=goal_doc["daily_deficit_target"],
        total_deficit_kcal=goal_doc["total_deficit_kcal"],
        estimated_days=goal_doc["estimated_days"],
        start_date=goal_doc["start_date"],
        ai_summary=goal_doc["ai_summary"],
        is_active=goal_doc["is_active"],
        created_at=goal_doc["created_at"],
    )


@router.post("", response_model=GoalResponse, status_code=status.HTTP_201_CREATED)
async def create_goal(
    payload: GoalCreateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    user_id = str(current_user["_id"])

    try:
        plan = calculate_goal_plan(
            gender=payload.gender,
            age=payload.age,
            height_cm=payload.height_cm,  # type: ignore[arg-type]
            current_weight_kg=payload.current_weight_kg,
            target_weight_kg=payload.target_weight_kg,
            current_bf_pct=payload.current_bf_pct,
            target_bf_pct=payload.target_bf_pct,
            activity_level=payload.activity_level,
            pace=payload.pace,
            maintenance_mode=payload.maintenance_mode,
            manual_tdee=payload.manual_tdee,
            manual_daily_deficit_kcal=payload.manual_daily_deficit_kcal,
            manual_daily_calorie_target=payload.manual_daily_calorie_target,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    goal_stats = {
        "current_weight_kg": payload.current_weight_kg,
        "target_weight_kg": plan.target_weight_kg,
        "pace": payload.pace,
        "tdee": plan.tdee,
        "daily_calorie_target": plan.daily_calorie_target,
        "daily_deficit_target": plan.daily_deficit_target,
        "total_deficit_kcal": plan.total_deficit_kcal,
        "estimated_days": plan.estimated_days,
    }
    ai_summary = await generate_plan_summary(goal_stats)

    # Deactivate any existing active goals for this user
    await db["goals"].update_many(
        {"user_id": user_id, "is_active": True},
        {"$set": {"is_active": False}},
    )

    start_date_str = payload.start_date or date.today().isoformat()
    goal_doc: Dict[str, Any] = {
        "user_id": user_id,
        "gender": payload.gender,
        "age": payload.age,
        "height_cm": payload.height_cm,
        "height_feet": payload.height_feet,
        "height_inches": payload.height_inches,
        "current_weight_kg": payload.current_weight_kg,
        "target_weight_kg": plan.target_weight_kg,
        "current_bf_pct": payload.current_bf_pct,
        "target_bf_pct": payload.target_bf_pct,
        "activity_level": payload.activity_level,
        "maintenance_mode": payload.maintenance_mode,
        "manual_tdee": payload.manual_tdee,
        "manual_daily_deficit_kcal": payload.manual_daily_deficit_kcal,
        "manual_daily_calorie_target": payload.manual_daily_calorie_target,
        "pace": payload.pace,
        "bmr": plan.bmr,
        "tdee": plan.tdee,
        "daily_calorie_target": plan.daily_calorie_target,
        "daily_deficit_target": plan.daily_deficit_target,
        "total_deficit_kcal": plan.total_deficit_kcal,
        "estimated_days": plan.estimated_days,
        "start_date": start_date_str,
        "ai_summary": ai_summary,
        "is_active": True,
        "created_at": datetime.now(timezone.utc),
    }

    result = await db["goals"].insert_one(goal_doc)
    goal_doc["_id"] = result.inserted_id
    return _serialize_goal(goal_doc)


@router.get("/active", response_model=GoalResponse)
async def get_active_goal(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    user_id = str(current_user["_id"])
    goal = await db["goals"].find_one({"user_id": user_id, "is_active": True})
    if not goal:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active goal found. Create a goal first.",
        )
    return _serialize_goal(goal)
