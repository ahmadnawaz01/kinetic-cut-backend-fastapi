from datetime import date as date_cls, timedelta
from typing import Any, Dict, Set

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.security import get_current_user
from app.db.mongodb import get_database
from app.schemas.log import (
    ActivityEntry,
    DashboardGoalSummary,
    DashboardResponse,
    LogEntryResponse,
    MacroSummary,
)
from app.services.math_engine import calculate_day_deficit

router = APIRouter(tags=["Dashboard"])


def _compute_macro_summary(entries: list[LogEntryResponse]) -> MacroSummary:
    """Compute daily macro grams and percentage split based on 4/4/9 kcal per gram."""
    protein_g = round(sum(float(e.protein_g) for e in entries), 1)
    carbs_g = round(sum(float(e.carbs_g) for e in entries), 1)
    fat_g = round(sum(float(e.fat_g) for e in entries), 1)

    protein_kcal = protein_g * 4.0
    carbs_kcal = carbs_g * 4.0
    fat_kcal = fat_g * 9.0
    total_macro_kcal = protein_kcal + carbs_kcal + fat_kcal

    if total_macro_kcal <= 0.0:
        return MacroSummary(
            protein_g=protein_g,
            carbs_g=carbs_g,
            fat_g=fat_g,
            protein_pct=0.0,
            carbs_pct=0.0,
            fat_pct=0.0,
        )

    protein_pct = round((protein_kcal / total_macro_kcal) * 100.0, 1)
    carbs_pct = round((carbs_kcal / total_macro_kcal) * 100.0, 1)
    fat_pct = round(max(100.0 - protein_pct - carbs_pct, 0.0), 1)

    return MacroSummary(
        protein_g=protein_g,
        carbs_g=carbs_g,
        fat_g=fat_g,
        protein_pct=protein_pct,
        carbs_pct=carbs_pct,
        fat_pct=fat_pct,
    )


def _compute_logging_streak(logged_dates: Set[str], reference_date: date_cls) -> int:
    """Count consecutive days with at least one meal or activity entry ending at reference_date (or yesterday)."""
    if not logged_dates:
        return 0

    current = reference_date
    if current.isoformat() not in logged_dates:
        yesterday = reference_date - timedelta(days=1)
        if yesterday.isoformat() not in logged_dates:
            return 0
        current = yesterday

    streak = 0
    while current.isoformat() in logged_dates:
        streak += 1
        current -= timedelta(days=1)
    return streak


@router.get("/dashboard", response_model=DashboardResponse)
async def get_dashboard(
    date: str = Query(..., description="Target date in YYYY-MM-DD format"),
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    try:
        target_date = date_cls.fromisoformat(date)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query parameter 'date' must be a valid YYYY-MM-DD date.",
        ) from exc

    user_id = str(current_user["_id"])

    active_goal = await db["goals"].find_one({"user_id": user_id, "is_active": True})
    today_log = await db["daily_logs"].find_one({"user_id": user_id, "date": date})

    # Fetch all daily logs for cumulative deficit and streak calculation (scoped to user_id)
    all_logs_cursor = db["daily_logs"].find(
        {"user_id": user_id},
        {
            "date": 1,
            "entries": 1,
            "activity_entries": 1,
            "day_deficit": 1,
            "total_calories": 1,
            "total_calories_burned": 1,
        },
    )
    all_logs = await all_logs_cursor.to_list(length=5000)

    logged_dates: Set[str] = {
        doc["date"]
        for doc in all_logs
        if doc.get("date")
        and (len(doc.get("entries", [])) > 0 or len(doc.get("activity_entries", [])) > 0)
    }
    logging_streak = _compute_logging_streak(logged_dates, target_date)

    today_entries = [LogEntryResponse(**entry) for entry in (today_log or {}).get("entries", [])]
    today_activities = [
        ActivityEntry(**entry) for entry in (today_log or {}).get("activity_entries", [])
    ]
    macros = _compute_macro_summary(today_entries)
    total_calories = round(float((today_log or {}).get("total_calories", 0.0)), 1)
    total_calories_burned = round(float((today_log or {}).get("total_calories_burned", 0.0)), 1)

    if not active_goal:
        cumulative_deficit = round(
            sum(
                float(doc["day_deficit"])
                for doc in all_logs
                if doc.get("date", "") <= date
                and doc.get("day_deficit") is not None
                and (len(doc.get("entries", [])) > 0 or len(doc.get("activity_entries", [])) > 0)
            ),
            1,
        )
        return DashboardResponse(
            date=date,
            has_active_goal=False,
            goal=None,
            day_number=None,
            estimated_days=None,
            total_calories=total_calories,
            total_calories_burned=total_calories_burned,
            effective_tdee=0.0,
            calories_remaining=None,
            total_deficit_kcal=None,
            day_deficit=(
                round(float(today_log["day_deficit"]), 1)
                if today_log
                and today_log.get("day_deficit") is not None
                and (today_entries or today_activities)
                else None
            ),
            cumulative_deficit=cumulative_deficit,
            remaining_deficit_to_goal=None,
            logging_streak=logging_streak,
            macros=macros,
            entries=today_entries,
            activity_entries=today_activities,
        )

    goal_start_str: str = active_goal["start_date"]
    goal_start_date = date_cls.fromisoformat(goal_start_str)
    day_number = max((target_date - goal_start_date).days + 1, 1)
    tdee = float(active_goal["tdee"])
    effective_tdee = round(tdee + total_calories_burned, 1)
    daily_calorie_target = float(active_goal["daily_calorie_target"])
    total_deficit_kcal = float(active_goal["total_deficit_kcal"])
    estimated_days = int(active_goal["estimated_days"])

    # Account for burned activity calories so calories_remaining stays aligned with effective_tdee
    calories_remaining = round((daily_calorie_target + total_calories_burned) - total_calories, 1)
    if today_entries or today_activities:
        day_deficit = calculate_day_deficit(tdee, total_calories, total_calories_burned)
    else:
        day_deficit = None

    cumulative_deficit = round(
        sum(
            float(doc["day_deficit"])
            for doc in all_logs
            if goal_start_str <= doc.get("date", "") <= date
            and doc.get("day_deficit") is not None
            and (len(doc.get("entries", [])) > 0 or len(doc.get("activity_entries", [])) > 0)
        ),
        1,
    )
    remaining_deficit_to_goal = round(max(total_deficit_kcal - cumulative_deficit, 0.0), 1)

    goal_summary = DashboardGoalSummary(
        id=str(active_goal["_id"]),
        start_date=goal_start_str,
        target_weight_kg=active_goal["target_weight_kg"],
        target_bf_pct=active_goal.get("target_bf_pct"),
        pace=active_goal["pace"],
        bmr=active_goal["bmr"],
        tdee=tdee,
        daily_calorie_target=daily_calorie_target,
        daily_deficit_target=active_goal["daily_deficit_target"],
        total_deficit_kcal=total_deficit_kcal,
        estimated_days=estimated_days,
        ai_summary=active_goal["ai_summary"],
    )

    return DashboardResponse(
        date=date,
        has_active_goal=True,
        goal=goal_summary,
        day_number=day_number,
        estimated_days=estimated_days,
        total_calories=total_calories,
        total_calories_burned=total_calories_burned,
        effective_tdee=effective_tdee,
        calories_remaining=calories_remaining,
        total_deficit_kcal=total_deficit_kcal,
        day_deficit=day_deficit,
        cumulative_deficit=cumulative_deficit,
        remaining_deficit_to_goal=remaining_deficit_to_goal,
        logging_streak=logging_streak,
        macros=macros,
        entries=today_entries,
        activity_entries=today_activities,
    )
