import math
from dataclasses import dataclass
from typing import Dict, Optional

KCAL_PER_KG_FAT: float = 7700.0

ACTIVITY_MULTIPLIERS: Dict[str, float] = {
    "sedentary": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "active": 1.725,
    "very_active": 1.9,
}

PACE_DAILY_DEFICIT_KCAL: Dict[str, float] = {
    "slow": 300.0,
    "moderate": 500.0,
    "aggressive": 750.0,
}

MIN_SAFE_CALORIES: Dict[str, float] = {
    "female": 1200.0,
    "male": 1500.0,
}


@dataclass(frozen=True)
class GoalCalculationResult:
    bmr: float
    tdee: float
    target_weight_kg: float
    fat_loss_kg: float
    total_deficit_kcal: float
    daily_deficit_target: float
    daily_calorie_target: float
    estimated_days: int


def calculate_bmr(gender: str, age: int, height_cm: float, weight_kg: float) -> float:
    """Mifflin-St Jeor equation for Basal Metabolic Rate (kcal/day)."""
    base = (10.0 * weight_kg) + (6.25 * height_cm) - (5.0 * age)
    if gender == "male":
        return round(base + 5.0, 1)
    if gender == "female":
        return round(base - 161.0, 1)
    raise ValueError(f"Unsupported gender: {gender!r}")


def calculate_tdee(bmr: float, activity_level: str) -> float:
    multiplier = ACTIVITY_MULTIPLIERS.get(activity_level)
    if multiplier is None:
        raise ValueError(f"Unsupported activity_level: {activity_level!r}")
    return round(bmr * multiplier, 1)


def resolve_target_weight_and_fat_loss(
    current_weight_kg: float,
    target_weight_kg: Optional[float],
    current_bf_pct: Optional[float],
    target_bf_pct: Optional[float],
) -> tuple[float, float]:
    """
    Determine target weight (kg) and total fat loss required (kg).

    - If target_weight_kg is given, fat loss is (current_weight_kg - target_weight_kg).
    - Otherwise, compute target weight preserving lean body mass from current/target body fat %.
    """
    if target_weight_kg is not None:
        fat_loss_kg = current_weight_kg - target_weight_kg
        if fat_loss_kg <= 0:
            raise ValueError("Target weight must be lower than current weight.")
        return round(target_weight_kg, 2), round(fat_loss_kg, 2)

    if current_bf_pct is None or target_bf_pct is None:
        raise ValueError("Either target_weight_kg or both current_bf_pct and target_bf_pct are required.")

    if target_bf_pct >= current_bf_pct:
        raise ValueError("Target body fat percentage must be lower than current body fat percentage.")

    lean_body_mass_kg = current_weight_kg * (1.0 - (current_bf_pct / 100.0))
    derived_target_weight_kg = lean_body_mass_kg / (1.0 - (target_bf_pct / 100.0))
    fat_loss_kg = current_weight_kg - derived_target_weight_kg

    if fat_loss_kg <= 0:
        raise ValueError("Calculated fat loss must be greater than zero.")

    return round(derived_target_weight_kg, 2), round(fat_loss_kg, 2)


def calculate_day_deficit(
    baseline_tdee: float,
    total_calories_eaten: float,
    total_calories_burned: float = 0.0,
) -> float:
    """
    Calculate the net calorie deficit for a day.

    Formula: (baseline_tdee + total_calories_burned) - total_calories_eaten
    Positive = deficit, negative = surplus.

    NOTE: If a user logs daily activities (workouts, cardio, steps, sports) dynamically,
    using activity_level="sedentary" on their goal avoids double-counting workout burn.
    """
    return round((baseline_tdee + total_calories_burned) - total_calories_eaten, 1)


def calculate_goal_plan(
    *,
    gender: str,
    age: int,
    height_cm: float,
    current_weight_kg: float,
    target_weight_kg: Optional[float],
    current_bf_pct: Optional[float],
    target_bf_pct: Optional[float],
    activity_level: str,
    pace: str,
    maintenance_mode: str = "auto",
    manual_tdee: Optional[float] = None,
    manual_daily_deficit_kcal: Optional[float] = None,
    manual_daily_calorie_target: Optional[float] = None,
) -> GoalCalculationResult:
    """
    Compute deterministic fitness targets for a fat-loss goal.

    - When maintenance_mode='auto', TDEE is computed as BMR * activity_multiplier.
    - When maintenance_mode='manual', manual_tdee is used as the baseline TDEE directly.
    - Daily deficit/calorie target:
      * If manual_daily_deficit_kcal is provided, use it directly.
      * Else if manual_daily_calorie_target is provided, derive deficit = TDEE - target.
      * Else use the pace preset ('slow'=300, 'moderate'=500, 'aggressive'=750).
    - Note: Users logging daily activities dynamically should generally choose
      activity_level='sedentary' to avoid double-counting exercise calories.
    """
    bmr = calculate_bmr(gender=gender, age=age, height_cm=height_cm, weight_kg=current_weight_kg)
    if maintenance_mode == "manual":
        if manual_tdee is None:
            raise ValueError("manual_tdee is required when maintenance_mode='manual'.")
        tdee = round(float(manual_tdee), 1)
    else:
        tdee = calculate_tdee(bmr=bmr, activity_level=activity_level)

    resolved_target_weight, fat_loss_kg = resolve_target_weight_and_fat_loss(
        current_weight_kg=current_weight_kg,
        target_weight_kg=target_weight_kg,
        current_bf_pct=current_bf_pct,
        target_bf_pct=target_bf_pct,
    )

    total_deficit_kcal = round(fat_loss_kg * KCAL_PER_KG_FAT, 1)

    if manual_daily_deficit_kcal is not None and manual_daily_calorie_target is not None:
        raise ValueError(
            "Provide either manual_daily_deficit_kcal or manual_daily_calorie_target, not both."
        )

    if manual_daily_deficit_kcal is not None:
        daily_deficit_target = round(float(manual_daily_deficit_kcal), 1)
        if daily_deficit_target <= 0:
            raise ValueError("manual_daily_deficit_kcal must be positive.")
        daily_calorie_target = round(tdee - daily_deficit_target, 1)
        if daily_calorie_target < 500.0:
            raise ValueError(
                "manual_daily_deficit_kcal is too high for the given TDEE (daily target below 500 kcal)."
            )
    elif manual_daily_calorie_target is not None:
        daily_calorie_target = round(float(manual_daily_calorie_target), 1)
        daily_deficit_target = round(tdee - daily_calorie_target, 1)
        if daily_deficit_target <= 0:
            raise ValueError(
                "manual_daily_calorie_target must be lower than TDEE for a fat-loss goal."
            )
    else:
        desired_deficit = PACE_DAILY_DEFICIT_KCAL.get(pace)
        if desired_deficit is None:
            raise ValueError(f"Unsupported pace: {pace!r}")

        safe_floor = MIN_SAFE_CALORIES[gender]
        raw_target_calories = tdee - desired_deficit

        if raw_target_calories < safe_floor and tdee > safe_floor:
            daily_calorie_target = round(safe_floor, 1)
            daily_deficit_target = round(tdee - daily_calorie_target, 1)
        else:
            daily_calorie_target = round(max(raw_target_calories, 100.0), 1)
            daily_deficit_target = round(desired_deficit, 1)

    if daily_deficit_target <= 0:
        raise ValueError("Daily deficit target must be positive.")

    estimated_days = int(math.ceil(total_deficit_kcal / daily_deficit_target))

    return GoalCalculationResult(
        bmr=bmr,
        tdee=tdee,
        target_weight_kg=resolved_target_weight,
        fat_loss_kg=fat_loss_kg,
        total_deficit_kcal=total_deficit_kcal,
        daily_deficit_target=daily_deficit_target,
        daily_calorie_target=daily_calorie_target,
        estimated_days=estimated_days,
    )
