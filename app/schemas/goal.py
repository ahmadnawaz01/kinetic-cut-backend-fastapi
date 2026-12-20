from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Gender = Literal["male", "female"]
ActivityLevel = Literal["sedentary", "light", "moderate", "active", "very_active"]
Pace = Literal["slow", "moderate", "aggressive", "custom"]
MaintenanceMode = Literal["auto", "manual"]


def convert_height_to_cm(
    height_cm: Optional[float],
    height_feet: Optional[float],
    height_inches: Optional[float] = None,
) -> float:
    """Resolve user height to centimeters from either height_cm or height_feet (+ optional height_inches)."""
    if height_cm is not None:
        return round(height_cm, 1)
    if height_feet is None:
        raise ValueError("Provide either height_cm or height_feet.")
    if height_inches is not None:
        total_inches = (height_feet * 12.0) + height_inches
        return round(total_inches * 2.54, 1)
    return round(height_feet * 30.48, 1)


class GoalCreateRequest(BaseModel):
    gender: Gender
    age: int = Field(..., ge=13, le=120)
    height_cm: Optional[float] = Field(default=None, ge=100.0, le=260.0)
    height_feet: Optional[float] = Field(
        default=None,
        ge=3.0,
        le=8.5,
        description="Height in feet (e.g., 5 with height_inches=10, or decimal 5.83)",
    )
    height_inches: Optional[float] = Field(
        default=None,
        ge=0.0,
        lt=12.0,
        description="Optional inches remainder when providing height_feet (0 to <12)",
    )
    current_weight_kg: float = Field(..., ge=30.0, le=350.0)
    target_weight_kg: Optional[float] = Field(default=None, ge=30.0, le=350.0)
    current_bf_pct: Optional[float] = Field(default=None, ge=3.0, le=70.0)
    target_bf_pct: Optional[float] = Field(default=None, ge=3.0, le=65.0)
    activity_level: ActivityLevel = "sedentary"
    maintenance_mode: MaintenanceMode = "auto"
    manual_tdee: Optional[float] = Field(
        default=None,
        ge=800.0,
        le=8000.0,
        description="User-supplied maintenance calories (required when maintenance_mode='manual')",
    )
    manual_daily_deficit_kcal: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=2500.0,
        description="Optional custom daily deficit goal in kcal/day (overrides pace preset)",
    )
    manual_daily_calorie_target: Optional[float] = Field(
        default=None,
        ge=800.0,
        le=7500.0,
        description="Optional custom daily eating calorie target (derives daily deficit from TDEE)",
    )
    pace: Pace = "moderate"
    start_date: Optional[str] = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Optional start date in YYYY-MM-DD (defaults to today UTC)",
    )

    @model_validator(mode="after")
    def validate_inputs(self) -> "GoalCreateRequest":
        if self.height_cm is None and self.height_feet is None:
            raise ValueError("Provide either height_cm or height_feet (with optional height_inches).")

        resolved_cm = convert_height_to_cm(self.height_cm, self.height_feet, self.height_inches)
        if not (100.0 <= resolved_cm <= 260.0):
            raise ValueError("Resolved height must be between 100 cm and 260 cm.")
        self.height_cm = resolved_cm

        if self.maintenance_mode == "manual" and self.manual_tdee is None:
            raise ValueError("manual_tdee is required when maintenance_mode is 'manual'.")

        if self.manual_daily_deficit_kcal is not None and self.manual_daily_calorie_target is not None:
            raise ValueError(
                "Provide either manual_daily_deficit_kcal or manual_daily_calorie_target, not both."
            )

        if (
            self.pace == "custom"
            and self.manual_daily_deficit_kcal is None
            and self.manual_daily_calorie_target is None
        ):
            raise ValueError(
                "When pace is 'custom', provide either manual_daily_deficit_kcal or manual_daily_calorie_target."
            )

        if (
            self.manual_daily_deficit_kcal is not None
            or self.manual_daily_calorie_target is not None
        ):
            self.pace = "custom"

        has_target_weight = self.target_weight_kg is not None
        has_target_bf = self.target_bf_pct is not None

        if not has_target_weight and not has_target_bf:
            raise ValueError("Provide either target_weight_kg or target_bf_pct (with current_bf_pct).")

        if has_target_weight and self.target_weight_kg >= self.current_weight_kg:  # type: ignore[operator]
            raise ValueError("target_weight_kg must be less than current_weight_kg for a fat-loss goal.")

        if has_target_bf and not has_target_weight:
            if self.current_bf_pct is None:
                raise ValueError("current_bf_pct is required when setting target_bf_pct without target_weight_kg.")
            if self.target_bf_pct >= self.current_bf_pct:  # type: ignore[operator]
                raise ValueError("target_bf_pct must be less than current_bf_pct for a fat-loss goal.")

        if self.current_bf_pct is not None and self.target_bf_pct is not None:
            if self.target_bf_pct >= self.current_bf_pct:
                raise ValueError("target_bf_pct must be less than current_bf_pct.")

        return self


class GoalResponse(BaseModel):
    id: str
    user_id: str
    gender: Gender
    age: int
    height_cm: float
    height_feet: Optional[float] = None
    height_inches: Optional[float] = None
    current_weight_kg: float
    target_weight_kg: float
    current_bf_pct: Optional[float] = None
    target_bf_pct: Optional[float] = None
    activity_level: ActivityLevel
    maintenance_mode: MaintenanceMode = "auto"
    manual_tdee: Optional[float] = None
    manual_daily_deficit_kcal: Optional[float] = None
    manual_daily_calorie_target: Optional[float] = None
    pace: Pace
    bmr: float
    tdee: float
    daily_calorie_target: float
    daily_deficit_target: float
    total_deficit_kcal: float
    estimated_days: int
    start_date: str
    ai_summary: str
    is_active: bool
    created_at: datetime
