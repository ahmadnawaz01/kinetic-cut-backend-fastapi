from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Gender = Literal["male", "female"]
ActivityLevel = Literal["sedentary", "light", "moderate", "active", "very_active"]
Pace = Literal["slow", "moderate", "aggressive"]


class GoalCreateRequest(BaseModel):
    gender: Gender
    age: int = Field(..., ge=13, le=120)
    height_cm: float = Field(..., ge=100.0, le=260.0)
    current_weight_kg: float = Field(..., ge=30.0, le=350.0)
    target_weight_kg: Optional[float] = Field(default=None, ge=30.0, le=350.0)
    current_bf_pct: Optional[float] = Field(default=None, ge=3.0, le=70.0)
    target_bf_pct: Optional[float] = Field(default=None, ge=3.0, le=65.0)
    activity_level: ActivityLevel
    pace: Pace
    start_date: Optional[str] = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Optional start date in YYYY-MM-DD (defaults to today UTC)",
    )

    @model_validator(mode="after")
    def validate_targets(self) -> "GoalCreateRequest":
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
    current_weight_kg: float
    target_weight_kg: float
    current_bf_pct: Optional[float] = None
    target_bf_pct: Optional[float] = None
    activity_level: ActivityLevel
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
