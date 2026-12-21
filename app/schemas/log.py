from datetime import date as date_cls, datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

LogSource = Literal["voice", "text"]

DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


class MealItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=200)
    quantity: str = Field(..., min_length=1, max_length=100)
    calories: float = Field(..., ge=0.0)
    protein_g: float = Field(..., ge=0.0)
    carbs_g: float = Field(..., ge=0.0)
    fat_g: float = Field(..., ge=0.0)


class ParsedMeal(BaseModel):
    """Structured output schema used with gemini-3.5-flash-lite."""

    items: List[MealItem] = Field(..., default_factory=list)
    total_calories: float = Field(..., ge=0.0)
    total_protein_g: float = Field(..., ge=0.0)
    total_carbs_g: float = Field(..., ge=0.0)
    total_fat_g: float = Field(..., ge=0.0)
    confidence_note: str = Field(..., max_length=500)


class ParseTextRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(..., min_length=2, max_length=2000)


class ParseMealPreviewResponse(BaseModel):
    raw_text: str
    parsed_meal: ParsedMeal


class ConfirmLogRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    date: str = Field(..., pattern=DATE_PATTERN, description="YYYY-MM-DD in user's local timezone")
    source: LogSource
    raw_text: str = Field(..., min_length=1, max_length=4000)
    items: List[MealItem] = Field(..., min_length=1)
    calories: float = Field(..., ge=0.0)
    protein_g: float = Field(..., ge=0.0)
    carbs_g: float = Field(..., ge=0.0)
    fat_g: float = Field(..., ge=0.0)

    @field_validator("date")
    @classmethod
    def validate_calendar_date(cls, value: str) -> str:
        date_cls.fromisoformat(value)
        return value


class LogEntryResponse(BaseModel):
    entry_id: str
    source: LogSource
    raw_text: str
    items: List[MealItem]
    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float
    created_at: datetime


class ActivityItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=200)
    duration_min: Optional[float] = Field(default=None, ge=0.0)
    steps: Optional[int] = Field(default=None, ge=0)
    intensity: Literal["low", "moderate", "high"] = "moderate"
    calories_burned: float = Field(..., ge=0.0)


class ParsedActivity(BaseModel):
    """Structured output schema used with gemini-3.5-flash-lite for activity parsing."""

    activities: List[ActivityItem] = Field(default_factory=list)
    total_calories_burned: float = Field(..., ge=0.0)
    confidence_note: str = Field(..., max_length=500)


class ParseActivityResponse(BaseModel):
    raw_text: str
    parsed_activity: ParsedActivity


class ActivityConfirmRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    date: str = Field(..., pattern=DATE_PATTERN, description="YYYY-MM-DD in user's local timezone")
    source: LogSource
    raw_text: str = Field(..., min_length=1, max_length=4000)
    activities: List[ActivityItem] = Field(..., min_length=1)
    calories_burned: float = Field(..., ge=0.0)

    @field_validator("date")
    @classmethod
    def validate_calendar_date(cls, value: str) -> str:
        date_cls.fromisoformat(value)
        return value


class ActivityEntry(BaseModel):
    activity_id: str
    source: LogSource
    raw_text: str
    activities: List[ActivityItem]
    calories_burned: float
    created_at: datetime


class DailyLogResponse(BaseModel):
    id: str
    user_id: str
    date: str
    entries: List[LogEntryResponse] = Field(default_factory=list)
    total_calories: float = 0.0
    activity_entries: List[ActivityEntry] = Field(default_factory=list)
    total_calories_burned: float = 0.0
    day_deficit: Optional[float] = None
    created_at: datetime
    updated_at: datetime


class SmartParsedEntry(BaseModel):
    """Structured output schema for unified meal + activity extraction."""

    meal_summary: str = Field(
        default="",
        max_length=500,
        description="Clean, natural English summary of ONLY the meals/drinks eaten (empty if none).",
    )
    meals: List[MealItem] = Field(default_factory=list)
    total_meal_calories: float = Field(default=0.0, ge=0.0)
    total_protein_g: float = Field(default=0.0, ge=0.0)
    total_carbs_g: float = Field(default=0.0, ge=0.0)
    total_fat_g: float = Field(default=0.0, ge=0.0)
    activity_summary: str = Field(
        default="",
        max_length=500,
        description="Clean, natural English summary of ONLY the activities performed (empty if none).",
    )
    activities: List[ActivityItem] = Field(default_factory=list)
    total_calories_burned: float = Field(default=0.0, ge=0.0)
    confidence_note: str = Field(..., max_length=500)


class SmartTextLogRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(..., min_length=2, max_length=4000)
    date: Optional[str] = Field(
        default=None,
        pattern=DATE_PATTERN,
        description="Optional YYYY-MM-DD in user's local timezone (defaults to today)",
    )

    @field_validator("date")
    @classmethod
    def validate_calendar_date(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            date_cls.fromisoformat(value)
        return value


class SmartAutoLogResponse(BaseModel):
    raw_text: str
    source: LogSource
    date: str
    meals_added: int
    activities_added: int
    parsed: SmartParsedEntry
    daily_log: DailyLogResponse


class PaginatedHistoryResponse(BaseModel):
    page: int
    limit: int
    total: int
    total_pages: int
    items: List[DailyLogResponse]


class DashboardGoalSummary(BaseModel):
    id: str
    start_date: str
    target_weight_kg: float
    target_bf_pct: Optional[float] = None
    pace: str
    bmr: float
    tdee: float
    daily_calorie_target: float
    daily_deficit_target: float
    total_deficit_kcal: float
    estimated_days: int
    ai_summary: str


class MacroSummary(BaseModel):
    """Daily macronutrient totals (grams) and % of macro calories (4/4/9 kcal/g)."""

    protein_g: float = 0.0
    carbs_g: float = 0.0
    fat_g: float = 0.0
    protein_pct: float = 0.0
    carbs_pct: float = 0.0
    fat_pct: float = 0.0


class DashboardResponse(BaseModel):
    date: str
    has_active_goal: bool
    goal: Optional[DashboardGoalSummary] = None
    day_number: Optional[int] = None
    estimated_days: Optional[int] = None
    total_calories: float
    total_calories_burned: float = 0.0
    effective_tdee: float = 0.0
    calories_remaining: Optional[float] = None
    total_deficit_kcal: Optional[float] = None
    day_deficit: Optional[float] = None
    cumulative_deficit: float
    remaining_deficit_to_goal: Optional[float] = None
    logging_streak: int
    macros: MacroSummary = Field(default_factory=MacroSummary)
    entries: List[LogEntryResponse] = Field(default_factory=list)
    activity_entries: List[ActivityEntry] = Field(default_factory=list)
