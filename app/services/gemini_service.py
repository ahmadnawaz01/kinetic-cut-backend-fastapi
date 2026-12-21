import asyncio
import logging
from functools import lru_cache
from typing import Any, Dict

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from app.core.config import get_settings
from app.core.exceptions import GeminiRateLimitError, GeminiServiceError
from app.schemas.log import ParsedActivity, ParsedMeal, SmartParsedEntry

logger = logging.getLogger(__name__)

# Supported audio MIME types for iOS Safari & Android Chrome compatibility
SUPPORTED_AUDIO_MIME_TYPES = {
    "audio/webm",
    "audio/mp4",
    "audio/aac",
    "audio/m4a",
    "audio/x-m4a",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/ogg",
}

MIME_NORMALIZATION_MAP = {
    "audio/x-m4a": "audio/m4a",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
}


def normalize_audio_mime_type(content_type: str | None) -> str | None:
    """Strip codec parameters (e.g. 'audio/webm;codecs=opus') and normalize."""
    if not content_type:
        return None
    base_mime = content_type.split(";", 1)[0].strip().lower()
    if base_mime not in SUPPORTED_AUDIO_MIME_TYPES:
        return None
    return MIME_NORMALIZATION_MAP.get(base_mime, base_mime)


@lru_cache
def _get_genai_client() -> genai.Client:
    settings = get_settings()
    return genai.Client(api_key=settings.GEMINI_API_KEY)


@lru_cache
def _get_transcribe_client() -> genai.Client:
    """gemini-transcribe-1 is served on the v1beta API version."""
    settings = get_settings()
    return genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options={"api_version": "v1beta"},
    )


def _build_minimal_thinking_config() -> types.ThinkingConfig | None:
    """Return a minimal ThinkingConfig if supported by the installed SDK version."""
    thinking_level_enum = getattr(types, "ThinkingLevel", None)
    if thinking_level_enum is not None and hasattr(thinking_level_enum, "MINIMAL"):
        return types.ThinkingConfig(thinking_level=thinking_level_enum.MINIMAL)
    return None


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        if code == 429 or "RESOURCE_EXHAUSTED" in status_str:
            return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RATE_LIMIT" in msg


def _transcribe_audio_sync(audio_bytes: bytes, mime_type: str) -> str:
    settings = get_settings()
    client = _get_transcribe_client()

    response = client.models.generate_content(
        model=settings.GEMINI_TRANSCRIBE_MODEL,
        contents=[
            (
                "Transcribe the spoken meal and/or activity description from ANY language "
                "and translate it accurately into clear, natural English. "
                "Return only the English transcript text without extra commentary."
            ),
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
    )
    transcript = (response.text or "").strip()
    if not transcript:
        raise GeminiServiceError("Could not transcribe any speech from the audio clip.", status_code=422)
    return transcript


def _parse_meal_text_sync(text: str) -> ParsedMeal:
    settings = get_settings()
    client = _get_genai_client()

    # IMPORTANT: Do NOT pass frequency_penalty, presence_penalty, temperature, top_p, or top_k.
    config_kwargs: Dict[str, Any] = {
        "response_mime_type": "application/json",
        "response_schema": ParsedMeal,
        "system_instruction": (
            "You are a precise nutrition estimation assistant. "
            "The user input may be in ANY language (including transliterated text like Roman Urdu/Hindi). "
            "Always translate and output ALL text fields ('name', 'quantity', 'confidence_note') strictly in English. "
            "Break down the user's meal description into individual food items with realistic "
            "calories and macronutrients (protein_g, carbs_g, fat_g). "
            "Ensure total_calories, total_protein_g, total_carbs_g, and total_fat_g equal the "
            "sum of the items. Provide a short confidence_note in English noting any assumptions (e.g., portion size)."
        ),
    }
    thinking_config = _build_minimal_thinking_config()
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config

    config = types.GenerateContentConfig(**config_kwargs)

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=f"Estimate calories and macros for this meal: {text}",
        config=config,
    )
    raw_json = (response.text or "").strip()
    if not raw_json:
        raise GeminiServiceError("Empty response received from nutrition parser.")

    try:
        return ParsedMeal.model_validate_json(raw_json)
    except ValidationError as exc:
        logger.warning("Failed to validate Gemini meal JSON: %s", exc)
        raise GeminiServiceError("AI returned an invalid meal structure. Please try again.") from exc


def _parse_activity_text_sync(raw_text: str, weight_kg: float) -> ParsedActivity:
    settings = get_settings()
    client = _get_genai_client()

    # IMPORTANT: Do NOT pass frequency_penalty, presence_penalty, temperature, top_p, or top_k.
    config_kwargs: Dict[str, Any] = {
        "response_mime_type": "application/json",
        "response_schema": ParsedActivity,
        "system_instruction": (
            "You are a precise exercise and calorie-burn estimation assistant. "
            "The user input may be in ANY language (including transliterated text like Roman Urdu/Hindi). "
            "Always translate and output ALL text fields ('name', 'confidence_note') strictly in English. "
            "Break down the user's daily activity description (workouts, cardio, steps, sports) "
            "into individual activity items with realistic duration_min, steps (when mentioned or "
            "applicable), intensity ('low', 'moderate', or 'high'), and calories_burned grounded in "
            "the user's body weight. Ensure total_calories_burned equals the sum of all items' "
            "calories_burned. Include a brief confidence_note in English explaining key assumptions."
        ),
    }
    thinking_config = _build_minimal_thinking_config()
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config

    config = types.GenerateContentConfig(**config_kwargs)

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=(
            f"User body weight: {weight_kg} kg. "
            f"Estimate calories burned for these activities: {raw_text}"
        ),
        config=config,
    )
    raw_json = (response.text or "").strip()
    if not raw_json:
        raise GeminiServiceError("Empty response received from activity parser.")

    try:
        return ParsedActivity.model_validate_json(raw_json)
    except ValidationError as exc:
        logger.warning("Failed to validate Gemini activity JSON: %s", exc)
        raise GeminiServiceError("AI returned an invalid activity structure. Please try again.") from exc


def _parse_smart_entry_sync(raw_text: str, weight_kg: float) -> SmartParsedEntry:
    settings = get_settings()
    client = _get_genai_client()

    # IMPORTANT: Do NOT pass frequency_penalty, presence_penalty, temperature, top_p, or top_k.
    config_kwargs: Dict[str, Any] = {
        "response_mime_type": "application/json",
        "response_schema": SmartParsedEntry,
        "system_instruction": (
            "You are a precise fitness and nutrition logging assistant. "
            "The user input may be in ANY language (including transliterated text like Roman Urdu/Hindi) "
            "or casual spoken phrasing. "
            "Always translate and output ALL text fields ('meal_summary', 'meals[].name', 'meals[].quantity', "
            "'activity_summary', 'activities[].name', 'confidence_note') strictly in clean, polished, natural English. "
            "Analyze the user's single message and automatically separate it into: "
            "(1) 'meal_summary' + 'meals': write 'meal_summary' as a crisp, well-written English phrase describing ONLY "
            "the food/drinks eaten (never include workouts/activities), and list each item with name, quantity, "
            "calories, protein_g, carbs_g, fat_g; "
            "(2) 'activity_summary' + 'activities': write 'activity_summary' as a crisp, well-written English phrase "
            "describing ONLY the physical activities performed (never include food/drinks), and list each activity with "
            "name, duration_min, steps (if mentioned/applicable), intensity ('low', 'moderate', or 'high'), and "
            "calories_burned grounded in the user's body weight. "
            "If only meals are mentioned, leave 'activity_summary'='', 'activities'=[], and total_calories_burned=0. "
            "If only activities are mentioned, leave 'meal_summary'='', 'meals'=[], and meal totals=0. "
            "Ensure all totals equal the exact sum of their respective items. "
            "Include a short confidence_note in English summarizing key assumptions."
        ),
    }
    thinking_config = _build_minimal_thinking_config()
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config

    config = types.GenerateContentConfig(**config_kwargs)

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=(
            f"User body weight: {weight_kg} kg. "
            f"Extract all meals eaten and activities performed from: {raw_text}"
        ),
        config=config,
    )
    raw_json = (response.text or "").strip()
    if not raw_json:
        raise GeminiServiceError("Empty response received from smart parser.")

    try:
        return SmartParsedEntry.model_validate_json(raw_json)
    except ValidationError as exc:
        logger.warning("Failed to validate Gemini smart entry JSON: %s", exc)
        raise GeminiServiceError("AI returned an invalid combined log structure. Please try again.") from exc


def _generate_plan_summary_sync(goal_stats: Dict[str, Any]) -> str:
    settings = get_settings()
    client = _get_genai_client()

    # IMPORTANT: Do NOT pass frequency_penalty, presence_penalty, temperature, top_p, or top_k.
    config_kwargs: Dict[str, Any] = {
        "system_instruction": (
            "You are a supportive, concise fitness coach. "
            "Write exactly 2 to 4 actionable sentences summarizing the user's fat-loss plan "
            "based solely on the provided numbers. Do not recalculate or contradict the numbers."
        ),
    }
    thinking_config = _build_minimal_thinking_config()
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config

    config = types.GenerateContentConfig(**config_kwargs)

    prompt = (
        f"Current weight: {goal_stats['current_weight_kg']} kg, "
        f"Target weight: {goal_stats['target_weight_kg']} kg, "
        f"Pace: {goal_stats['pace']}, "
        f"TDEE: {goal_stats['tdee']} kcal/day, "
        f"Daily calorie target: {goal_stats['daily_calorie_target']} kcal/day, "
        f"Daily deficit target: {goal_stats['daily_deficit_target']} kcal/day, "
        f"Total deficit required: {goal_stats['total_deficit_kcal']} kcal, "
        f"Estimated timeline: {goal_stats['estimated_days']} days. "
        "Give brief, practical onboarding tips for sticking to this plan."
    )

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=prompt,
        config=config,
    )
    summary = (response.text or "").strip()
    if not summary:
        raise GeminiServiceError("Empty response received when generating plan summary.")
    return summary


async def transcribe_audio(audio_bytes: bytes, mime_type: str) -> str:
    try:
        return await asyncio.to_thread(_transcribe_audio_sync, audio_bytes, mime_type)
    except (GeminiRateLimitError, GeminiServiceError):
        raise
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("Gemini rate limit hit during audio transcription.")
            raise GeminiRateLimitError() from exc
        logger.exception("Gemini audio transcription error: %s", exc)
        raise GeminiServiceError("Failed to transcribe audio clip.") from exc


async def parse_meal_text(text: str) -> ParsedMeal:
    try:
        return await asyncio.to_thread(_parse_meal_text_sync, text)
    except (GeminiRateLimitError, GeminiServiceError):
        raise
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("Gemini rate limit hit during meal parsing.")
            raise GeminiRateLimitError() from exc
        logger.exception("Gemini meal parsing error: %s", exc)
        raise GeminiServiceError("Failed to parse meal nutrition.") from exc


async def parse_activity_text(raw_text: str, weight_kg: float | None = None) -> ParsedActivity:
    resolved_weight = float(weight_kg) if weight_kg is not None else 70.0
    try:
        return await asyncio.to_thread(_parse_activity_text_sync, raw_text, resolved_weight)
    except (GeminiRateLimitError, GeminiServiceError):
        raise
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("Gemini rate limit hit during activity parsing.")
            raise GeminiRateLimitError() from exc
        logger.exception("Gemini activity parsing error: %s", exc)
        raise GeminiServiceError("Failed to parse activity calories burned.") from exc


async def parse_smart_entry(raw_text: str, weight_kg: float | None = None) -> SmartParsedEntry:
    resolved_weight = float(weight_kg) if weight_kg is not None else 70.0
    try:
        return await asyncio.to_thread(_parse_smart_entry_sync, raw_text, resolved_weight)
    except (GeminiRateLimitError, GeminiServiceError):
        raise
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("Gemini rate limit hit during smart entry parsing.")
            raise GeminiRateLimitError() from exc
        logger.exception("Gemini smart entry parsing error: %s", exc)
        raise GeminiServiceError("Failed to parse combined meal and activity log.") from exc


async def generate_plan_summary(goal_stats: Dict[str, Any]) -> str:
    try:
        return await asyncio.to_thread(_generate_plan_summary_sync, goal_stats)
    except (GeminiRateLimitError, GeminiServiceError):
        raise
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("Gemini rate limit hit during plan summary generation.")
            raise GeminiRateLimitError() from exc
        logger.exception("Gemini plan summary error: %s", exc)
        raise GeminiServiceError("Failed to generate onboarding plan summary.") from exc
