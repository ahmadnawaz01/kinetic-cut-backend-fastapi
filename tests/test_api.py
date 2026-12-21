import copy
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, patch

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient
from pymongo.errors import DuplicateKeyError

# Ensure test env vars are set before importing app
os.environ.setdefault("MONGODB_URI", "mongodb://localhost:27017")
os.environ.setdefault("MONGODB_DB_NAME", "kinetic_cut_test")
os.environ.setdefault("JWT_SECRET_KEY", "test_super_secret_key_at_least_32_chars_long")
os.environ.setdefault("GEMINI_API_KEY", "test_gemini_key")
os.environ.setdefault("ALLOWED_ORIGINS", "http://localhost:3000")

from app.core.exceptions import GeminiRateLimitError
from app.core.limiter import limiter
from app.db.mongodb import get_database
from app.main import create_app
from app.schemas.log import (
    ActivityItem,
    MealItem,
    ParsedActivity,
    ParsedMeal,
    SmartParsedEntry,
)


@dataclass
class InsertOneResult:
    inserted_id: ObjectId


class FakeCursor:
    def __init__(self, docs: List[Dict[str, Any]]):
        self._docs = docs

    def sort(self, field: str, direction: int):
        reverse = direction < 0
        self._docs = sorted(self._docs, key=lambda d: d.get(field, ""), reverse=reverse)
        return self

    def skip(self, count: int):
        self._docs = self._docs[count:]
        return self

    def limit(self, count: int):
        self._docs = self._docs[:count]
        return self

    async def to_list(self, length: int = 100):
        return [copy.deepcopy(d) for d in self._docs[:length]]


def _matches(doc: Dict[str, Any], query: Dict[str, Any]) -> bool:
    for key, val in query.items():
        if doc.get(key) != val:
            return False
    return True


class FakeCollection:
    def __init__(self, name: str, unique_fields: Optional[List[tuple[str, ...]]] = None):
        self.name = name
        self.unique_fields = unique_fields or []
        self._docs: List[Dict[str, Any]] = []

    async def find_one(self, query: Dict[str, Any], projection: Optional[Dict[str, int]] = None):
        for doc in self._docs:
            if _matches(doc, query):
                result = copy.deepcopy(doc)
                if projection:
                    keep = {k for k, v in projection.items() if v}
                    keep.add("_id")
                    result = {k: v for k, v in result.items() if k in keep}
                return result
        return None

    def find(self, query: Dict[str, Any], projection: Optional[Dict[str, int]] = None):
        matched = [copy.deepcopy(d) for d in self._docs if _matches(d, query)]
        if projection:
            keep = {k for k, v in projection.items() if v}
            keep.add("_id")
            matched = [{k: v for k, v in d.items() if k in keep} for d in matched]
        return FakeCursor(matched)

    async def count_documents(self, query: Dict[str, Any]) -> int:
        return sum(1 for d in self._docs if _matches(d, query))

    async def insert_one(self, doc: Dict[str, Any]) -> InsertOneResult:
        for keys in self.unique_fields:
            for existing in self._docs:
                if all(existing.get(k) == doc.get(k) for k in keys):
                    raise DuplicateKeyError(f"Duplicate key on {keys}")
        new_doc = copy.deepcopy(doc)
        new_doc["_id"] = new_doc.get("_id") or ObjectId()
        self._docs.append(new_doc)
        return InsertOneResult(inserted_id=new_doc["_id"])

    async def update_one(self, query: Dict[str, Any], update: Dict[str, Any]):
        for doc in self._docs:
            if _matches(doc, query):
                if "$set" in update:
                    doc.update(copy.deepcopy(update["$set"]))
                return

    async def update_many(self, query: Dict[str, Any], update: Dict[str, Any]):
        for doc in self._docs:
            if _matches(doc, query):
                if "$set" in update:
                    doc.update(copy.deepcopy(update["$set"]))


class FakeDB:
    def __init__(self):
        self.collections = {
            "users": FakeCollection("users", unique_fields=[("email",)]),
            "goals": FakeCollection("goals"),
            "daily_logs": FakeCollection("daily_logs", unique_fields=[("user_id", "date")]),
        }

    def __getitem__(self, name: str) -> FakeCollection:
        return self.collections[name]

    async def command(self, cmd: str):
        if cmd == "ping":
            return {"ok": 1}
        raise ValueError(f"Unknown command: {cmd}")


@pytest.fixture()
def fake_db():
    return FakeDB()


@pytest.fixture()
def client(fake_db: FakeDB):
    limiter.reset()
    app = create_app()
    app.dependency_overrides[get_database] = lambda: fake_db

    with patch("app.main.connect_to_mongo", new=AsyncMock()), patch(
        "app.main.close_mongo_connection", new=AsyncMock()
    ):
        with TestClient(app) as test_client:
            yield test_client


def _register_user(client: TestClient, email: str = "alex@example.com", name: str = "Alex"):
    resp = client.post(
        "/api/v1/auth/register",
        json={"email": email, "name": name, "password": "StrongPassword123!"},
    )
    assert resp.status_code == 201
    return resp


def _auth_header(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _sample_parsed_meal() -> ParsedMeal:
    return ParsedMeal(
        items=[
            MealItem(
                name="Grilled Chicken Breast",
                quantity="200g",
                calories=330.0,
                protein_g=62.0,
                carbs_g=0.0,
                fat_g=7.2,
            ),
            MealItem(
                name="Steamed Rice",
                quantity="1 cup",
                calories=205.0,
                protein_g=4.3,
                carbs_g=44.5,
                fat_g=0.4,
            ),
        ],
        total_calories=535.0,
        total_protein_g=66.3,
        total_carbs_g=44.5,
        total_fat_g=7.6,
        confidence_note="Estimated using standard cooked weights.",
    )


def test_health_endpoint_and_security_headers(client: TestClient):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"


def test_auth_lifecycle_never_leaks_password_hash(client: TestClient):
    reg = _register_user(client)
    data = reg.json()
    assert "access_token" in data
    assert "password_hash" not in data["user"]
    assert "refresh_token" in reg.cookies

    token = data["access_token"]
    me = client.get("/api/v1/auth/me", headers=_auth_header(token))
    assert me.status_code == 200
    assert me.json()["email"] == "alex@example.com"
    assert "password_hash" not in me.json()

    login = client.post(
        "/api/v1/auth/login",
        json={"email": "alex@example.com", "password": "StrongPassword123!"},
    )
    assert login.status_code == 200
    assert "password_hash" not in login.json()["user"]

    refresh = client.post("/api/v1/auth/refresh")
    assert refresh.status_code == 200
    assert "access_token" in refresh.json()

    logout = client.post("/api/v1/auth/logout")
    assert logout.status_code == 200


def test_goals_creation_deactivates_previous_goal(client: TestClient):
    token = _register_user(client).json()["access_token"]

    with patch(
        "app.routers.goals.generate_plan_summary",
        new=AsyncMock(return_value="Stay consistent with protein and hit your daily deficit target."),
    ):
        g1 = client.post(
            "/api/v1/goals",
            headers=_auth_header(token),
            json={
                "gender": "male",
                "age": 30,
                "height_cm": 180,
                "current_weight_kg": 85,
                "target_weight_kg": 75,
                "activity_level": "moderate",
                "pace": "moderate",
                "start_date": "2026-12-01",
            },
        )
        assert g1.status_code == 201
        assert g1.json()["is_active"] is True

        g2 = client.post(
            "/api/v1/goals",
            headers=_auth_header(token),
            json={
                "gender": "male",
                "age": 30,
                "height_cm": 180,
                "current_weight_kg": 84,
                "target_weight_kg": 76,
                "activity_level": "moderate",
                "pace": "aggressive",
                "start_date": "2026-12-10",
            },
        )
        assert g2.status_code == 201
        assert g2.json()["id"] != g1.json()["id"]

    active = client.get("/api/v1/goals/active", headers=_auth_header(token))
    assert active.status_code == 200
    assert active.json()["id"] == g2.json()["id"]
    assert active.json()["pace"] == "aggressive"


def test_meal_logging_two_step_dashboard_and_idor(client: TestClient):
    token_a = _register_user(client, email="usera@example.com", name="User A").json()["access_token"]
    token_b = _register_user(client, email="userb@example.com", name="User B").json()["access_token"]

    with patch(
        "app.routers.goals.generate_plan_summary",
        new=AsyncMock(return_value="Great plan!"),
    ):
        goal_resp = client.post(
            "/api/v1/goals",
            headers=_auth_header(token_a),
            json={
                "gender": "male",
                "age": 30,
                "height_cm": 180,
                "current_weight_kg": 85,
                "target_weight_kg": 75,
                "activity_level": "moderate",
                "pace": "moderate",
                "start_date": "2026-12-19",
            },
        )
        assert goal_resp.status_code == 201
        tdee = goal_resp.json()["tdee"]

    parsed_meal = _sample_parsed_meal()

    # Step 1a: parse-voice
    with patch(
        "app.routers.logs.transcribe_audio",
        new=AsyncMock(return_value="200g grilled chicken and 1 cup rice"),
    ), patch("app.routers.logs.parse_meal_text", new=AsyncMock(return_value=parsed_meal)):
        pv = client.post(
            "/api/v1/logs/parse-voice",
            headers=_auth_header(token_a),
            files={"file": ("meal.webm", b"fake-audio-bytes", "audio/webm;codecs=opus")},
        )
        assert pv.status_code == 200
        assert pv.json()["raw_text"] == "200g grilled chicken and 1 cup rice"
        assert pv.json()["parsed_meal"]["total_calories"] == 535.0

    # Unsupported MIME type rejected
    bad_mime = client.post(
        "/api/v1/logs/parse-voice",
        headers=_auth_header(token_a),
        files={"file": ("meal.txt", b"not audio", "text/plain")},
    )
    assert bad_mime.status_code == 415

    # Oversized (>10MB) upload rejected
    too_big = client.post(
        "/api/v1/logs/parse-voice",
        headers=_auth_header(token_a),
        files={"file": ("big.wav", b"0" * (10 * 1024 * 1024 + 1), "audio/wav")},
    )
    assert too_big.status_code == 413

    # Step 1b: parse-text
    with patch("app.routers.logs.parse_meal_text", new=AsyncMock(return_value=parsed_meal)):
        pt = client.post(
            "/api/v1/logs/parse-text",
            headers=_auth_header(token_a),
            json={"text": "chicken and rice"},
        )
        assert pt.status_code == 200

    # Step 2: confirm entry on day 1 and day 2
    for log_date in ("2026-12-19", "2026-12-20"):
        confirm = client.post(
            "/api/v1/logs/confirm",
            headers=_auth_header(token_a),
            json={
                "date": log_date,
                "source": "voice",
                "raw_text": "chicken and rice",
                "items": [item.model_dump() for item in parsed_meal.items],
                "calories": 535.0,
                "protein_g": 66.3,
                "carbs_g": 44.5,
                "fat_g": 7.6,
            },
        )
        assert confirm.status_code == 201
        assert confirm.json()["total_calories"] == 535.0
        assert confirm.json()["day_deficit"] == round(tdee - 535.0, 1)

    entry_id = confirm.json()["entries"][0]["entry_id"]

    # IDOR check: User B cannot delete User A's entry
    idor_del = client.delete(
        f"/api/v1/logs/2026-12-20/entries/{entry_id}",
        headers=_auth_header(token_b),
    )
    assert idor_del.status_code == 404

    # Dashboard check for User A on day 2
    dash = client.get("/api/v1/dashboard?date=2026-12-20", headers=_auth_header(token_a))
    assert dash.status_code == 200
    d = dash.json()
    assert d["day_number"] == 2
    assert d["logging_streak"] == 2
    assert d["total_calories"] == 535.0
    assert d["cumulative_deficit"] == round((tdee - 535.0) * 2, 1)

    # History pagination check
    hist = client.get("/api/v1/logs/history?page=1&limit=10", headers=_auth_header(token_a))
    assert hist.status_code == 200
    assert hist.json()["total"] == 2
    assert hist.json()["items"][0]["date"] == "2026-12-20"

    # Delete own entry -> no entries/activities left, so day_deficit becomes None (no phantom deficit)
    own_del = client.delete(
        f"/api/v1/logs/2026-12-20/entries/{entry_id}",
        headers=_auth_header(token_a),
    )
    assert own_del.status_code == 200
    assert own_del.json()["total_calories"] == 0.0
    assert own_del.json()["day_deficit"] is None

    # Confirm cumulative_deficit on 2026-12-20 only counts 2026-12-19 (not the empty 2026-12-20)
    dash_after_del = client.get("/api/v1/dashboard?date=2026-12-20", headers=_auth_header(token_a))
    assert dash_after_del.status_code == 200
    assert dash_after_del.json()["day_deficit"] is None
    assert dash_after_del.json()["cumulative_deficit"] == round(tdee - 535.0, 1)


def test_gemini_429_returns_clean_json(client: TestClient):
    token = _register_user(client, email="rate@example.com").json()["access_token"]
    with patch("app.routers.logs.parse_meal_text", side_effect=GeminiRateLimitError()):
        resp = client.post(
            "/api/v1/logs/parse-text",
            headers=_auth_header(token),
            json={"text": "oatmeal with berries"},
        )
    assert resp.status_code == 429
    assert resp.json()["error"] == "ai_rate_limit_exceeded"


def _sample_parsed_activity() -> ParsedActivity:
    return ParsedActivity(
        activities=[
            ActivityItem(
                name="Brisk Walking",
                duration_min=45.0,
                steps=5200,
                intensity="moderate",
                calories_burned=240.0,
            ),
            ActivityItem(
                name="Weightlifting",
                duration_min=30.0,
                steps=None,
                intensity="high",
                calories_burned=180.0,
            ),
        ],
        total_calories_burned=420.0,
        confidence_note="Estimated using user body weight of 80 kg.",
    )


def test_goal_with_height_feet_and_manual_maintenance(client: TestClient):
    token = _register_user(client, email="feet@example.com").json()["access_token"]

    with patch(
        "app.routers.goals.generate_plan_summary",
        new=AsyncMock(return_value="Custom maintenance plan looks great."),
    ):
        resp = client.post(
            "/api/v1/goals",
            headers=_auth_header(token),
            json={
                "gender": "male",
                "age": 29,
                "height_feet": 5,
                "height_inches": 10,
                "current_weight_kg": 80,
                "target_weight_kg": 74,
                "current_bf_pct": 21.0,
                "target_bf_pct": 14.0,
                "activity_level": "sedentary",
                "maintenance_mode": "manual",
                "manual_tdee": 2500.0,
                "manual_daily_deficit_kcal": 600.0,
                "pace": "custom",
                "start_date": "2026-12-20",
            },
        )
    assert resp.status_code == 201
    g = resp.json()
    assert g["height_cm"] == 177.8
    assert g["height_feet"] == 5
    assert g["height_inches"] == 10
    assert g["maintenance_mode"] == "manual"
    assert g["tdee"] == 2500.0
    assert g["manual_daily_deficit_kcal"] == 600.0
    assert g["daily_deficit_target"] == 600.0
    assert g["daily_calorie_target"] == 1900.0
    assert g["pace"] == "custom"


def test_activity_logging_dashboard_selective_date_and_idor(client: TestClient):
    token_a = _register_user(client, email="acta@example.com", name="Act A").json()["access_token"]
    token_b = _register_user(client, email="actb@example.com", name="Act B").json()["access_token"]

    with patch(
        "app.routers.goals.generate_plan_summary",
        new=AsyncMock(return_value="Sedentary baseline set for dynamic activity logging."),
    ):
        goal_resp = client.post(
            "/api/v1/goals",
            headers=_auth_header(token_a),
            json={
                "gender": "male",
                "age": 30,
                "height_cm": 180,
                "current_weight_kg": 80,
                "target_weight_kg": 75,
                "activity_level": "sedentary",
                "pace": "moderate",
                "start_date": "2026-12-18",
            },
        )
        assert goal_resp.status_code == 201
        baseline_tdee = goal_resp.json()["tdee"]
        total_deficit_goal = goal_resp.json()["total_deficit_kcal"]

    parsed_activity = _sample_parsed_activity()
    parsed_meal = _sample_parsed_meal()

    # Activity parse-text (preview only, no DB write)
    with patch(
        "app.routers.logs.parse_activity_text",
        new=AsyncMock(return_value=parsed_activity),
    ) as mock_parse:
        pa = client.post(
            "/api/v1/logs/activity/parse-text",
            headers=_auth_header(token_a),
            json={"text": "45 min brisk walk and 30 min weightlifting"},
        )
        assert pa.status_code == 200
        assert pa.json()["parsed_activity"]["total_calories_burned"] == 420.0
        mock_parse.assert_awaited_once_with(
            "45 min brisk walk and 30 min weightlifting",
            weight_kg=80.0,
        )

    # Confirm meal on a selective/special date
    special_date = "2026-12-19"
    meal_confirm = client.post(
        "/api/v1/logs/confirm",
        headers=_auth_header(token_a),
        json={
            "date": special_date,
            "source": "text",
            "raw_text": "chicken and rice",
            "items": [item.model_dump() for item in parsed_meal.items],
            "calories": 535.0,
            "protein_g": 66.3,
            "carbs_g": 44.5,
            "fat_g": 7.6,
        },
    )
    assert meal_confirm.status_code == 201

    # Confirm activity on the same date
    act_confirm = client.post(
        "/api/v1/logs/activity/confirm",
        headers=_auth_header(token_a),
        json={
            "date": special_date,
            "source": "voice",
            "raw_text": "45 min brisk walk and 30 min weightlifting",
            "activities": [item.model_dump() for item in parsed_activity.activities],
            "calories_burned": 420.0,
        },
    )
    assert act_confirm.status_code == 201
    act_data = act_confirm.json()
    assert act_data["total_calories"] == 535.0
    assert act_data["total_calories_burned"] == 420.0
    expected_deficit = round((baseline_tdee + 420.0) - 535.0, 1)
    assert act_data["day_deficit"] == expected_deficit
    activity_id = act_data["activity_entries"][0]["activity_id"]

    # Selective day lookup
    by_date = client.get(f"/api/v1/logs/{special_date}", headers=_auth_header(token_a))
    assert by_date.status_code == 200
    assert len(by_date.json()["entries"]) == 1
    assert len(by_date.json()["activity_entries"]) == 1

    # Dashboard reflects burned calories, effective_tdee, and all three deficit scores
    dash = client.get(f"/api/v1/dashboard?date={special_date}", headers=_auth_header(token_a))
    assert dash.status_code == 200
    d = dash.json()
    assert d["total_calories_burned"] == 420.0
    assert d["effective_tdee"] == round(baseline_tdee + 420.0, 1)
    assert d["calories_remaining"] == round((goal_resp.json()["daily_calorie_target"] + 420.0) - 535.0, 1)
    assert d["total_deficit_kcal"] == total_deficit_goal
    assert d["day_deficit"] == expected_deficit
    assert d["cumulative_deficit"] == expected_deficit
    assert len(d["activity_entries"]) == 1
    assert d["macros"]["protein_g"] == 66.3
    assert d["macros"]["carbs_g"] == 44.5
    assert d["macros"]["fat_g"] == 7.6
    macro_pct_sum = round(
        d["macros"]["protein_pct"] + d["macros"]["carbs_pct"] + d["macros"]["fat_pct"],
        1,
    )
    assert macro_pct_sum == 100.0

    # Cross-user IDOR protection
    idor_del = client.delete(
        f"/api/v1/logs/{special_date}/activities/{activity_id}",
        headers=_auth_header(token_b),
    )
    assert idor_del.status_code == 404

    # Delete own activity recalculates day_deficit cleanly
    own_del = client.delete(
        f"/api/v1/logs/{special_date}/activities/{activity_id}",
        headers=_auth_header(token_a),
    )
    assert own_del.status_code == 200
    assert own_del.json()["total_calories_burned"] == 0.0
    assert own_del.json()["day_deficit"] == round(baseline_tdee - 535.0, 1)


def test_smart_auto_log_text_and_voice(client: TestClient):
    token = _register_user(client, email="smart@example.com", name="Smart User").json()["access_token"]

    with patch(
        "app.routers.goals.generate_plan_summary",
        new=AsyncMock(return_value="Smart logging enabled."),
    ):
        goal_resp = client.post(
            "/api/v1/goals",
            headers=_auth_header(token),
            json={
                "gender": "male",
                "age": 30,
                "height_cm": 180,
                "current_weight_kg": 82,
                "target_weight_kg": 76,
                "activity_level": "sedentary",
                "pace": "moderate",
                "start_date": "2026-12-20",
            },
        )
        assert goal_resp.status_code == 201
        baseline_tdee = goal_resp.json()["tdee"]

    combined_parsed = SmartParsedEntry(
        meal_summary="200g grilled chicken breast",
        meals=[
            MealItem(
                name="Grilled Chicken Breast",
                quantity="200g",
                calories=330.0,
                protein_g=62.0,
                carbs_g=0.0,
                fat_g=7.2,
            )
        ],
        total_meal_calories=330.0,
        total_protein_g=62.0,
        total_carbs_g=0.0,
        total_fat_g=7.2,
        activity_summary="45 minutes of brisk walking (5,000 steps)",
        activities=[
            ActivityItem(
                name="Brisk Walking",
                duration_min=45.0,
                steps=5000,
                intensity="moderate",
                calories_burned=250.0,
            )
        ],
        total_calories_burned=250.0,
        confidence_note="Estimated using 82 kg body weight.",
    )

    # Smart text auto-saves BOTH meal and activity in one call
    with patch("app.routers.logs.parse_smart_entry", new=AsyncMock(return_value=combined_parsed)):
        r_text = client.post(
            "/api/v1/logs/smart/text",
            headers=_auth_header(token),
            json={
                "text": "I ate 200g grilled chicken and went for a 45 minute brisk walk",
                "date": "2026-12-20",
            },
        )
    assert r_text.status_code == 201
    data = r_text.json()
    assert data["source"] == "text"
    assert data["meals_added"] == 1
    assert data["activities_added"] == 1
    assert data["daily_log"]["total_calories"] == 330.0
    assert data["daily_log"]["total_calories_burned"] == 250.0
    assert data["daily_log"]["entries"][0]["raw_text"] == "200g grilled chicken breast"
    assert data["daily_log"]["activity_entries"][0]["raw_text"] == "45 minutes of brisk walking (5,000 steps)"
    assert (
        data["daily_log"]["entries"][0]["raw_text"]
        != data["daily_log"]["activity_entries"][0]["raw_text"]
    )
    assert data["daily_log"]["day_deficit"] == round((baseline_tdee + 250.0) - 330.0, 1)

    # Smart voice auto-saves BOTH meal and activity on the same date (accumulates totals)
    with patch(
        "app.routers.logs.transcribe_audio",
        new=AsyncMock(return_value="200g grilled chicken and 45 min walk"),
    ), patch("app.routers.logs.parse_smart_entry", new=AsyncMock(return_value=combined_parsed)):
        r_voice = client.post(
            "/api/v1/logs/smart/voice",
            headers=_auth_header(token),
            files={"file": ("smart.webm", b"fake-audio-bytes", "audio/webm")},
            data={"date": "2026-12-20"},
        )
    assert r_voice.status_code == 201
    vdata = r_voice.json()
    assert vdata["source"] == "voice"
    assert vdata["daily_log"]["total_calories"] == 660.0
    assert vdata["daily_log"]["total_calories_burned"] == 500.0
    assert vdata["daily_log"]["day_deficit"] == round((baseline_tdee + 500.0) - 660.0, 1)

    # Empty extraction returns 422 cleanly without saving
    empty_parsed = SmartParsedEntry(
        meals=[],
        activities=[],
        confidence_note="No food or activity detected.",
    )
    with patch("app.routers.logs.parse_smart_entry", new=AsyncMock(return_value=empty_parsed)):
        r_empty = client.post(
            "/api/v1/logs/smart/text",
            headers=_auth_header(token),
            json={"text": "hello how are you"},
        )
    assert r_empty.status_code == 422


def test_token_has_no_exp_and_revokes_on_relogin_and_logout(client: TestClient):
    from jose import jwt

    reg = _register_user(client, email="persist@example.com", name="Persist User")
    data = reg.json()
    assert data["expires_in"] is None
    token_1 = data["access_token"]

    # Confirm no 'exp' claim is present in the JWT payload
    claims = jwt.get_unverified_claims(token_1)
    assert "exp" not in claims
    assert "sid" in claims

    # Token works immediately
    assert client.get("/api/v1/auth/me", headers=_auth_header(token_1)).status_code == 200

    # Sign in again -> rotates active_session_id, revoking token_1 immediately
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "persist@example.com", "password": "StrongPassword123!"},
    )
    assert login_resp.status_code == 200
    assert login_resp.json()["expires_in"] is None
    token_2 = login_resp.json()["access_token"]

    assert client.get("/api/v1/auth/me", headers=_auth_header(token_1)).status_code == 401
    assert client.get("/api/v1/auth/me", headers=_auth_header(token_2)).status_code == 200

    # Sign out -> clears active_session_id, revoking token_2 immediately
    logout_resp = client.post("/api/v1/auth/logout", headers=_auth_header(token_2))
    assert logout_resp.status_code == 200
    assert client.get("/api/v1/auth/me", headers=_auth_header(token_2)).status_code == 401
