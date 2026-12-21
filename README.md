# Kinetic Cut Backend API

Production-ready, async **FastAPI (Python 3.11+)** backend for a voice-first fitness & calorie-deficit tracker PWA, powered by **MongoDB Atlas (`motor`)** and **Google GenAI (`google-genai`)**.

---

## Table of Contents

1. [Tech Stack](#tech-stack)
2. [Architecture & Request Flow](#architecture--request-flow)
3. [Project Structure](#project-structure)
4. [Environment Variables (`.env`)](#environment-variables-env)
5. [Local Setup, Running & Testing](#local-setup-running--testing)
6. [MongoDB Atlas Collections & Indexes](#mongodb-atlas-collections--indexes)
7. [Deterministic Math Engine](#deterministic-math-engine)
8. [Gemini AI Pipeline](#gemini-ai-pipeline)
9. [API Endpoints Reference (`/api/v1`)](#api-endpoints-reference-apiv1)
   - [Health](#health)
   - [Auth](#auth)
   - [Goals](#goals)
   - [Meal Logging](#meal-logging)
   - [Dashboard & History](#dashboard--history)
10. [Error Response Format](#error-response-format)
11. [CORS & Security Notes](#cors--security-notes)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | FastAPI (async) + Uvicorn |
| Validation & Config | Pydantic v2 + `pydantic-settings` |
| Database | MongoDB Atlas via `motor` (async driver) |
| Authentication | JWT (`python-jose`) access tokens + `HttpOnly` refresh cookie + `passlib[bcrypt]` |
| Rate Limiting | SlowAPI |
| AI — Speech-to-Text | `gemini-transcribe-1` (`google-genai`, `v1beta` API version) |
| AI — Nutrition & Tips | `gemini-3.5-flash-lite` (`google-genai`, `v1` API version, Structured Outputs + `ThinkingLevel.MINIMAL`) |
| Testing | `pytest`, `pytest-asyncio`, `httpx` / `TestClient` |

---

## Architecture & Request Flow

```mermaid
flowchart LR
    Client["PWA / Swagger / curl"] --> MW["Middleware\n(CORS + Security Headers + SlowAPI)"]
    MW --> Routers["FastAPI Routers\n(/api/v1/*)"]
    Routers --> Auth["Security Layer\n(JWT + get_current_user)"]
    Routers --> Math["math_engine.py\n(Mifflin-St Jeor BMR/TDEE/Deficit)"]
    Routers --> AI["gemini_service.py"]
    AI --> Transcribe["gemini-transcribe-1\n(v1beta)"]
    AI --> Flash["gemini-3.5-flash-lite\n(v1, Structured JSON)"]
    Routers --> DB["MongoDB Atlas (motor)\nusers | goals | daily_logs"]
```

### Design Principles
- **Two-Step Meal Confirm Flow:** AI parses voice/text into a preview (`parse-voice` / `parse-text`) without writing to the database. The user reviews or edits the estimate and calls `confirm` to persist it.
- **Deterministic Core Math:** BMR, TDEE, fat-loss kcal required, daily target, and estimated days are always computed in Python (`app/services/math_engine.py`) — never delegated to an LLM.
- **Strict Ownership Enforcement:** Every goal, log, dashboard, and delete query scopes by `user_id == str(current_user["_id"])` to prevent IDOR.

---

## Project Structure

```text
app/
├── main.py                  # FastAPI app, lifespan (Mongo connect/indexes), CORS, SlowAPI, security headers, global error handlers
├── core/
│   ├── config.py            # pydantic-settings loading .env
│   ├── exceptions.py        # AppError, GeminiRateLimitError (429), GeminiServiceError (502/422)
│   ├── limiter.py           # Shared SlowAPI Limiter instance
│   └── security.py          # bcrypt hashing, JWT access/refresh tokens, cookie helpers, get_current_user
├── db/
│   └── mongodb.py           # Async Motor client, database getter, startup index creation
├── schemas/
│   ├── auth.py              # Register, Login, Token, UserPublic, Message schemas
│   ├── goal.py              # GoalCreateRequest (with cross-field validation), GoalResponse
│   └── log.py               # MealItem, ParsedMeal, ParseText, ConfirmLog, DailyLog, History, Dashboard schemas
├── services/
│   ├── math_engine.py       # Deterministic Mifflin-St Jeor BMR/TDEE, deficit & timeline math
│   └── gemini_service.py    # gemini-transcribe-1 (v1beta) & gemini-3.5-flash-lite (v1) integration
└── routers/
    ├── health.py            # GET /api/v1/health
    ├── auth.py              # /api/v1/auth/*
    ├── goals.py             # /api/v1/goals/*
    ├── logs.py              # /api/v1/logs/*
    └── dashboard.py         # GET /api/v1/dashboard
tests/
├── test_math_engine.py      # Unit tests for deterministic fitness math
└── test_api.py              # API lifecycle, auth, goals, logging, dashboard, IDOR & 429 tests
requirements.txt
.env.example
README.md
```

---

## Environment Variables (`.env`)

Copy `.env.example` to `.env` and fill in your values:

```env
# MongoDB Atlas
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DB_NAME=kinetic_cut

# Auth Security (generate with: openssl rand -hex 32)
# Note: config.py accepts either JWT_SECRET_KEY or JWT_SECRET
JWT_SECRET_KEY=replace_with_a_strong_random_secret_key
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30
REFRESH_TOKEN_EXPIRE_DAYS=7

# Google Gemini AI (single API key for both models)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_TRANSCRIBE_MODEL=gemini-transcribe-1
GEMINI_MODEL=gemini-3.5-flash-lite

# App Environment & CORS
ENVIRONMENT=development
# '*' allows all origins (reflects Origin header so cookies/credentials still work).
# For strict production deployments, set a comma-separated list, e.g.:
# ALLOWED_ORIGINS=https://your-pwa-domain.com,http://localhost:5173
ALLOWED_ORIGINS=*
```

| Variable | Required | Default | Description |
|---|---|---|---|
| `MONGODB_URI` | Yes | — | MongoDB Atlas connection URI |
| `MONGODB_DB_NAME` | No | `kinetic_cut` | Database name |
| `JWT_SECRET_KEY` (alias: `JWT_SECRET`) | Yes | — | Secret key for signing JWTs (min 16 chars) |
| `JWT_ALGORITHM` | No | `HS256` | JWT signing algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | No | `30` | Access token lifetime in minutes |
| `REFRESH_TOKEN_EXPIRE_DAYS` | No | `7` | Refresh token cookie lifetime in days |
| `GEMINI_API_KEY` | Yes | — | Single Google Gemini API key |
| `GEMINI_TRANSCRIBE_MODEL` | No | `gemini-transcribe-1` | Audio transcription model (`v1beta`) |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Structured meal parser & onboarding summary model (`v1`) |
| `ENVIRONMENT` | No | `development` | Set to `production` to enable `Secure` cookies & HSTS |
| `ALLOWED_ORIGINS` | No | `*` | `*` allows all origins with credentials; or comma-separated allowlist |

---

## Local Setup, Running & Testing

### 1. Create & activate virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure `.env`
```powershell
Copy-Item .env.example .env
# Then edit .env with your MongoDB URI, JWT secret, and Gemini API key
```

### 4. Start the development server
```powershell
uvicorn app.main:app --reload
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

### 5. Run automated tests
```powershell
pytest -v
```

---

## MongoDB Atlas Collections & Indexes

Indexes are automatically ensured at server startup in `app/db/mongodb.py`.

1. **`users`**
   - Document: `{ _id, email, name, password_hash, created_at }`
   - Index: `uniq_users_email` — unique on `{ email: 1 }`
2. **`goals`**
   - Document: `{ _id, user_id, gender, age, height_cm, height_feet, height_inches, current_weight_kg, target_weight_kg, current_bf_pct, target_bf_pct, activity_level, maintenance_mode, manual_tdee, pace, bmr, tdee, daily_calorie_target, daily_deficit_target, total_deficit_kcal, estimated_days, start_date, ai_summary, is_active, created_at }`
   - Index: `idx_goals_user_active` — `{ user_id: 1, is_active: 1 }`
   - Behavior: Creating a new goal sets any previous active goal for that user to `is_active: false`.
3. **`daily_logs`**
   - Document:
     ```json
     {
       "_id": "...",
       "user_id": "...",
       "date": "2026-12-20",
       "entries": [
         { "entry_id": "...", "source": "voice|text", "raw_text": "...", "items": [], "calories": 535.0, "protein_g": 66.3, "carbs_g": 44.5, "fat_g": 7.6, "created_at": "..." }
       ],
       "total_calories": 535.0,
       "activity_entries": [
         { "activity_id": "...", "source": "voice|text", "raw_text": "...", "activities": [], "calories_burned": 420.0, "created_at": "..." }
       ],
       "total_calories_burned": 420.0,
       "day_deficit": 2020.0,
       "created_at": "...",
       "updated_at": "..."
     }
     ```
   - Indexes:
     - `uniq_daily_logs_user_date` — unique compound on `{ user_id: 1, date: 1 }`
     - `idx_daily_logs_user_date_desc` — `{ user_id: 1, date: -1 }` for paginated history

---

## Deterministic Math Engine

Implemented in `app/services/math_engine.py`:

- **Mifflin-St Jeor BMR:**
  - Male: `10 * weight_kg + 6.25 * height_cm - 5 * age + 5`
  - Female: `10 * weight_kg + 6.25 * height_cm - 5 * age - 161`
- **Activity Multipliers (`TDEE = BMR * multiplier`):**
  - `sedentary`: `1.2` | `light`: `1.375` | `moderate`: `1.55` | `active`: `1.725` | `very_active`: `1.9`
- **Fat Loss Required:**
  - From `target_weight_kg`: `current_weight_kg - target_weight_kg`
  - From `target_bf_pct` (with `current_bf_pct`): preserves lean body mass:
    `lbm = current_weight_kg * (1 - current_bf_pct / 100)`
    `target_weight_kg = lbm / (1 - target_bf_pct / 100)`
- **Total Cumulative Deficit:** `fat_loss_kg * 7700 kcal`
- **Pace Mapping:** `slow`: `300 kcal/day` | `moderate`: `500 kcal/day` | `aggressive`: `750 kcal/day`
- **Safe Calorie Floor:** `1200 kcal` (female) / `1500 kcal` (male)
- **Estimated Days:** `ceil(total_deficit_kcal / daily_deficit_target)`
- **Daily Deficit (`calculate_day_deficit`):** `day_deficit = (baseline_tdee + total_calories_burned) - total_calories_eaten` (positive = deficit, negative = surplus; `null` if a day has no meals and no activities logged)
- **Effective TDEE:** `effective_tdee = round(active_goal.tdee + total_calories_burned, 1)`
- **Calories Remaining:** `calories_remaining = round((daily_calorie_target + total_calories_burned) - total_calories, 1)`
- **Cumulative Deficit (as of `date`):** Sum of `day_deficit` across non-empty days where `goal.start_date <= log.date <= date` (prevents future days from leaking into historical dashboard views and prevents deleted/empty days from inflating progress)

> **Avoiding Double-Counting Activity Burn:** If a user logs daily workouts, cardio, steps, or sports dynamically via the activity endpoints, set `activity_level: "sedentary"` on their goal so workout calories aren't counted twice.

---

## Gemini AI Pipeline

Implemented in `app/services/gemini_service.py`:

- **Audio Transcription (`gemini-transcribe-1`):**
  - Uses a dedicated client configured with `http_options={"api_version": "v1beta"}` (where `gemini-transcribe-1` is served).
  - Supports **any spoken language** and automatically transcribes/translates the output into **English**.
  - Supports `audio/webm`, `audio/mp4`, `audio/aac`, `audio/m4a` (and `audio/x-m4a`), `audio/wav` (`audio/x-wav`, `audio/wave`), and `audio/ogg` (including codec suffixes like `audio/webm;codecs=opus`).
  - Max file size: **10 MB**.
  - Reused by meal, activity, and smart voice logging.
- **Meal Parsing, Activity Parsing, Smart Auto-Log & Plan Summary (`gemini-3.5-flash-lite`):**
  - Accepts **any input language** (including transliterated text like Roman Urdu/Hindi) and always outputs all logged item names, quantities, activity names, and `confidence_note` strictly in **English**.
  - Uses Pydantic **Structured Outputs** (`response_mime_type="application/json"`, `response_schema=ParsedMeal` / `ParsedActivity` / `SmartParsedEntry`).
  - Activity parsing (`parse_activity_text`) injects the user's active goal `current_weight_kg` (or defaults to `70.0 kg`) so calorie-burn estimates are grounded in body weight.
  - Uses `ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)` when supported by the SDK.
  - Never passes unsupported parameters (`frequency_penalty`, `presence_penalty`, `temperature`, `top_p`, `top_k`).
  - Maps upstream HTTP `429` / `RESOURCE_EXHAUSTED` errors cleanly to HTTP `429 Too Many Requests` JSON.

---

## API Endpoints Reference (`/api/v1`)

All protected endpoints require the header:
```http
Authorization: Bearer <access_token>
```

### Health

#### `GET /api/v1/health`
Checks MongoDB Atlas connectivity via `ping`. No authentication required.

**Response `200 OK`:**
```json
{
  "status": "ok"
}
```

**Error `503 Service Unavailable`:** `{ "detail": "Database unavailable." }`

---

### Auth

#### `POST /api/v1/auth/register`
Rate limit: `5/minute` | Auth: None | Sets `refresh_token` HttpOnly cookie (`SameSite=Lax`, `Secure` in production, `Path=/api/v1/auth`).

**Request Body:**
```json
{
  "email": "alex@example.com",
  "name": "Alex",
  "password": "StrongPassword123!"
}
```

**Response `201 Created`:**
```json
{
  "access_token": "<jwt_access_token>",
  "token_type": "bearer",
  "expires_in": null,
  "user": {
    "id": "6765...",
    "email": "alex@example.com",
    "name": "Alex",
    "created_at": "2026-12-20T14:30:00Z"
  }
}
```
*Session behavior:* Tokens have no time-based expiration (`expires_in: null`) and stay valid until the user **signs out** (`POST /api/v1/auth/logout`) or **signs in again** (`POST /api/v1/auth/login`), which rotates/clears `active_session_id` in MongoDB and immediately revokes the previous token.

**Errors:** `409 Conflict` (email already registered), `422 Unprocessable Entity` (validation), `429 Too Many Requests` (rate limit).

---

#### `POST /api/v1/auth/login`
Rate limit: `10/minute` | Auth: None | Sets `refresh_token` HttpOnly cookie.

**Request Body:**
```json
{
  "email": "alex@example.com",
  "password": "StrongPassword123!"
}
```

**Response `200 OK`:** Same schema as `/auth/register`.

**Errors:** `401 Unauthorized` (invalid credentials), `429 Too Many Requests`.

---

#### `POST /api/v1/auth/refresh`
Rate limit: `20/minute` | Auth: `refresh_token` HttpOnly cookie. Rotates both access token and refresh cookie.

**Request:** No body required (send cookies, e.g., `credentials: "include"` in fetch).

**Response `200 OK`:** Same schema as `/auth/register`.

**Errors:** `401 Unauthorized` (missing/invalid/expired refresh cookie).

---

#### `POST /api/v1/auth/logout`
Rate limit: `20/minute` | Auth: None. Clears the `refresh_token` cookie.

**Response `200 OK`:**
```json
{
  "message": "Logged out successfully."
}
```

---

#### `GET /api/v1/auth/me`
Rate limit: `60/minute` | Auth: Bearer token.

**Response `200 OK`:**
```json
{
  "id": "6765...",
  "email": "alex@example.com",
  "name": "Alex",
  "created_at": "2026-12-20T14:30:00Z"
}
```

---

### Goals

#### `POST /api/v1/goals`
Auth: Bearer token. Validates inputs, converts height in feet (+ optional inches) to `height_cm` if provided, computes exact BMR/TDEE (or uses `manual_tdee` when `maintenance_mode="manual"`), calculates deficit/days via `math_engine.py`, generates a 2–4 sentence `ai_summary` via `gemini-3.5-flash-lite`, deactivates previous active goals, and saves the new active goal.

**Request Body (full manual mode — height in feet/inches, body fat %, manual maintenance calories & manual daily deficit goal):**
```json
{
  "gender": "male",
  "age": 29,
  "height_feet": 5,
  "height_inches": 10,
  "current_weight_kg": 80,
  "target_weight_kg": 74,
  "current_bf_pct": 21,
  "target_bf_pct": 14,
  "activity_level": "sedentary",
  "maintenance_mode": "manual",
  "manual_tdee": 2500,
  "manual_daily_deficit_kcal": 600,
  "pace": "custom",
  "start_date": "2026-12-20"
}
```
*Alternative:* Instead of `manual_daily_deficit_kcal`, you can pass `manual_daily_calorie_target` (e.g. `1900`) to automatically derive `daily_deficit_target = tdee - manual_daily_calorie_target`.

**Request Body (auto maintenance with `height_cm` and target weight):**
```json
{
  "gender": "male",
  "age": 30,
  "height_cm": 180,
  "current_weight_kg": 85,
  "target_weight_kg": 75,
  "activity_level": "moderate",
  "maintenance_mode": "auto",
  "pace": "moderate",
  "start_date": "2026-12-20"
}
```

**Request Body (target body fat % option):**
```json
{
  "gender": "male",
  "age": 28,
  "height_feet": 5.83,
  "current_weight_kg": 80,
  "current_bf_pct": 20,
  "target_bf_pct": 12,
  "activity_level": "sedentary",
  "pace": "aggressive"
}
```
*Allowed enums & options:*
- `gender`: `"male" | "female"`
- `height`: provide either `height_cm` OR `height_feet` (decimal like `5.83`, or integer feet with optional `height_inches` `0..11.9`)
- `activity_level`: `"sedentary" | "light" | "moderate" | "active" | "very_active"` (default `"sedentary"`)
- `maintenance_mode`: `"auto" | "manual"` (default `"auto"`; when `"manual"`, `manual_tdee` is required)
- `manual_daily_deficit_kcal`: optional custom daily deficit target in kcal/day (overrides `pace` preset and sets `pace="custom"`)
- `manual_daily_calorie_target`: optional custom daily eating target in kcal/day (derives `daily_deficit_target = tdee - manual_daily_calorie_target` and sets `pace="custom"`; cannot be combined with `manual_daily_deficit_kcal`)
- `pace`: `"slow" | "moderate" | "aggressive" | "custom"` (default `"moderate"`)
- `start_date`: optional `YYYY-MM-DD` (defaults to today)

**Response `201 Created`:**
```json
{
  "id": "6b27e688eaa69cab3a79bfe8",
  "user_id": "6765...",
  "gender": "male",
  "age": 29,
  "height_cm": 177.8,
  "height_feet": 5.0,
  "height_inches": 10.0,
  "current_weight_kg": 80.0,
  "target_weight_kg": 74.0,
  "current_bf_pct": 21.0,
  "target_bf_pct": 14.0,
  "activity_level": "sedentary",
  "maintenance_mode": "manual",
  "manual_tdee": 2500.0,
  "manual_daily_deficit_kcal": 600.0,
  "manual_daily_calorie_target": null,
  "pace": "custom",
  "bmr": 1771.2,
  "tdee": 2500.0,
  "daily_calorie_target": 1900.0,
  "daily_deficit_target": 600.0,
  "total_deficit_kcal": 46200.0,
  "estimated_days": 77,
  "start_date": "2026-12-20",
  "ai_summary": "You are set up for steady fat loss...",
  "is_active": true,
  "created_at": "2026-12-20T14:30:32Z"
}
```

---

#### `GET /api/v1/goals/active`
Auth: Bearer token. Returns the authenticated user's active goal.

**Response `200 OK`:** Same schema as `POST /api/v1/goals`.

**Errors:** `404 Not Found` (no active goal yet).

---

### Meal Logging

#### `POST /api/v1/logs/parse-voice`
Auth: Bearer token. Preview step (does **not** save to DB).
Accepts `multipart/form-data` with field name `file` (max **10 MB**; supported MIME types: `audio/webm`, `audio/mp4`, `audio/aac`, `audio/m4a`, `audio/wav`, `audio/ogg`).

**Example (`curl`):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/logs/parse-voice \
  -H "Authorization: Bearer <access_token>" \
  -F "file=@meal.webm;type=audio/webm"
```

**Response `200 OK`:**
```json
{
  "raw_text": "2 boiled eggs and 1 slice of whole wheat toast",
  "parsed_meal": {
    "items": [
      {
        "name": "Boiled egg",
        "quantity": "2 large",
        "calories": 143.0,
        "protein_g": 12.6,
        "carbs_g": 1.1,
        "fat_g": 9.5
      },
      {
        "name": "Whole wheat toast",
        "quantity": "1 slice",
        "calories": 80.0,
        "protein_g": 4.0,
        "carbs_g": 14.0,
        "fat_g": 1.0
      }
    ],
    "total_calories": 223.0,
    "total_protein_g": 16.6,
    "total_carbs_g": 15.1,
    "total_fat_g": 10.5,
    "confidence_note": "Assumed large boiled eggs and a standard slice of whole wheat bread."
  }
}
```

**Errors:** `400` (empty file), `413` (>10 MB), `415` (unsupported MIME type), `422` (no speech detected), `429` (Gemini rate limit), `502` (AI service error).

---

#### `POST /api/v1/logs/parse-text`
Auth: Bearer token. Preview step (does **not** save to DB).

**Request Body:**
```json
{
  "text": "2 boiled eggs and 1 slice of whole wheat toast"
}
```

**Response `200 OK`:** Same schema as `POST /api/v1/logs/parse-voice`.

---

#### `POST /api/v1/logs/confirm`
Auth: Bearer token. Saves a confirmed meal entry into the user's `daily_logs` document for `date`, recalculating `total_calories` and `day_deficit = active_goal.tdee - total_calories`.

**Request Body:**
```json
{
  "date": "2026-12-20",
  "source": "voice",
  "raw_text": "2 boiled eggs and 1 slice of whole wheat toast",
  "items": [
    {
      "name": "Boiled egg",
      "quantity": "2 large",
      "calories": 143.0,
      "protein_g": 12.6,
      "carbs_g": 1.1,
      "fat_g": 9.5
    },
    {
      "name": "Whole wheat toast",
      "quantity": "1 slice",
      "calories": 80.0,
      "protein_g": 4.0,
      "carbs_g": 14.0,
      "fat_g": 1.0
    }
  ],
  "calories": 223.0,
  "protein_g": 16.6,
  "carbs_g": 15.1,
  "fat_g": 10.5
}
```
*Allowed `source` values:* `"voice" | "text"`

**Response `201 Created`:**
```json
{
  "id": "6765...",
  "user_id": "6765...",
  "date": "2026-12-20",
  "entries": [
    {
      "entry_id": "6e0f0a51-4ba6-43f7-9fca-03da5db1f86b",
      "source": "voice",
      "raw_text": "2 boiled eggs and 1 slice of whole wheat toast",
      "items": [...],
      "calories": 223.0,
      "protein_g": 16.6,
      "carbs_g": 15.1,
      "fat_g": 10.5,
      "created_at": "2026-12-20T14:30:38Z"
    }
  ],
  "total_calories": 223.0,
  "day_deficit": 2613.5,
  "created_at": "2026-12-20T14:30:38Z",
  "updated_at": "2026-12-20T14:30:38Z"
}
```

---

#### `DELETE /api/v1/logs/{log_date}/entries/{entry_id}`
Auth: Bearer token. Deletes a meal entry belonging to the authenticated user on `log_date` (`YYYY-MM-DD`) and recalculates `total_calories` and `day_deficit = (tdee + total_calories_burned) - total_calories`.

**Response `200 OK`:** Updated `DailyLogResponse` schema (includes `activity_entries` and `total_calories_burned`).

**Errors:** `404 Not Found` (date or entry not found / belongs to another user), `422` (invalid date format).

---

### Daily Activity Logging (Workouts, Cardio, Steps, Sports)

Follows the exact same two-step parse-and-confirm pattern as meal logging. You can pass any `YYYY-MM-DD` date in `/activity/confirm` (or `/logs/confirm`) to log a selective/special day.

#### `POST /api/v1/logs/activity/parse-voice`
Auth: Bearer token. Preview only (does **not** save to DB).
Accepts `multipart/form-data` with field name `file` (same MIME types & 10 MB limit as `/logs/parse-voice`). Calls `transcribe_audio()` (`gemini-transcribe-1`) → `parse_activity_text(raw_text, weight_kg)` (`gemini-3.5-flash-lite`).

**Response `200 OK`:**
```json
{
  "raw_text": "45 minute brisk walk about 5200 steps and 30 minutes weightlifting",
  "parsed_activity": {
    "activities": [
      {
        "name": "Brisk Walking",
        "duration_min": 45.0,
        "steps": 5200,
        "intensity": "moderate",
        "calories_burned": 240.0
      },
      {
        "name": "Weightlifting",
        "duration_min": 30.0,
        "steps": null,
        "intensity": "high",
        "calories_burned": 180.0
      }
    ],
    "total_calories_burned": 420.0,
    "confidence_note": "Estimated using active goal body weight of 80 kg."
  }
}
```

---

#### `POST /api/v1/logs/activity/parse-text`
Auth: Bearer token. Preview only (does **not** save to DB). Uses active goal `current_weight_kg` (or `70.0 kg` default) for burn estimation.

**Request Body:**
```json
{
  "text": "45 min brisk walk and 30 min weightlifting"
}
```

**Response `200 OK`:** Same schema as `POST /api/v1/logs/activity/parse-voice`.

---

#### `POST /api/v1/logs/activity/confirm`
Auth: Bearer token. Upserts the user's `daily_logs` document for `date`, appends a new `ActivityEntry` with generated `activity_id`, and recalculates `total_calories_burned` and `day_deficit = (tdee + total_calories_burned) - total_calories`.

**Request Body:**
```json
{
  "date": "2026-12-20",
  "source": "voice",
  "raw_text": "45 min brisk walk and 30 min weightlifting",
  "activities": [
    {
      "name": "Brisk Walking",
      "duration_min": 45.0,
      "steps": 5200,
      "intensity": "moderate",
      "calories_burned": 240.0
    },
    {
      "name": "Weightlifting",
      "duration_min": 30.0,
      "steps": null,
      "intensity": "high",
      "calories_burned": 180.0
    }
  ],
  "calories_burned": 420.0
}
```

**Response `201 Created`:** Updated `DailyLogResponse` with `activity_entries`, `total_calories_burned`, `entries`, `total_calories`, and recalculated `day_deficit`.

---

#### `DELETE /api/v1/logs/{log_date}/activities/{activity_id}`
Auth: Bearer token. Removes an activity entry owned by the authenticated user on `log_date` (`YYYY-MM-DD`) and recalculates `total_calories_burned` and `day_deficit`.

**Response `200 OK`:** Updated `DailyLogResponse`.

**Errors:** `404 Not Found` (date or activity not found / owned by another user), `422` (invalid date format).

---

#### `GET /api/v1/logs/{log_date}`
Auth: Bearer token. Fetches meals (`entries`) and activities (`activity_entries`) for any selective/special date (`YYYY-MM-DD`).

**Response `200 OK`:** `DailyLogResponse`.

**Errors:** `404 Not Found` (no log saved for that date yet), `422` (invalid date format).

---

### Unified Smart Auto-Log (Meal + Activity in One Shot)

Let users type or speak a single message (e.g. *"I ate 2 boiled eggs and rice, and walked 45 minutes"*). The backend automatically detects **both meals and activities**, calculates deterministic totals, saves them to `daily_logs`, and recalculates `day_deficit` in a single request — no separate meal/activity calls needed.

#### `POST /api/v1/logs/smart/text`
Auth: Bearer token. Automatically parses and saves meals and/or activities.

**Request Body:**
```json
{
  "text": "I ate 200g grilled chicken and went for a 45 minute brisk walk",
  "date": "2026-12-20"
}
```
*Note:* `date` is optional (`YYYY-MM-DD`, defaults to today).

**Response `201 Created`:**
```json
{
  "raw_text": "I ate 200g grilled chicken and went for a 45 minute brisk walk",
  "source": "text",
  "date": "2026-12-20",
  "meals_added": 1,
  "activities_added": 1,
  "parsed": {
    "meals": [
      { "name": "Grilled Chicken Breast", "quantity": "200g", "calories": 330.0, "protein_g": 62.0, "carbs_g": 0.0, "fat_g": 7.2 }
    ],
    "total_meal_calories": 330.0,
    "total_protein_g": 62.0,
    "total_carbs_g": 0.0,
    "total_fat_g": 7.2,
    "activities": [
      { "name": "Brisk Walking", "duration_min": 45.0, "steps": 5000, "intensity": "moderate", "calories_burned": 250.0 }
    ],
    "total_calories_burned": 250.0,
    "confidence_note": "Estimated using active goal body weight of 82 kg."
  },
  "daily_log": { "...": "Updated DailyLogResponse with recalculated day_deficit" }
}
```

#### `POST /api/v1/logs/smart/voice`
Auth: Bearer token. Transcribes audio via `gemini-transcribe-1` (`v1beta`), then automatically extracts and saves both meals and activities in one shot.

Accepts `multipart/form-data`:
- `file`: audio file (max **10 MB**; `audio/webm`, `audio/mp4`, `audio/aac`, `audio/m4a`, `audio/wav`, `audio/ogg`)
- `date` (optional form field): `YYYY-MM-DD` (defaults to today)

**Response `201 Created`:** Same schema as `POST /api/v1/logs/smart/text` (with `"source": "voice"`).

**Errors:** `400` (empty audio), `413` (>10 MB), `415` (unsupported MIME), `422` (no speech or no meal/activity detected), `429` (Gemini rate limit), `502` (AI service error).

---

### Dashboard & History

#### `GET /api/v1/dashboard?date=YYYY-MM-DD`
Auth: Bearer token. Returns active goal summary, progress day number, today's meal & activity totals, `effective_tdee` (`goal.tdee + total_calories_burned`), logging streak, both `entries` and `activity_entries`, and the **three headline deficit scores**:
1. `total_deficit_kcal` — Total deficit required to reach the goal (also inside `goal.total_deficit_kcal`)
2. `cumulative_deficit` — Cumulative net deficit logged so far since `goal.start_date`
3. `day_deficit` — Selected date's net deficit: `(goal.tdee + total_calories_burned) - total_calories`

**Response `200 OK`:**
```json
{
  "date": "2026-12-20",
  "has_active_goal": true,
  "goal": {
    "id": "6b27e688eaa69cab3a79bfe8",
    "start_date": "2026-12-20",
    "target_weight_kg": 75.0,
    "target_bf_pct": null,
    "pace": "moderate",
    "bmr": 1830.0,
    "tdee": 2836.5,
    "daily_calorie_target": 2336.5,
    "daily_deficit_target": 500.0,
    "total_deficit_kcal": 77000.0,
    "estimated_days": 154,
    "ai_summary": "..."
  },
  "day_number": 1,
  "estimated_days": 154,
  "total_calories": 223.0,
  "total_calories_burned": 420.0,
  "effective_tdee": 3256.5,
  "calories_remaining": 2113.5,
  "total_deficit_kcal": 77000.0,
  "day_deficit": 3033.5,
  "cumulative_deficit": 3033.5,
  "remaining_deficit_to_goal": 73966.5,
  "logging_streak": 1,
  "macros": {
    "protein_g": 66.3,
    "carbs_g": 44.5,
    "fat_g": 7.6,
    "protein_pct": 51.8,
    "carbs_pct": 34.8,
    "fat_pct": 13.4
  },
  "entries": [...],
  "activity_entries": [...]
}
```
*Note:* `macros` percentages are calculated from the 4/4/9 kcal/g Atwater factors (`protein*4`, `carbs*4`, `fat*9`) and sum to `100.0%` whenever macros are logged (otherwise `0.0%`).

---

#### `GET /api/v1/logs/history?page=1&limit=20`
Auth: Bearer token. Returns paginated `daily_logs` sorted newest first (`date` descending).
Query params: `page` (default `1`, min `1`), `limit` (default `20`, range `1..100`).

**Response `200 OK`:**
```json
{
  "page": 1,
  "limit": 20,
  "total": 1,
  "total_pages": 1,
  "items": [
    {
      "id": "6765...",
      "user_id": "6765...",
      "date": "2026-12-20",
      "entries": [...],
      "total_calories": 223.0,
      "day_deficit": 2613.5,
      "created_at": "2026-12-20T14:30:38Z",
      "updated_at": "2026-12-20T14:30:38Z"
    }
  ]
}
```

---

## Error Response Format

- **Custom App / AI Errors (`422`, `429`, `502`, `500`):**
  ```json
  {
    "error": "ai_rate_limit_exceeded",
    "detail": "AI service rate limit exceeded. Please try again shortly."
  }
  ```
- **Standard HTTP Errors (`400`, `401`, `404`, `409`, `413`, `415`, `503`):**
  ```json
  {
    "detail": "Human-readable error message."
  }
  ```

---

## CORS & Security Notes

- **CORS:** By default (`ALLOWED_ORIGINS=*`), the backend enables **all origins, methods, and headers** using Starlette's `allow_origin_regex=".*"` with `allow_credentials=True` so cookies (`refresh_token`) work smoothly across local/preview frontends.
  > **Production recommendation:** Set `ALLOWED_ORIGINS` in `.env` to your exact frontend domain(s) (comma-separated) before deploying publicly.
- **Security Headers:** Adds `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: microphone=(self)`, and `Strict-Transport-Security` when `ENVIRONMENT=production`.
- **Secrets:** Never commit `.env` to version control; rotate any credentials shared outside secure secret managers.
- **Password Privacy:** `password_hash` is never serialized or returned in any API response.
