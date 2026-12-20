import math

import pytest

from app.schemas.goal import convert_height_to_cm
from app.services.math_engine import (
    calculate_bmr,
    calculate_day_deficit,
    calculate_goal_plan,
    calculate_tdee,
)


def test_calculate_bmr_male_and_female():
    # Male: 10*80 + 6.25*180 - 5*30 + 5 = 800 + 1125 - 150 + 5 = 1780
    assert calculate_bmr("male", 30, 180.0, 80.0) == 1780.0
    # Female: 10*60 + 6.25*165 - 5*28 - 161 = 600 + 1031.25 - 140 - 161 = 1330.25 -> 1330.2
    assert calculate_bmr("female", 28, 165.0, 60.0) == round(600 + 1031.25 - 140 - 161, 1)


def test_calculate_tdee_multipliers():
    assert calculate_tdee(1780.0, "sedentary") == round(1780.0 * 1.2, 1)
    assert calculate_tdee(1780.0, "moderate") == round(1780.0 * 1.55, 1)
    assert calculate_tdee(1780.0, "very_active") == round(1780.0 * 1.9, 1)


def test_goal_plan_with_target_weight():
    plan = calculate_goal_plan(
        gender="male",
        age=30,
        height_cm=180.0,
        current_weight_kg=85.0,
        target_weight_kg=75.0,
        current_bf_pct=None,
        target_bf_pct=None,
        activity_level="moderate",
        pace="moderate",
    )
    assert plan.fat_loss_kg == 10.0
    assert plan.total_deficit_kcal == 77000.0
    assert plan.daily_deficit_target == 500.0
    assert plan.daily_calorie_target == round(plan.tdee - 500.0, 1)
    assert plan.estimated_days == math.ceil(77000.0 / 500.0)


def test_goal_plan_with_target_body_fat_pct():
    plan = calculate_goal_plan(
        gender="male",
        age=28,
        height_cm=178.0,
        current_weight_kg=80.0,
        target_weight_kg=None,
        current_bf_pct=20.0,
        target_bf_pct=12.0,
        activity_level="light",
        pace="aggressive",
    )
    # LBM = 80 * 0.8 = 64.0 kg; target_weight = 64 / 0.88 = 72.73 kg
    assert plan.target_weight_kg == 72.73
    assert plan.fat_loss_kg == 7.27
    assert plan.total_deficit_kcal == round(7.27 * 7700.0, 1)
    assert plan.daily_deficit_target == 750.0
    assert plan.estimated_days == math.ceil(plan.total_deficit_kcal / 750.0)


def test_goal_plan_safe_calorie_floor():
    plan = calculate_goal_plan(
        gender="female",
        age=35,
        height_cm=155.0,
        current_weight_kg=55.0,
        target_weight_kg=52.0,
        current_bf_pct=None,
        target_bf_pct=None,
        activity_level="sedentary",
        pace="aggressive",
    )
    # Floor for female is 1200 kcal
    assert plan.daily_calorie_target == 1200.0
    assert plan.daily_deficit_target == round(plan.tdee - 1200.0, 1)


def test_goal_plan_invalid_target_raises():
    with pytest.raises(ValueError):
        calculate_goal_plan(
            gender="male",
            age=30,
            height_cm=180.0,
            current_weight_kg=80.0,
            target_weight_kg=85.0,
            current_bf_pct=None,
            target_bf_pct=None,
            activity_level="moderate",
            pace="moderate",
        )


def test_calculate_day_deficit_positive_zero_and_surplus():
    # Positive deficit with activity burn
    assert calculate_day_deficit(baseline_tdee=2200.0, total_calories_eaten=1800.0, total_calories_burned=300.0) == 700.0
    # Zero (exact maintenance)
    assert calculate_day_deficit(baseline_tdee=2200.0, total_calories_eaten=2500.0, total_calories_burned=300.0) == 0.0
    # Negative (calorie surplus)
    assert calculate_day_deficit(baseline_tdee=2200.0, total_calories_eaten=2650.0, total_calories_burned=100.0) == -350.0
    # Defaults to zero burned
    assert calculate_day_deficit(baseline_tdee=2000.0, total_calories_eaten=1500.0) == 500.0


def test_height_conversion_feet_and_manual_tdee():
    assert convert_height_to_cm(None, 5, 10) == 177.8
    assert convert_height_to_cm(None, 6.0, None) == 182.9

    plan = calculate_goal_plan(
        gender="male",
        age=30,
        height_cm=177.8,
        current_weight_kg=80.0,
        target_weight_kg=75.0,
        current_bf_pct=None,
        target_bf_pct=None,
        activity_level="sedentary",
        pace="moderate",
        maintenance_mode="manual",
        manual_tdee=2600.0,
    )
    assert plan.tdee == 2600.0
    assert plan.daily_calorie_target == 2100.0
    assert plan.daily_deficit_target == 500.0


def test_manual_daily_deficit_and_calorie_target_overrides():
    plan_def = calculate_goal_plan(
        gender="male",
        age=30,
        height_cm=180.0,
        current_weight_kg=80.0,
        target_weight_kg=75.0,
        current_bf_pct=None,
        target_bf_pct=None,
        activity_level="sedentary",
        pace="custom",
        maintenance_mode="manual",
        manual_tdee=2600.0,
        manual_daily_deficit_kcal=650.0,
    )
    assert plan_def.daily_deficit_target == 650.0
    assert plan_def.daily_calorie_target == 1950.0
    assert plan_def.estimated_days == math.ceil((5.0 * 7700.0) / 650.0)

    plan_cal = calculate_goal_plan(
        gender="male",
        age=30,
        height_cm=180.0,
        current_weight_kg=80.0,
        target_weight_kg=75.0,
        current_bf_pct=None,
        target_bf_pct=None,
        activity_level="sedentary",
        pace="custom",
        maintenance_mode="manual",
        manual_tdee=2600.0,
        manual_daily_calorie_target=1900.0,
    )
    assert plan_cal.daily_calorie_target == 1900.0
    assert plan_cal.daily_deficit_target == 700.0
    assert plan_cal.estimated_days == math.ceil((5.0 * 7700.0) / 700.0)
