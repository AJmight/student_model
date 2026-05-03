from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "student_id",
    "student_name",
    "study_hours_per_day",
    "social_media_hours",
    "netflix_hours",
    "attendance_percentage",
    "sleep_hours",
    "time_management_score",
    "motivation_level",
    "exam_anxiety_score",
    "mental_health_rating",
    "stress_level",
    "parental_support_level",
    "age",
    "exercise_frequency",
    "social_activity",
    "screen_time",
    "gender",
    "family_income_range",
    "access_to_tutoring",
    "parental_education_level",
    "internet_quality",
    "extracurricular_participation",
    "part_time_job",
    "study_environment",
    "learning_style",
    "diet_quality",
]

CATEGORICAL_VALUES = {
    "gender": ["Male", "Female"],
    "family_income_range": ["Low", "Medium", "High"],
    "access_to_tutoring": ["Yes", "No"],
    "parental_education_level": ["High School", "Some College", "Bachelor", "Master", "PhD"],
    "internet_quality": ["Low", "Medium", "High"],
    "extracurricular_participation": ["Yes", "No"],
    "part_time_job": ["Yes", "No"],
    "study_environment": ["Quiet Room", "Library", "Dorm", "Cafe", "Co-Learning Group"],
    "learning_style": ["Visual", "Auditory", "Reading", "Kinesthetic"],
    "diet_quality": ["Poor", "Fair", "Good"],
}

NUMERIC_COLUMNS = [
    "study_hours_per_day",
    "social_media_hours",
    "netflix_hours",
    "attendance_percentage",
    "sleep_hours",
    "time_management_score",
    "motivation_level",
    "exam_anxiety_score",
    "mental_health_rating",
    "stress_level",
    "parental_support_level",
    "age",
    "exercise_frequency",
    "social_activity",
    "screen_time",
]

NUMERIC_RANGES = {
    "study_hours_per_day": (0, 24),
    "social_media_hours": (0, 24),
    "netflix_hours": (0, 24),
    "attendance_percentage": (0, 100),
    "sleep_hours": (0, 24),
    "time_management_score": (0, 10),
    "motivation_level": (0, 10),
    "exam_anxiety_score": (0, 10),
    "mental_health_rating": (0, 10),
    "stress_level": (0, 10),
    "parental_support_level": (0, 10),
    "age": (10, 100),
    "exercise_frequency": (0, 14),
    "social_activity": (0, 14),
    "screen_time": (0, 24),
}


def expected_level_columns(level):
    if level == "O-Level":
        return [f"Subject{i}" for i in range(1, 9)]
    if level == "A-Level":
        return [f"Subject{i}" for i in range(1, 4)]
    if level == "University":
        return ["CGPA"]
    return []


def write_validation_errors(csv_path, errors):
    error_path = Path(csv_path).with_name(f"{Path(csv_path).stem}_validation_errors.txt")
    error_path.write_text("\n".join(errors), encoding="utf-8")
    return error_path


def validate_csv(filepath, level):
    """
    Validate a student CSV before prediction.

    Returns:
        tuple[pd.DataFrame, list[str]]: valid rows and validation errors.

    Raises:
        ValueError: if the file cannot be read.
    """
    try:
        df = pd.read_csv(filepath)
    except Exception as exc:
        raise ValueError(f"Cannot read CSV: {exc}") from exc

    errors = []
    required = REQUIRED_COLUMNS + expected_level_columns(level)
    missing = [column for column in required if column not in df.columns]
    if missing:
        errors.append(f"Missing columns: {missing}")
        return df.iloc[0:0].copy(), errors

    for idx, row in df.iterrows():
        row_errors = []
        row_number = idx + 2

        for column in NUMERIC_COLUMNS:
            try:
                value = float(row[column])
            except (TypeError, ValueError):
                row_errors.append(
                    f"Row {row_number}: '{column}' is not numeric and will be defaulted during processing"
                )
                continue

            min_value, max_value = NUMERIC_RANGES[column]
            if value < min_value or value > max_value:
                row_errors.append(
                    f"Row {row_number}: '{column}'={value} outside {min_value}-{max_value}; processing will continue"
                )

        if level == "University":
            try:
                cgpa = float(row["CGPA"])
                if cgpa < 0 or cgpa > 4:
                    row_errors.append(
                        f"Row {row_number}: 'CGPA'={cgpa} outside 0-4; processing will continue"
                    )
            except (TypeError, ValueError):
                row_errors.append(
                    f"Row {row_number}: 'CGPA' is not numeric and will be defaulted during processing"
                )

        for column, allowed_values in CATEGORICAL_VALUES.items():
            value = str(row[column]).strip()
            if value not in allowed_values:
                row_errors.append(
                    f"Row {row_number}: '{column}'='{value}' not in {allowed_values}; translation layer will standardize it"
                )

        if row_errors:
            errors.extend(row_errors)

    return df.reset_index(drop=True), errors
