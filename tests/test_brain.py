import sys
from pathlib import Path


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from brain import predict_student


test_student = {
    "previous_gpa": 2.8,
    "study_hours_per_day": 5.0,
    "social_media_hours": 3.5,
    "netflix_hours": 2.0,
    "attendance_percentage": 78.0,
    "sleep_hours": 6.5,
    "time_management_score": 5,
    "motivation_level": 6,
    "exam_anxiety_score": 7,
    "mental_health_rating": 5,
    "stress_level": 7,
    "parental_support_level": 6,
    "age": 19,
    "exercise_frequency": 2,
    "social_activity": 3,
    "screen_time": 8.0,
    "gender": "Male",
    "family_income_range": "Low",
    "access_to_tutoring": "No",
    "parental_education_level": "High School",
    "internet_quality": "Low",
    "extracurricular_participation": "No",
    "part_time_job": "Yes",
    "study_environment": "Cafe",
    "learning_style": "Kinesthetic",
    "diet_quality": "Fair",
}


if __name__ == "__main__":
    print("Testing StudentBrain...")
    result = predict_student(test_student)
    print("\nPrediction Result:")
    for key, value in result.items():
        print(f"  {key}: {value}")
