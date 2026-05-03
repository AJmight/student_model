import json
import sqlite3
from datetime import datetime
from pathlib import Path


DB_PATH = Path(__file__).parent.parent / "predictions.db"


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                student_name TEXT NOT NULL,
                ld_risk TEXT,
                dropout_risk TEXT,
                predicted_exam_score REAL,
                prediction_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(student_id, student_name, prediction):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                student_id,
                student_name,
                ld_risk,
                dropout_risk,
                predicted_exam_score,
                prediction_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(student_id),
                str(student_name),
                str(prediction.get("ld_risk", "")),
                str(prediction.get("dropout_risk", "")),
                float(prediction.get("predicted_exam_score", 0) or 0),
                json.dumps(prediction),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()


def fetch_predictions():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                student_id,
                student_name AS name,
                ld_risk,
                dropout_risk,
                predicted_exam_score,
                created_at
            FROM predictions
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_history():
    return fetch_predictions()
