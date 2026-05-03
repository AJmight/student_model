import os
import sqlite3
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from brain import predict_student
from vault.database import fetch_predictions, init_db, save_prediction
from vault.report_generator import generate_batch_summary, generate_report
from .validator import (
    CATEGORICAL_VALUES,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    expected_level_columns,
    validate_csv,
)


O_LEVEL_GRADE_POINTS = {
    "1": 4.0,
    "2": 4.0,
    "3": 3.0,
    "4": 3.0,
    "5": 2.0,
    "6": 2.0,
    "7": 1.0,
    "8": 1.0,
    "9": 0.0,
}
O_LEVEL_NEW_GRADE_POINTS = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0, "E": 0.0}
A_LEVEL_GRADE_POINTS = {
    "A": 4.0,
    "B": 3.0,
    "C": 3.0,
    "D": 2.0,
    "E": 2.0,
    "O": 1.0,
    "F": 0.0,
}

VALUE_MAPPERS = {
    "parental_education_level": {
        "University": "Bachelor",
        "Secondary": "High School",
        "Degree": "Bachelor",
        "Post-Grad": "Master",
        "Post Grad": "Master",
        "Doctorate": "PhD",
        "College": "Some College",
        "None": "High School",
    },
    "study_environment": {
        "Home": "Quiet Room",
        "Hostel": "Dorm",
        "Living Room": "Cafe",
        "Garden": "Quiet Room",
    },
    "diet_quality": {
        "Excellent": "Good",
        "Very Good": "Good",
        "Very Poor": "Poor",
        "Bad": "Poor",
    },
    "learning_style": {
        "Read/Write": "Reading",
        "Read Write": "Reading",
        "Tactile": "Kinesthetic",
    },
    "gender": {
        "M": "Male",
        "F": "Female",
        "Boy": "Male",
        "Girl": "Female",
    },
    "access_to_tutoring": {"Y": "Yes", "N": "No", "True": "Yes", "False": "No"},
    "extracurricular_participation": {"Y": "Yes", "N": "No", "True": "Yes", "False": "No"},
    "part_time_job": {"Y": "Yes", "N": "No", "True": "Yes", "False": "No"},
}
CASE_INSENSITIVE_MAPPERS = {
    feature: {str(key).casefold(): value for key, value in mapper.items()}
    for feature, mapper in VALUE_MAPPERS.items()
}

SINGLE_NUMERIC_DEFAULTS = {
    "study_hours_per_day": "5.0",
    "social_media_hours": "2.0",
    "netflix_hours": "1.0",
    "attendance_percentage": "80.0",
    "sleep_hours": "7.0",
    "time_management_score": "7",
    "motivation_level": "7",
    "exam_anxiety_score": "5",
    "mental_health_rating": "7",
    "stress_level": "5",
    "parental_support_level": "7",
    "age": "19",
    "exercise_frequency": "3",
    "social_activity": "4",
    "screen_time": "6.0",
}


def o_level_gpa(grades):
    points = []
    for grade in grades:
        grade = str(grade).strip().upper()
        if grade in O_LEVEL_GRADE_POINTS:
            points.append(O_LEVEL_GRADE_POINTS[grade])
        elif grade in O_LEVEL_NEW_GRADE_POINTS:
            points.append(O_LEVEL_NEW_GRADE_POINTS[grade])
    return round(sum(points) / len(points), 2) if points else 0.0


def a_level_gpa(grades):
    points = [A_LEVEL_GRADE_POINTS.get(str(grade).strip().upper(), 0.0) for grade in grades]
    return round(sum(points) / 3, 2) if points else 0.0


def risk_color(risk):
    if risk == "High LD Risk":
        return "#DC2626"
    if risk == "General At-Risk":
        return "#F97316"
    if risk == "Stable":
        return "#16A34A"
    return "#6B7280"


def dropout_color(dropout_risk):
    value = str(dropout_risk).strip().lower()
    if value in {"yes", "high", "at risk", "1", "true"}:
        return "#B91C1C"
    if value in {"no", "low", "0", "false"}:
        return "#047857"
    return "#6B7280"


def score_color(score):
    try:
        value = float(score)
    except (TypeError, ValueError):
        return "#6B7280"
    if value >= 75:
        return "#16A34A"
    if value >= 50:
        return "#F97316"
    return "#DC2626"


def standardize_value(feature_name, input_value):
    raw = "" if pd.isna(input_value) else str(input_value).strip()
    allowed = CATEGORICAL_VALUES.get(feature_name, [])
    if not allowed:
        return raw, None

    mapped = CASE_INSENSITIVE_MAPPERS.get(feature_name, {}).get(raw.casefold(), raw)
    allowed_by_case = {value.casefold(): value for value in allowed}
    standardized = allowed_by_case.get(str(mapped).casefold())
    if standardized:
        if standardized != raw:
            return standardized, f"{feature_name}: '{raw}' mapped to '{standardized}'"
        return standardized, None

    fallback = allowed[0]
    return fallback, f"{feature_name}: '{raw}' defaulted to '{fallback}'"


def safe_float(feature_name, input_value, default=0.0):
    try:
        value = float(input_value)
    except (TypeError, ValueError):
        return default, f"{feature_name}: '{input_value}' defaulted to {default}"
    if pd.isna(value):
        return default, f"{feature_name}: blank value defaulted to {default}"
    return value, None


def reports_dir():
    path = project_root / "reports"
    path.mkdir(exist_ok=True)
    return path


class EWDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Educare")
        self.geometry("1400x900")
        self.minsize(1150, 760)
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        init_db()
        self.csv_path = None
        self.valid_df = None
        self.results_data = []
        self.processing_warnings = []
        self.latest_batch_pdf = None
        self.latest_csv_path = None
        self.latest_warnings_path = None
        self.export_dir = reports_dir()
        self.processing = False
        self.chart_canvases = []
        self.build_ui()

    def build_ui(self):
        header = ctk.CTkFrame(self, fg_color=("#EFF6FF", "#172554"), corner_radius=8)
        header.pack(fill="x", padx=20, pady=(20, 10))
        ctk.CTkLabel(
            header,
            text="Student Success Prediction System",
            font=ctk.CTkFont(size=26, weight="bold"),
            text_color=("#1E3A8A", "#DBEAFE"),
        ).pack(pady=(10, 0))
        ctk.CTkLabel(
            header,
            text="Batch Processing | Single Student | Progress Tracker | Reports | Database",
            font=ctk.CTkFont(size=14),
            text_color=("#334155", "#BFDBFE"),
        ).pack(pady=(0, 10))

        self.tab_view = ctk.CTkTabview(self, width=1360, height=740)
        self.tab_view.pack(fill="both", expand=True, padx=20, pady=10)
        self.batch_tab = self.tab_view.add("Batch Processing")
        self.single_tab = self.tab_view.add("Single Student")
        self.progress_tab = self.tab_view.add("Progress Tracker")
        self.reports_tab = self.tab_view.add("Reports")
        self.history_tab = self.tab_view.add("Database")

        self.build_batch_tab()
        self.build_single_tab()
        self.build_progress_tab()
        self.build_reports_tab()
        self.build_history_tab()

        self.status = ctk.CTkLabel(self, text="Ready", anchor="w")
        self.status.pack(fill="x", padx=20, pady=(0, 10))

    def build_batch_tab(self):
        self.batch_tab.grid_columnconfigure(0, weight=0)
        self.batch_tab.grid_columnconfigure(1, weight=1)
        self.batch_tab.grid_rowconfigure(0, weight=1)

        left = ctk.CTkScrollableFrame(self.batch_tab, width=470)
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        right = ctk.CTkFrame(self.batch_tab)
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)

        ctk.CTkLabel(
            left,
            text="Batch CSV Processing",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=("#1E40AF", "#93C5FD"),
        ).pack(anchor="w", pady=(8, 12))

        level_frame = ctk.CTkFrame(left)
        level_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(level_frame, text="Education Level:").pack(side="left", padx=(10, 5))
        self.level_var = ctk.StringVar(value="O-Level")
        ctk.CTkOptionMenu(
            level_frame,
            values=["O-Level", "A-Level", "University"],
            variable=self.level_var,
            command=lambda _value: self.on_level_changed(),
        ).pack(side="left", padx=5, pady=10)

        self.drop_frame = ctk.CTkFrame(
            left,
            height=100,
            border_width=2,
            corner_radius=8,
            fg_color=("#F8FAFC", "#0F172A"),
            border_color=("#2563EB", "#60A5FA"),
        )
        self.drop_frame.pack(fill="x", pady=10)
        self.drop_frame.pack_propagate(False)
        self.drop_label = ctk.CTkLabel(
            self.drop_frame,
            text="Drop CSV here\nor use Browse CSV",
            font=ctk.CTkFont(size=14),
        )
        self.drop_label.pack(expand=True)
        self.configure_drag_and_drop()

        button_frame = ctk.CTkFrame(left)
        button_frame.pack(fill="x", pady=5)
        ctk.CTkButton(button_frame, text="Browse CSV", command=self.choose_csv).pack(
            side="left", padx=5, pady=8
        )
        ctk.CTkButton(
            button_frame,
            text="Download CSV Template",
            command=self.download_template,
        ).pack(side="left", padx=5, pady=8)

        self.file_info = ctk.CTkLabel(left, text="No file selected", anchor="w")
        self.file_info.pack(fill="x", pady=(2, 0))
        self.validation_label = ctk.CTkLabel(left, text="", anchor="w", wraplength=420)
        self.validation_label.pack(fill="x", pady=5)

        self.build_export_location_box(left)

        self.process_btn = ctk.CTkButton(
            left,
            text="Process Batch",
            command=self.process_batch,
            height=42,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
        )
        self.process_btn.pack(fill="x", pady=(15, 8))

        self.progress = ctk.CTkProgressBar(left)
        self.progress.pack(fill="x", pady=5)
        self.progress.set(0)
        self.eta_label = ctk.CTkLabel(left, text="", anchor="w")
        self.eta_label.pack(fill="x")

        options = ctk.CTkFrame(left)
        options.pack(fill="x", pady=10)
        self.pdf_var = ctk.BooleanVar(value=True)
        self.csv_export_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            options,
            text="Generate individual PDFs",
            variable=self.pdf_var,
        ).pack(anchor="w", padx=10, pady=(10, 4))
        ctk.CTkCheckBox(
            options,
            text="Export CSV results",
            variable=self.csv_export_var,
        ).pack(anchor="w", padx=10, pady=(4, 10))

        self.build_batch_results_panel(right)

    def build_export_location_box(self, parent):
        export_box = ctk.CTkFrame(parent, fg_color=("#F8FAFC", "#111827"), corner_radius=8)
        export_box.pack(fill="x", pady=(8, 4))
        ctk.CTkLabel(
            export_box,
            text="Export Location",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=("#1E40AF", "#93C5FD"),
        ).pack(anchor="w", padx=10, pady=(8, 0))
        self.export_location_label = ctk.CTkLabel(
            export_box,
            text=str(self.export_dir),
            anchor="w",
            wraplength=400,
        )
        self.export_location_label.pack(fill="x", padx=10, pady=(2, 6))
        export_buttons = ctk.CTkFrame(export_box, fg_color="transparent")
        export_buttons.pack(fill="x", padx=6, pady=(0, 8))
        ctk.CTkButton(
            export_buttons,
            text="Choose Export Folder",
            command=self.choose_export_folder,
            fg_color="#0F766E",
            hover_color="#115E59",
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            export_buttons,
            text="View Folder",
            command=lambda: self.open_path(self.export_dir),
            fg_color="#334155",
            hover_color="#475569",
        ).pack(side="left", padx=4)

    def build_batch_results_panel(self, parent):
        top = ctk.CTkFrame(parent)
        top.pack(fill="x", padx=10, pady=(10, 4))
        ctk.CTkLabel(
            top,
            text="Batch Results",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(side="left", padx=5, pady=8)
        self.summary_label = ctk.CTkLabel(top, text="No batch processed yet")
        self.summary_label.pack(side="right", padx=5, pady=8)

        self.metric_frame = ctk.CTkFrame(parent, fg_color="transparent")
        self.metric_frame.pack(fill="x", padx=10, pady=4)
        self.metric_cards = {}
        for key, label, color in (
            ("total", "Students", "#2563EB"),
            ("high_ld", "High LD", "#DC2626"),
            ("dropout", "Dropout Risk", "#B91C1C"),
            ("avg_score", "Avg Mark", "#16A34A"),
            ("warnings", "Warnings", "#F97316"),
        ):
            card = ctk.CTkFrame(self.metric_frame, fg_color=color, corner_radius=8)
            card.pack(side="left", fill="x", expand=True, padx=3)
            ctk.CTkLabel(card, text=label, text_color="white", font=ctk.CTkFont(size=11)).pack(
                pady=(6, 0)
            )
            value = ctk.CTkLabel(
                card,
                text="0",
                text_color="white",
                font=ctk.CTkFont(size=20, weight="bold"),
            )
            value.pack(pady=(0, 6))
            self.metric_cards[key] = value

        header = ctk.CTkFrame(parent)
        header.pack(fill="x", padx=10, pady=(4, 0))
        for text, width in (
            ("Student", 220),
            ("LD Risk", 130),
            ("Dropout", 120),
            ("Score", 70),
        ):
            ctk.CTkLabel(header, text=text, width=width, anchor="w").pack(side="left", padx=4)

        self.results_frame = ctk.CTkScrollableFrame(parent, height=350)
        self.results_frame.pack(fill="both", expand=True, padx=10, pady=6)

        self.build_report_buttons(parent)

    def build_report_buttons(self, parent):
        report_center = ctk.CTkFrame(parent, fg_color=("#F8FAFC", "#111827"), corner_radius=8)
        report_center.pack(fill="x", padx=10, pady=(0, 10))
        ctk.CTkLabel(
            report_center,
            text="Reports & Exports",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=("#1E40AF", "#93C5FD"),
        ).pack(anchor="w", padx=10, pady=(10, 4))

        row_one = ctk.CTkFrame(report_center, fg_color="transparent")
        row_one.pack(fill="x", padx=6, pady=3)
        ctk.CTkButton(row_one, text="Save Master PDF As", command=self.save_master_pdf_as).pack(
            side="left", padx=3, pady=3
        )
        ctk.CTkButton(row_one, text="Export Results CSV As", command=self.export_results_csv_as).pack(
            side="left", padx=3, pady=3
        )
        ctk.CTkButton(row_one, text="Export Class Summary", command=self.export_class_summary_csv).pack(
            side="left", padx=3, pady=3
        )
        ctk.CTkButton(row_one, text="Open Latest PDF", command=lambda: self.open_path(self.latest_batch_pdf)).pack(
            side="left", padx=3, pady=3
        )

        row_two = ctk.CTkFrame(report_center, fg_color="transparent")
        row_two.pack(fill="x", padx=6, pady=(3, 10))
        ctk.CTkButton(row_two, text="Export High LD", command=lambda: self.export_filtered("High LD Risk")).pack(
            side="left", padx=3, pady=3
        )
        ctk.CTkButton(row_two, text="Year Performance PDF", command=self.save_year_performance_pdf).pack(
            side="left", padx=3, pady=3
        )
        ctk.CTkButton(row_two, text="Student Tracking CSV", command=self.export_student_tracking_csv).pack(
            side="left", padx=3, pady=3
        )
        ctk.CTkButton(row_two, text="Save Warnings As", command=self.save_warnings_as).pack(
            side="left", padx=3, pady=3
        )

    def build_single_tab(self):
        tab = self.single_tab
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        left = ctk.CTkScrollableFrame(tab, width=600)
        left.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        right = ctk.CTkFrame(tab, width=600)
        right.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

        ctk.CTkLabel(
            left,
            text="Single Student Prediction (Quick-Fill)",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=("#1E40AF", "#93C5FD"),
        ).pack(anchor="w", pady=10)

        self.single_level = ctk.StringVar(value="O-Level")
        level_frame = ctk.CTkFrame(left)
        level_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(level_frame, text="Level:", width=180, anchor="w").pack(side="left")
        ctk.CTkOptionMenu(
            level_frame,
            values=["O-Level", "A-Level", "University"],
            variable=self.single_level,
            command=self.on_single_level_change,
        ).pack(side="right", fill="x", expand=True, padx=5)

        self.single_subjects_frame = ctk.CTkFrame(left)
        self.single_subjects_frame.pack(fill="x", pady=5)
        self.single_subject_entries = []
        self._build_single_subjects()

        id_frame = ctk.CTkFrame(left)
        id_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(id_frame, text="Student ID:", width=180, anchor="w").pack(side="left")
        self.single_id_entry = ctk.CTkEntry(id_frame, placeholder_text="e.g. UG-2026-001")
        self.single_id_entry.pack(side="right", fill="x", expand=True)

        name_frame = ctk.CTkFrame(left)
        name_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(name_frame, text="Student Name:", width=180, anchor="w").pack(side="left")
        self.single_name_entry = ctk.CTkEntry(name_frame, placeholder_text="e.g. John Doe")
        self.single_name_entry.pack(side="right", fill="x", expand=True)

        ctk.CTkLabel(left, text="Numeric Fields", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", pady=(10, 2)
        )
        numeric_frame = ctk.CTkFrame(left)
        numeric_frame.pack(fill="x", pady=5)
        self.single_field_entries = {}
        labels = {
            "study_hours_per_day": "Study Hrs/day",
            "social_media_hours": "Social Media Hrs",
            "netflix_hours": "Netflix Hrs",
            "attendance_percentage": "Attendance %",
            "sleep_hours": "Sleep Hrs",
            "time_management_score": "Time Mgmt (1-10)",
            "motivation_level": "Motivation (1-10)",
            "exam_anxiety_score": "Exam Anxiety (1-10)",
            "mental_health_rating": "Mental Health (1-10)",
            "stress_level": "Stress Level (1-10)",
            "parental_support_level": "Parental Support (1-10)",
            "age": "Age",
            "exercise_frequency": "Exercise Freq (0-7)",
            "social_activity": "Social Activity (0-10)",
            "screen_time": "Screen Time (hrs)",
        }
        for key, label in labels.items():
            frame = ctk.CTkFrame(numeric_frame)
            frame.pack(fill="x", pady=2)
            ctk.CTkLabel(frame, text=label, width=180, anchor="w").pack(side="left")
            entry = ctk.CTkEntry(frame)
            entry.insert(0, SINGLE_NUMERIC_DEFAULTS[key])
            entry.pack(side="right", fill="x", expand=True)
            self.single_field_entries[key] = entry

        ctk.CTkLabel(left, text="Categorical Fields", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", pady=(10, 2)
        )
        cat_frame = ctk.CTkFrame(left)
        cat_frame.pack(fill="x", pady=5)
        self.single_cat_vars = {}
        categoricals = [
            ("Gender", "gender", ["Male", "Female"]),
            ("Family Income Range", "family_income_range", ["Low", "Medium", "High"]),
            (
                "Parental Education",
                "parental_education_level",
                ["High School", "Some College", "Bachelor", "Master", "PhD"],
            ),
            ("Internet Quality", "internet_quality", ["Low", "Medium", "High"]),
            (
                "Study Environment",
                "study_environment",
                ["Quiet Room", "Library", "Dorm", "Cafe", "Co-Learning Group"],
            ),
            ("Learning Style", "learning_style", ["Visual", "Auditory", "Reading", "Kinesthetic"]),
            ("Diet Quality", "diet_quality", ["Poor", "Fair", "Good"]),
        ]
        for label, key, options in categoricals:
            frame = ctk.CTkFrame(cat_frame)
            frame.pack(fill="x", pady=2)
            ctk.CTkLabel(frame, text=label, width=180, anchor="w").pack(side="left")
            var = ctk.StringVar(value=options[0])
            ctk.CTkOptionMenu(frame, values=options, variable=var).pack(
                side="right", fill="x", expand=True
            )
            self.single_cat_vars[key] = var

        ctk.CTkLabel(left, text="Binary Fields", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", pady=(10, 2)
        )
        check_frame = ctk.CTkFrame(left)
        check_frame.pack(fill="x", pady=5)
        self.access_tutoring_var = ctk.StringVar(value="No")
        self.extracurricular_var = ctk.StringVar(value="No")
        self.part_time_job_var = ctk.StringVar(value="No")
        self.make_single_checkbox(check_frame, "Access to Tutoring", self.access_tutoring_var)
        self.make_single_checkbox(
            check_frame, "Extracurricular Participation", self.extracurricular_var
        )
        self.make_single_checkbox(check_frame, "Part-time Job", self.part_time_job_var)

        btn_frame = ctk.CTkFrame(left)
        btn_frame.pack(fill="x", pady=15)
        ctk.CTkButton(
            btn_frame,
            text="Predict",
            command=self.single_predict,
            height=40,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
        ).pack(side="left", fill="x", expand=True, padx=5)
        ctk.CTkButton(btn_frame, text="Clear", command=self.single_clear, height=40).pack(
            side="left", fill="x", expand=True, padx=5
        )

        self.single_result_frame = ctk.CTkFrame(right)
        self.single_result_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.single_result_header = ctk.CTkLabel(
            self.single_result_frame,
            text="Single Student Result",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.single_result_header.pack(anchor="w", padx=12, pady=(12, 6))
        self.single_result_text = ctk.CTkTextbox(self.single_result_frame, width=400, height=300)
        self.single_result_text.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.single_result_text.insert("0.0", "Enter student details and click Predict...")

    def make_single_checkbox(self, parent, text, var):
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", pady=2)
        ctk.CTkLabel(frame, text=text, width=180, anchor="w").pack(side="left")
        ctk.CTkCheckBox(frame, text="Yes", variable=var, onvalue="Yes", offvalue="No").pack(
            side="left", padx=5
        )

    def _build_single_subjects(self):
        for widget in self.single_subjects_frame.winfo_children():
            widget.destroy()
        self.single_subject_entries.clear()
        level = self.single_level.get()
        if level == "O-Level":
            ctk.CTkLabel(
                self.single_subjects_frame,
                text="O-Level subject grades (1-9 or A-E)",
                font=ctk.CTkFont(weight="bold"),
            ).pack(anchor="w", padx=6, pady=(6, 2))
            for i in range(8):
                frame = ctk.CTkFrame(self.single_subjects_frame)
                frame.pack(fill="x", pady=2, padx=6)
                ctk.CTkLabel(frame, text=f"Subject {i + 1} grade:", width=180, anchor="w").pack(
                    side="left"
                )
                entry = ctk.CTkEntry(frame)
                entry.insert(0, "A")
                entry.pack(side="right", fill="x", expand=True)
                self.single_subject_entries.append(entry)
        elif level == "A-Level":
            ctk.CTkLabel(
                self.single_subjects_frame,
                text="A-Level principal subject grades (A, B, C, D, E, O, F)",
                font=ctk.CTkFont(weight="bold"),
            ).pack(anchor="w", padx=6, pady=(6, 2))
            for i in range(3):
                frame = ctk.CTkFrame(self.single_subjects_frame)
                frame.pack(fill="x", pady=2, padx=6)
                ctk.CTkLabel(
                    frame, text=f"Principal Subject {i + 1}:", width=180, anchor="w"
                ).pack(side="left")
                entry = ctk.CTkEntry(frame)
                entry.insert(0, "B")
                entry.pack(side="right", fill="x", expand=True)
                self.single_subject_entries.append(entry)
        else:
            ctk.CTkLabel(
                self.single_subjects_frame,
                text="University CGPA (0.0-4.0)",
                font=ctk.CTkFont(weight="bold"),
            ).pack(anchor="w", padx=6, pady=(6, 2))
            entry = ctk.CTkEntry(self.single_subjects_frame, placeholder_text="e.g. 3.5")
            entry.insert(0, "3.2")
            entry.pack(fill="x", padx=6, pady=5)
            self.single_subject_entries.append(entry)

    def on_single_level_change(self, _choice):
        self._build_single_subjects()

    def single_predict(self):
        level = self.single_level.get()
        data = {}
        warnings = []
        for key, entry in self.single_field_entries.items():
            value, warning = safe_float(key, entry.get(), 0.0)
            data[key] = value
            if warning:
                warnings.append(warning)
        for key, var in self.single_cat_vars.items():
            data[key] = var.get()
        data["access_to_tutoring"] = self.access_tutoring_var.get()
        data["extracurricular_participation"] = self.extracurricular_var.get()
        data["part_time_job"] = self.part_time_job_var.get()

        grades = [entry.get() for entry in self.single_subject_entries]
        if level == "O-Level":
            data["previous_gpa"] = o_level_gpa(grades)
        elif level == "A-Level":
            data["previous_gpa"] = a_level_gpa(grades)
        else:
            value, warning = safe_float("CGPA", grades[0] if grades else 0, 0.0)
            data["previous_gpa"] = value
            if warning:
                warnings.append(warning)

        student_id = self.single_id_entry.get().strip() or "SINGLE-" + datetime.now().strftime(
            "%H%M%S"
        )
        student_name = self.single_name_entry.get().strip() or "Student"

        try:
            prediction = predict_student(data)
        except Exception as exc:
            prediction = {
                "ld_risk": "Error",
                "dropout_risk": "Error",
                "predicted_exam_score": 0,
                "error": str(exc),
            }
            warnings.append(f"Prediction error: {exc}")

        save_prediction(student_id, student_name, prediction)
        report_path = generate_report(
            student_id, student_name, level, prediction, output_dir=self.export_dir
        )

        color = risk_color(prediction.get("ld_risk"))
        self.single_result_header.configure(text=f"{student_name} ({student_id})", text_color=color)
        self.single_result_text.delete("1.0", "end")
        self.single_result_text.insert("1.0", f"Student: {student_name}\n")
        self.single_result_text.insert("end", f"Student ID: {student_id}\n")
        self.single_result_text.insert("end", f"Level: {level}\n")
        self.single_result_text.insert("end", f"Previous GPA: {data['previous_gpa']}\n\n")
        self.single_result_text.insert("end", f"LD Risk: {prediction.get('ld_risk')}\n")
        self.single_result_text.insert("end", f"Dropout Risk: {prediction.get('dropout_risk')}\n")
        self.single_result_text.insert(
            "end", f"Predicted Exam Score: {prediction.get('predicted_exam_score')}\n\n"
        )
        self.single_result_text.insert("end", f"Report saved to:\n{report_path}\n")
        if warnings:
            self.single_result_text.insert("end", "\nAutomatic fixes:\n")
            self.single_result_text.insert("end", "\n".join(warnings))

        self.status.configure(text=f"Single prediction saved. Report: {report_path}")
        self.refresh_reports()
        self.refresh_history()

    def single_clear(self):
        for key, entry in self.single_field_entries.items():
            entry.delete(0, "end")
            entry.insert(0, SINGLE_NUMERIC_DEFAULTS.get(key, ""))
        defaults = {
            "gender": "Male",
            "family_income_range": "Low",
            "parental_education_level": "High School",
            "internet_quality": "Low",
            "study_environment": "Quiet Room",
            "learning_style": "Visual",
            "diet_quality": "Poor",
        }
        for key, var in self.single_cat_vars.items():
            var.set(defaults.get(key, CATEGORICAL_VALUES[key][0]))
        self.access_tutoring_var.set("No")
        self.extracurricular_var.set("No")
        self.part_time_job_var.set("No")
        self.single_id_entry.delete(0, "end")
        self.single_name_entry.delete(0, "end")
        for entry in self.single_subject_entries:
            entry.delete(0, "end")
        self._build_single_subjects()
        self.single_result_header.configure(
            text="Single Student Result",
            text_color=("#0F172A", "#F8FAFC"),
        )
        self.single_result_text.delete("1.0", "end")
        self.single_result_text.insert("1.0", "Enter student details and click Predict...")

    def build_progress_tab(self):
        tab = self.progress_tab
        top = ctk.CTkFrame(tab)
        top.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(top, text="Student ID:").pack(side="left", padx=5)
        self.prog_id_entry = ctk.CTkEntry(top, width=260, placeholder_text="e.g. UG-2026-001")
        self.prog_id_entry.pack(side="left", padx=5)
        ctk.CTkButton(top, text="Track Student", command=self.track_progress).pack(
            side="left", padx=5
        )
        ctk.CTkButton(top, text="Export Tracking CSV", command=self.export_student_tracking_csv).pack(
            side="left", padx=5
        )

        self.prog_chart_frame = ctk.CTkFrame(tab)
        self.prog_chart_frame.pack(fill="both", expand=True, padx=10, pady=10)

    def track_progress(self):
        student_id = self.prog_id_entry.get().strip()
        if not student_id:
            messagebox.showwarning("Missing ID", "Enter a student ID.")
            return

        df = self.read_predictions_df()
        if df.empty:
            messagebox.showinfo("No data", "No prediction history has been saved yet.")
            return
        df = df[df["student_id"].astype(str) == student_id].copy()
        if df.empty:
            messagebox.showinfo("Not found", f"No records for {student_id}.")
            return

        for widget in self.prog_chart_frame.winfo_children():
            widget.destroy()

        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        df = df.sort_values("created_at")
        fig, ax = plt.subplots(figsize=(8, 4), facecolor="#F8FAFC")
        ax.plot(df["created_at"], df["predicted_exam_score"], marker="o", color="#2563EB")
        ax.set_title(f"Predicted Exam Score Trend - {student_id}")
        ax.set_xlabel("Prediction Date")
        ax.set_ylabel("Predicted Score")
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        self.embed_chart(fig, self.prog_chart_frame, fill=True)

        latest = df.iloc[-1]
        summary = ctk.CTkFrame(self.prog_chart_frame)
        summary.pack(fill="x", padx=12, pady=8)
        ctk.CTkLabel(
            summary,
            text=(
                f"Latest: LD={latest.get('ld_risk')} | Dropout={latest.get('dropout_risk')} | "
                f"Score={latest.get('predicted_exam_score')}"
            ),
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=10, pady=10)

    def build_reports_tab(self):
        tab = self.reports_tab
        top = ctk.CTkFrame(tab)
        top.pack(fill="x", padx=10, pady=10)
        ctk.CTkButton(top, text="Refresh Charts", command=self.refresh_reports).pack(
            side="left", padx=5
        )
        ctk.CTkButton(top, text="Save Master PDF As", command=self.save_master_pdf_as).pack(
            side="left", padx=5
        )
        ctk.CTkButton(top, text="Year Performance PDF", command=self.save_year_performance_pdf).pack(
            side="left", padx=5
        )
        ctk.CTkButton(top, text="Export Class Summary", command=self.export_class_summary_csv).pack(
            side="left", padx=5
        )

        self.rpt_frame = ctk.CTkScrollableFrame(tab, width=1300, height=650)
        self.rpt_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.refresh_reports()

    def refresh_reports(self):
        for widget in self.rpt_frame.winfo_children():
            widget.destroy()
        plt.close("all")

        df = self.read_predictions_df()
        if df.empty:
            ctk.CTkLabel(self.rpt_frame, text="No prediction data yet.").pack(pady=30)
            return

        df["predicted_exam_score"] = pd.to_numeric(df["predicted_exam_score"], errors="coerce").fillna(0)
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        colors = ["#DC2626", "#F97316", "#16A34A", "#6B7280"]

        chart_grid = ctk.CTkFrame(self.rpt_frame, fg_color="transparent")
        chart_grid.pack(fill="both", expand=True)
        for col in range(2):
            chart_grid.grid_columnconfigure(col, weight=1)

        self.add_chart_card(chart_grid, 0, 0, self.chart_ld_distribution(df, colors))
        self.add_chart_card(chart_grid, 0, 1, self.chart_avg_score_by_ld(df, colors))
        self.add_chart_card(chart_grid, 1, 0, self.chart_dropout_counts(df))
        self.add_chart_card(chart_grid, 1, 1, self.chart_score_histogram(df))
        self.add_chart_card(chart_grid, 2, 0, self.chart_predictions_over_time(df))

        summary = ctk.CTkFrame(chart_grid, fg_color=("#FFFFFF", "#111827"), corner_radius=8)
        summary.grid(row=2, column=1, sticky="nsew", padx=8, pady=8)
        self.fill_reports_summary(summary, df)

    def add_chart_card(self, parent, row, column, fig):
        card = ctk.CTkFrame(parent, fg_color=("#FFFFFF", "#111827"), corner_radius=8)
        card.grid(row=row, column=column, sticky="nsew", padx=8, pady=8)
        self.embed_chart(fig, card)

    def embed_chart(self, fig, parent, fill=False):
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        widget = canvas.get_tk_widget()
        if fill:
            widget.pack(fill="both", expand=True, padx=10, pady=10)
        else:
            widget.pack(fill="both", expand=True, padx=8, pady=8)
        self.chart_canvases.append(canvas)

    def chart_ld_distribution(self, df, colors):
        fig, ax = plt.subplots(figsize=(5, 3.4), facecolor="#F8FAFC")
        counts = df["ld_risk"].fillna("Unknown").value_counts()
        ax.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=colors[: len(counts)])
        ax.set_title("LD Risk Distribution")
        fig.tight_layout()
        return fig

    def chart_avg_score_by_ld(self, df, colors):
        fig, ax = plt.subplots(figsize=(5, 3.4), facecolor="#F8FAFC")
        avg_scores = df.groupby("ld_risk")["predicted_exam_score"].mean().sort_values()
        ax.bar(avg_scores.index.astype(str), avg_scores.values, color=colors[: len(avg_scores)])
        ax.set_title("Average Predicted Score by LD Risk")
        ax.set_ylabel("Score")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        return fig

    def chart_dropout_counts(self, df):
        fig, ax = plt.subplots(figsize=(5, 3.4), facecolor="#F8FAFC")
        counts = df["dropout_risk"].fillna("Unknown").value_counts()
        bar_colors = [dropout_color(value) for value in counts.index]
        ax.bar(counts.index.astype(str), counts.values, color=bar_colors)
        ax.set_title("Dropout Risk Count")
        ax.set_ylabel("Students")
        fig.tight_layout()
        return fig

    def chart_score_histogram(self, df):
        fig, ax = plt.subplots(figsize=(5, 3.4), facecolor="#F8FAFC")
        ax.hist(df["predicted_exam_score"], bins=12, color="#2563EB", edgecolor="white")
        ax.set_title("Distribution of Predicted Scores")
        ax.set_xlabel("Score")
        ax.set_ylabel("Frequency")
        fig.tight_layout()
        return fig

    def chart_predictions_over_time(self, df):
        fig, ax = plt.subplots(figsize=(5, 3.4), facecolor="#F8FAFC")
        daily = df.dropna(subset=["created_at"]).copy()
        if daily.empty:
            ax.text(0.5, 0.5, "No dated records", ha="center", va="center")
        else:
            daily["date"] = daily["created_at"].dt.date
            trend = daily.groupby("date")["predicted_exam_score"].mean()
            ax.plot(trend.index.astype(str), trend.values, marker="o", color="#0F766E")
        ax.set_title("Average Score Over Time")
        ax.set_ylabel("Avg Score")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        return fig

    def fill_reports_summary(self, parent, df):
        total = len(df)
        high_ld = sum(df["ld_risk"] == "High LD Risk")
        dropout = sum(
            df["dropout_risk"].astype(str).str.lower().isin(["yes", "high", "at risk", "1", "true"])
        )
        avg_score = round(df["predicted_exam_score"].mean(), 1) if total else 0
        low_scores = sum(df["predicted_exam_score"] < 50)
        ctk.CTkLabel(
            parent,
            text="School Outlook",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=("#1E40AF", "#93C5FD"),
        ).pack(anchor="w", padx=12, pady=(12, 6))
        for label, value, color in (
            ("Total predictions", total, "#2563EB"),
            ("High LD risk", high_ld, "#DC2626"),
            ("Dropout risk", dropout, "#B91C1C"),
            ("Average mark", avg_score, "#16A34A"),
            ("Marks below 50", low_scores, "#F97316"),
        ):
            item = ctk.CTkFrame(parent, fg_color=color, corner_radius=8)
            item.pack(fill="x", padx=12, pady=5)
            ctk.CTkLabel(
                item,
                text=f"{label}: {value}",
                text_color="white",
                font=ctk.CTkFont(size=15, weight="bold"),
            ).pack(anchor="w", padx=12, pady=8)

    def build_history_tab(self):
        tab = self.history_tab
        top = ctk.CTkFrame(tab)
        top.pack(fill="x", padx=10, pady=10)
        ctk.CTkButton(top, text="Refresh", command=self.refresh_history).pack(side="left", padx=5)
        ctk.CTkButton(top, text="Export Student Tracking CSV", command=self.export_student_tracking_csv).pack(
            side="left", padx=5
        )
        self.hist_text = ctk.CTkTextbox(tab, width=1300, height=600)
        self.hist_text.pack(fill="both", expand=True, padx=10, pady=10)
        self.refresh_history()

    def refresh_history(self):
        df = self.read_predictions_df()
        self.hist_text.delete("1.0", "end")
        if df.empty:
            self.hist_text.insert("1.0", "No records.")
        else:
            self.hist_text.insert("1.0", df.to_string(index=False))

    def configure_drag_and_drop(self):
        try:
            from tkinterdnd2 import DND_FILES, TkinterDnD

            TkinterDnD._require(self)
            self.drop_frame.drop_target_register(DND_FILES)
            self.drop_frame.dnd_bind("<<Drop>>", self.on_drop)
            self.drop_label.configure(text="Drop CSV here\nor use Browse CSV")
        except Exception:
            self.drop_label.configure(text="CSV drop area\nBrowse CSV is available")

    def on_drop(self, event):
        path = str(event.data).strip()
        if path.startswith("{") and path.endswith("}"):
            path = path[1:-1]
        if path.lower().endswith(".csv"):
            self.set_csv_path(path)
        else:
            messagebox.showerror("Invalid file", "Please drop a CSV file.")

    def on_level_changed(self):
        self.valid_df = None
        self.validation_label.configure(text="")
        if self.csv_path:
            self.validate_selected_csv()

    def choose_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if path:
            self.set_csv_path(path)

    def set_csv_path(self, path):
        self.csv_path = path
        self.file_info.configure(text=Path(path).name)
        self.validate_selected_csv()

    def download_template(self):
        columns = REQUIRED_COLUMNS + expected_level_columns(self.level_var.get())
        sample = {column: "" for column in columns}
        sample.update(
            {
                "student_id": "STU-0001",
                "student_name": "Sample Student",
                "study_hours_per_day": 4,
                "social_media_hours": 2,
                "netflix_hours": 1,
                "attendance_percentage": 85,
                "sleep_hours": 7,
                "time_management_score": 7,
                "motivation_level": 8,
                "exam_anxiety_score": 4,
                "mental_health_rating": 7,
                "stress_level": 5,
                "parental_support_level": 7,
                "age": 19,
                "exercise_frequency": 3,
                "social_activity": 3,
                "screen_time": 5,
                "gender": "Male",
                "family_income_range": "Medium",
                "access_to_tutoring": "No",
                "parental_education_level": "High School",
                "internet_quality": "Medium",
                "extracurricular_participation": "Yes",
                "part_time_job": "No",
                "study_environment": "Library",
                "learning_style": "Visual",
                "diet_quality": "Good",
            }
        )
        for column in expected_level_columns(self.level_var.get()):
            sample[column] = "A" if column != "CGPA" else 3.2

        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"{self.level_var.get().lower().replace('-', '_')}_template.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if filepath:
            pd.DataFrame([sample], columns=columns).to_csv(filepath, index=False)
            messagebox.showinfo("Template saved", f"Template saved to {filepath}")

    def choose_export_folder(self):
        path = filedialog.askdirectory(initialdir=str(self.export_dir))
        if path:
            self.export_dir = Path(path)
            self.export_dir.mkdir(exist_ok=True, parents=True)
            self.export_location_label.configure(text=str(self.export_dir))
            self.status.configure(text=f"Export folder set to {self.export_dir}")

    def validate_selected_csv(self):
        if not self.csv_path:
            return
        try:
            valid, errors = validate_csv(self.csv_path, self.level_var.get())
            self.valid_df = valid
            if errors:
                self.export_dir.mkdir(exist_ok=True, parents=True)
                error_path = self.export_dir / f"{Path(self.csv_path).stem}_validation_warnings.txt"
                error_path.write_text("\n".join(errors), encoding="utf-8")
                self.validation_label.configure(
                    text=(
                        f"Validation found {len(errors)} warning(s). Valid rows: {len(valid)}. "
                        f"Saved to: {error_path}"
                    )
                )
            else:
                self.validation_label.configure(
                    text=f"CSV validated successfully. Valid rows: {len(valid)}."
                )
        except Exception as exc:
            self.valid_df = None
            messagebox.showerror("Validation error", str(exc))

    def process_batch(self):
        if self.processing:
            return
        if self.valid_df is None:
            messagebox.showerror("Validate first", "Please choose and validate a CSV.")
            return
        if len(self.valid_df) == 0:
            messagebox.showerror("No valid rows", "The selected CSV has no valid rows to process.")
            return

        self.processing = True
        self.process_btn.configure(state="disabled", text="Processing...")
        self.results_data.clear()
        self.processing_warnings.clear()
        self.latest_batch_pdf = None
        self.latest_csv_path = None
        self.latest_warnings_path = None
        self.summary_label.configure(text="Processing...")
        self.update_metrics()
        self.progress.set(0)
        self.eta_label.configure(text="")
        for widget in self.results_frame.winfo_children():
            widget.destroy()

        df = self.valid_df.copy()
        level = self.level_var.get()
        self.export_dir.mkdir(exist_ok=True, parents=True)
        threading.Thread(target=self._run_batch, args=(df, level, self.export_dir), daemon=True).start()

    def _run_batch(self, df, level, export_dir):
        total = len(df)
        start_time = time.time()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        for position, (_idx, row) in enumerate(df.iterrows(), start=1):
            student_id = str(row.get("student_id", f"STU-{position:04d}"))
            student_name = str(row.get("student_name", "Unknown"))
            row_warnings = []

            try:
                data, row_warnings = self.row_to_prediction_data(row, level)
                prediction = predict_student(data)
            except Exception as exc:
                prediction = {
                    "ld_risk": "Error",
                    "dropout_risk": "Error",
                    "predicted_exam_score": 0,
                    "error": str(exc),
                }
                row_warnings.append(f"Prediction error: {exc}")

            save_prediction(student_id, student_name, prediction)
            if self.pdf_var.get():
                generate_report(student_id, student_name, level, prediction, output_dir=export_dir)

            if row_warnings:
                self.processing_warnings.append(
                    f"Row {position + 1} ({student_id} - {student_name}): "
                    + "; ".join(row_warnings)
                )

            result = {
                "student_id": student_id,
                "name": student_name,
                "warnings": len(row_warnings),
                **prediction,
            }
            self.results_data.append(result)

            elapsed = time.time() - start_time
            remaining = (elapsed / position) * (total - position)
            self.after(0, self.update_batch_progress, position, total, remaining, result)

        batch_pdf = generate_batch_summary(
            self.results_data,
            level,
            output_path=export_dir / f"batch_dashboard_{timestamp}.pdf",
        )
        csv_path = None
        if self.csv_export_var.get():
            csv_path = export_dir / f"batch_results_{timestamp}.csv"
            pd.DataFrame(self.results_data).to_csv(csv_path, index=False)

        warnings_path = None
        if self.processing_warnings:
            warnings_path = export_dir / f"processing_warnings_{timestamp}.txt"
            warnings_path.write_text("\n".join(self.processing_warnings), encoding="utf-8")

        self.after(0, self.finish_batch, total, batch_pdf, csv_path, warnings_path, export_dir)

    def row_to_prediction_data(self, row, level):
        data = {}
        warnings = []
        for column in NUMERIC_COLUMNS:
            value, warning = safe_float(column, row.get(column, ""), 0.0)
            data[column] = value
            if warning:
                warnings.append(warning)
        for column in CATEGORICAL_VALUES:
            value, warning = standardize_value(column, row.get(column, ""))
            data[column] = value
            if warning:
                warnings.append(warning)

        if level == "O-Level":
            grades = [row.get(f"Subject{i}", "") for i in range(1, 9)]
            data["previous_gpa"] = o_level_gpa(grades)
        elif level == "A-Level":
            grades = [row.get(f"Subject{i}", "") for i in range(1, 4)]
            data["previous_gpa"] = a_level_gpa(grades)
        else:
            value, warning = safe_float("CGPA", row.get("CGPA", 0), 0.0)
            data["previous_gpa"] = value
            if warning:
                warnings.append(warning)
        return data, warnings

    def update_batch_progress(self, done, total, remaining, result):
        self.add_result_row(result)
        self.progress.set(done / total)
        self.eta_label.configure(
            text=f"ETA: {int(remaining // 60)} min {int(remaining % 60)} sec"
        )
        self.status.configure(text=f"Processed {done}/{total}")
        self.update_summary()
        self.update_metrics()

    def add_result_row(self, result):
        frame = ctk.CTkFrame(
            self.results_frame,
            fg_color=("#FFFFFF", "#111827"),
            border_width=2,
            border_color=risk_color(result.get("ld_risk")),
            corner_radius=8,
        )
        frame.pack(fill="x", pady=4, padx=2)

        values = (
            f"{result.get('student_id')} | {result.get('name')}",
            result.get("ld_risk", ""),
            result.get("dropout_risk", ""),
            str(result.get("predicted_exam_score", "")),
        )
        widths = (220, 130, 120, 70)
        colors = (
            ("#0F172A", "#F8FAFC"),
            (risk_color(result.get("ld_risk")), risk_color(result.get("ld_risk"))),
            (dropout_color(result.get("dropout_risk")), dropout_color(result.get("dropout_risk"))),
            (score_color(result.get("predicted_exam_score")), score_color(result.get("predicted_exam_score"))),
        )
        for value, width, color in zip(values, widths, colors):
            ctk.CTkLabel(
                frame,
                text=value,
                text_color=color,
                width=width,
                anchor="w",
                wraplength=width - 10,
                font=ctk.CTkFont(size=12, weight="bold" if width != 220 else "normal"),
            ).pack(side="left", padx=4, pady=5)

        warning_count = int(result.get("warnings", 0) or 0)
        if warning_count:
            ctk.CTkLabel(
                frame,
                text=f"{warning_count} fix",
                text_color="#F97316",
                width=55,
                font=ctk.CTkFont(size=12, weight="bold"),
            ).pack(side="left", padx=4, pady=5)

    def update_summary(self):
        counts = {"High LD Risk": 0, "General At-Risk": 0, "Stable": 0}
        for result in self.results_data:
            risk = result.get("ld_risk")
            if risk in counts:
                counts[risk] += 1
        self.summary_label.configure(
            text=(
                f"High LD: {counts['High LD Risk']} | "
                f"At-Risk: {counts['General At-Risk']} | Stable: {counts['Stable']}"
            )
        )

    def update_metrics(self):
        total = len(self.results_data)
        high_ld = sum(1 for row in self.results_data if row.get("ld_risk") == "High LD Risk")
        dropout = sum(
            1
            for row in self.results_data
            if str(row.get("dropout_risk", "")).strip().lower()
            in {"yes", "high", "at risk", "1", "true"}
        )
        scores = []
        for row in self.results_data:
            try:
                scores.append(float(row.get("predicted_exam_score", 0)))
            except (TypeError, ValueError):
                pass
        avg_score = round(sum(scores) / len(scores), 1) if scores else 0
        values = {
            "total": total,
            "high_ld": high_ld,
            "dropout": dropout,
            "avg_score": avg_score,
            "warnings": len(self.processing_warnings),
        }
        for key, value in values.items():
            if key in self.metric_cards:
                self.metric_cards[key].configure(text=str(value))

    def finish_batch(self, total, batch_pdf, csv_path, warnings_path, export_dir):
        self.processing = False
        self.process_btn.configure(state="normal", text="Process Batch")
        self.eta_label.configure(text="")
        self.progress.set(1)
        self.latest_batch_pdf = batch_pdf
        self.latest_csv_path = csv_path
        self.latest_warnings_path = warnings_path
        self.update_metrics()
        self.status.configure(text=f"Batch complete - {total} students. Saved to {export_dir}")
        self.refresh_reports()
        self.refresh_history()

    def read_predictions_df(self):
        db_path = project_root / "predictions.db"
        if not db_path.exists():
            return pd.DataFrame()
        with sqlite3.connect(db_path) as conn:
            try:
                return pd.read_sql_query(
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
                    """,
                    conn,
                )
            except Exception:
                return pd.DataFrame()

    def has_batch_results(self):
        if not self.results_data:
            messagebox.showinfo("No batch yet", "Process a batch first, then export reports.")
            return False
        return True

    def save_master_pdf_as(self):
        rows = self.results_data if self.results_data else fetch_predictions()
        if not rows:
            messagebox.showinfo("No data", "No predictions are available yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            initialfile="student_success_master_dashboard.pdf",
            filetypes=[("PDF files", "*.pdf")],
        )
        if path:
            self.latest_batch_pdf = generate_batch_summary(
                rows,
                self.level_var.get() if hasattr(self, "level_var") else "All predictions",
                output_path=path,
                title="Student Success Master Dashboard",
            )
            messagebox.showinfo("PDF saved", f"Saved master dashboard to {path}")

    def export_results_csv_as(self):
        rows = self.results_data if self.results_data else fetch_predictions()
        if not rows:
            messagebox.showinfo("No data", "No predictions are available yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile="student_success_results.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            pd.DataFrame(rows).to_csv(path, index=False)
            self.latest_csv_path = Path(path)
            messagebox.showinfo("CSV saved", f"Saved full results to {path}")

    def class_summary_rows(self, rows):
        total = len(rows)
        high_ld = sum(1 for row in rows if row.get("ld_risk") == "High LD Risk")
        at_risk = sum(1 for row in rows if row.get("ld_risk") == "General At-Risk")
        stable = sum(1 for row in rows if row.get("ld_risk") == "Stable")
        dropout = sum(
            1
            for row in rows
            if str(row.get("dropout_risk", "")).strip().lower()
            in {"yes", "high", "at risk", "1", "true"}
        )
        scores = []
        for row in rows:
            try:
                scores.append(float(row.get("predicted_exam_score", 0)))
            except (TypeError, ValueError):
                pass
        average = round(sum(scores) / len(scores), 1) if scores else 0
        return [
            {"metric": "Total Students", "value": total},
            {"metric": "High LD Risk", "value": high_ld},
            {"metric": "General At-Risk", "value": at_risk},
            {"metric": "Stable", "value": stable},
            {"metric": "Dropout Risk", "value": dropout},
            {"metric": "Average Predicted Mark", "value": average},
            {"metric": "Marks 0-49", "value": sum(1 for score in scores if score < 50)},
            {"metric": "Marks 50-74", "value": sum(1 for score in scores if 50 <= score < 75)},
            {"metric": "Marks 75-100", "value": sum(1 for score in scores if score >= 75)},
        ]

    def export_class_summary_csv(self):
        rows = self.results_data if self.results_data else fetch_predictions()
        if not rows:
            messagebox.showinfo("No data", "No predictions are available yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile="class_performance_summary.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            pd.DataFrame(self.class_summary_rows(rows)).to_csv(path, index=False)
            messagebox.showinfo("Summary saved", f"Saved class performance summary to {path}")

    def save_year_performance_pdf(self):
        rows = fetch_predictions()
        if not rows:
            messagebox.showinfo("No history", "No saved predictions were found in the database.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            initialfile="year_performance_dashboard.pdf",
            filetypes=[("PDF files", "*.pdf")],
        )
        if path:
            generate_batch_summary(
                rows,
                "All saved predictions",
                output_path=path,
                title="Year Performance Dashboard",
            )
            messagebox.showinfo("PDF saved", f"Saved year performance dashboard to {path}")

    def export_student_tracking_csv(self):
        rows = fetch_predictions()
        if not rows:
            messagebox.showinfo("No history", "No saved predictions were found in the database.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile="student_prediction_tracking.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            pd.DataFrame(rows).to_csv(path, index=False)
            messagebox.showinfo("Tracking saved", f"Saved student tracking history to {path}")

    def save_warnings_as(self):
        if not self.processing_warnings:
            messagebox.showinfo("No warnings", "There are no processing warnings for the latest batch.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile="processing_warnings.txt",
            filetypes=[("Text files", "*.txt")],
        )
        if path:
            Path(path).write_text("\n".join(self.processing_warnings), encoding="utf-8")
            self.latest_warnings_path = Path(path)
            messagebox.showinfo("Warnings saved", f"Saved processing warnings to {path}")

    def export_filtered(self, risk_level):
        filtered = [row for row in self.results_data if row.get("ld_risk") == risk_level]
        if not filtered:
            messagebox.showinfo("No data", f"No students with {risk_level}.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"{risk_level.replace(' ', '_').lower()}_students.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            pd.DataFrame(filtered).to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved {len(filtered)} students to {path}")

    def open_reports(self):
        self.export_dir.mkdir(exist_ok=True, parents=True)
        os.startfile(str(self.export_dir))

    def open_path(self, path):
        if not path:
            messagebox.showinfo("Not ready", "Run or export a report first.")
            return
        path = Path(path)
        if not path.exists():
            messagebox.showerror("Missing file", f"Could not find {path}")
            return
        os.startfile(str(path))


if __name__ == "__main__":
    app = EWDashboard()
    app.mainloop()
