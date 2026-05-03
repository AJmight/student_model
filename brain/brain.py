import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class StudentBrain:
    def __init__(self, models_dir=None):
        """
        Initialize the brain by loading all student models and preprocessors.

        Args:
            models_dir (str or Path, optional): Path to the folder containing .pkl files.
                Defaults to the "models" folder next to this file.
        """
        if models_dir is None:
            models_dir = Path(__file__).parent / "models"

        self.models_dir = Path(models_dir)
        self._load_models()
        self._load_preprocessors()
        print("StudentBrain initialized and ready.")

    def _load_models(self):
        """Load the three distilled student models."""
        self.model_ld = joblib.load(self.models_dir / "student_ld_risk.pkl")
        self.model_dropout = joblib.load(self.models_dir / "student_dropout.pkl")
        self.model_exam = joblib.load(self.models_dir / "student_exam_score.pkl")
        print("  - Student models loaded.")

    def _load_preprocessors(self):
        """Load all preprocessing objects required to transform raw input."""
        with open(self.models_dir / "distraction_scaler.pkl", "rb") as file_handle:
            self.distraction_scaler = pickle.load(file_handle)
        with open(self.models_dir / "distraction_pca.pkl", "rb") as file_handle:
            self.distraction_pca = pickle.load(file_handle)
        with open(self.models_dir / "resource_baseline_model.pkl", "rb") as file_handle:
            self.resource_baseline = pickle.load(file_handle)
        with open(self.models_dir / "resource_encoders.pkl", "rb") as file_handle:
            self.resource_encoders = pickle.load(file_handle)
        with open(self.models_dir / "label_encoders.pkl", "rb") as file_handle:
            self.label_encoders = pickle.load(file_handle)
        with open(self.models_dir / "le_ld_risk.pkl", "rb") as file_handle:
            self.le_ld_risk = pickle.load(file_handle)
        with open(self.models_dir / "feature_columns.pkl", "rb") as file_handle:
            self.feature_columns = pickle.load(file_handle)

        self.le_dropout = None
        le_dropout_path = self.models_dir / "le_dropout.pkl"
        if le_dropout_path.exists():
            with open(le_dropout_path, "rb") as file_handle:
                self.le_dropout = pickle.load(file_handle)

        print("  - Preprocessors loaded.")

    def _safe_label_encode(self, encoder, value, default_class=None):
        """
        Safely encode a categorical value, falling back to a default if unseen.
        """
        if value in encoder.classes_:
            return encoder.transform([value])[0]

        if default_class is not None and default_class in encoder.classes_:
            return encoder.transform([default_class])[0]

        return 0

    def _safe_float(self, value, default=0.0):
        """Safely coerce a raw value to float."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def preprocess(self, raw_data):
        """
        Transform a raw student dictionary into a feature vector ready for prediction.

        Args:
            raw_data (dict): Keys like "previous_gpa", "study_hours_per_day", "gender", etc.

        Returns:
            np.ndarray: Feature vector of shape (1, n_features) in correct order.
        """
        df = pd.DataFrame([raw_data])

        distraction_features = ["social_media_hours", "netflix_hours"]
        x_dist = df[distraction_features].astype(np.float32)
        x_dist_scaled = self.distraction_scaler.transform(x_dist)
        df["distraction_index"] = self.distraction_pca.transform(x_dist_scaled).flatten()

        resource_features = list(getattr(self.resource_baseline, "feature_names_in_", []))
        if not resource_features:
            resource_features = [f"{column}_enc" for column in self.resource_encoders.keys()]

        res_encoded = {}
        for feature_name in resource_features:
            source_name = feature_name[:-4] if feature_name.endswith("_enc") else feature_name
            if source_name in self.resource_encoders:
                encoder = self.resource_encoders[source_name]
                raw_value = str(raw_data.get(source_name, ""))
                res_encoded[feature_name] = self._safe_label_encode(encoder, raw_value)
            else:
                res_encoded[feature_name] = self._safe_float(raw_data.get(source_name, 0))

        res_df = pd.DataFrame([res_encoded])
        df["expected_gpa"] = self.resource_baseline.predict(res_df[resource_features])[0]
        df["performance_residual"] = df["previous_gpa"] - df["expected_gpa"]
        df["ld_index"] = df["performance_residual"] * df["study_hours_per_day"]

        categorical_features = list(self.label_encoders.keys())
        for column in categorical_features:
            encoder = self.label_encoders[column]
            raw_value = str(raw_data.get(column, ""))
            df[f"{column}_encoded"] = self._safe_label_encode(encoder, raw_value)

        for column in self.feature_columns:
            if column not in df.columns:
                df[column] = 0

        df = df[self.feature_columns]
        return df.values.astype(np.float32)

    def _decode_dropout_label(self, predicted_value):
        """Decode dropout output even when the dropout label encoder is unavailable."""
        if self.le_dropout is not None:
            return self.le_dropout.inverse_transform([predicted_value])[0]

        if isinstance(predicted_value, str):
            return predicted_value

        if hasattr(self.model_dropout, "classes_"):
            model_classes = list(self.model_dropout.classes_)
            if predicted_value in model_classes:
                if all(isinstance(item, str) for item in model_classes):
                    return str(predicted_value)
            if isinstance(predicted_value, (int, np.integer)) and 0 <= int(predicted_value) < len(model_classes):
                mapped_value = model_classes[int(predicted_value)]
                if isinstance(mapped_value, str):
                    return mapped_value

        if isinstance(predicted_value, (int, np.integer, float, np.floating)):
            return "Yes" if int(predicted_value) == 1 else "No"

        return str(predicted_value)

    def predict(self, raw_data):
        """
        Main prediction entry point for the rest of the app.

        Args:
            raw_data (dict): Student information from UI or CSV.

        Returns:
            dict: Predictions for all three tasks.
        """
        features = self.preprocess(raw_data)

        ld_class_idx = self.model_ld.predict(features)[0]
        ld_label = self.le_ld_risk.inverse_transform([ld_class_idx])[0]

        dropout_class_idx = self.model_dropout.predict(features)[0]
        dropout_label = self._decode_dropout_label(dropout_class_idx)

        exam_score = float(self.model_exam.predict(features)[0])

        return {
            "ld_risk": ld_label,
            "dropout_risk": dropout_label,
            "predicted_exam_score": round(exam_score, 1),
        }


_brain_instance = None


def get_brain(models_dir=None):
    """Return a singleton instance of StudentBrain."""
    global _brain_instance
    if _brain_instance is None:
        _brain_instance = StudentBrain(models_dir)
    return _brain_instance


def predict_student(student_dict):
    """Convenience function for other modules."""
    brain = get_brain()
    return brain.predict(student_dict)
