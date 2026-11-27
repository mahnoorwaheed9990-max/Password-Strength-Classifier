

"""Prediction service. Passwords are processed in memory and never stored."""

import joblib
from train_model import feature_engineering

# Load the trained model
BUNDLE = joblib.load("models/password_strength_model.joblib")
MODEL = BUNDLE["model"]
LABELS = BUNDLE["labels"]


def predict_strength(password: str):
    features = feature_engineering([password])
    probabilities = MODEL.predict_proba(features)[0]

    predicted = int(MODEL.classes_[probabilities.argmax()])

    return {
        "label": LABELS[predicted],
        "class_id": predicted,
        "confidence": round(float(probabilities.max()) * 100, 4),
        "probabilities": {
            LABELS[int(cls)]: round(float(prob) * 100, 4)
            for cls, prob in zip(MODEL.classes_, probabilities)
        }
    }
