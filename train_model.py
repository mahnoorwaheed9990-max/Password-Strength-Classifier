"""
Train the password-strength classifier.
Run: python train_model.py
The original dataset is intentionally not bundled or uploaded.
Place your authorized CSV at dataset/data.csv before training.
"""
import re
import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def feature_engineering(series):
    s = pd.Series(series).fillna("").astype(str)
    f = pd.DataFrame(index=s.index)
    f["length"] = s.str.len()
    f["lower"] = s.str.count(r"[a-z]")
    f["upper"] = s.str.count(r"[A-Z]")
    f["digits"] = s.str.count(r"\d")
    f["special"] = s.str.count(r"[^A-Za-z0-9]")
    f["unique_chars"] = s.map(lambda x: len(set(x)))
    f["unique_ratio"] = f["unique_chars"] / f["length"].clip(lower=1)
    f["has_lower"] = s.str.contains(r"[a-z]").astype(int)
    f["has_upper"] = s.str.contains(r"[A-Z]").astype(int)
    f["has_digit"] = s.str.contains(r"\d").astype(int)
    f["has_special"] = s.str.contains(r"[^A-Za-z0-9]").astype(int)
    f["repeat_adjacent"] = s.map(lambda x: sum(a == b for a, b in zip(x, x[1:])))
    f["alpha_only"] = s.str.fullmatch(r"[A-Za-z]+").fillna(False).astype(int)
    f["numeric_only"] = s.str.fullmatch(r"\d+").fillna(False).astype(int)
    f["lowercase_only"] = s.str.fullmatch(r"[a-z]+").fillna(False).astype(int)
    f["uppercase_only"] = s.str.fullmatch(r"[A-Z]+").fillna(False).astype(int)
    f["has_common_sequence"] = s.str.lower().str.contains(
        r"123|abc|qwerty|password|admin", regex=True
    ).astype(int)
    return f.astype("float32")

def main():
    data = pd.read_csv("dataset/data.csv", engine="python", on_bad_lines="skip")
    data = data[["password", "strength"]].dropna()
    data["password"] = data["password"].astype(str)
    data["strength"] = pd.to_numeric(data["strength"], errors="coerce")
    data = data.dropna(subset=["strength"])
    data = data[data["strength"].isin([0, 1, 2])].drop_duplicates("password")
    X = feature_engineering(data["password"])
    y = data["strength"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = HistGradientBoostingClassifier(
        max_iter=140, learning_rate=0.12, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=42
    )
    model.fit(X_train, y_train,
              sample_weight=compute_sample_weight("balanced", y_train))
    predictions = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, predictions))
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\\n", confusion_matrix(y_test, predictions))
    joblib.dump({"model": model, "feature_columns": list(X.columns),
                 "labels": {0:"Weak", 1:"Medium", 2:"Strong"}},
                "models/password_strength_model.joblib")
    print("Saved model to models/password_strength_model.joblib")

if __name__ == "__main__":
    main()
