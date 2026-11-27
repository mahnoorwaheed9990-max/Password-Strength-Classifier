# Password Strength Classifier

A Flask web application backed by a trained scikit-learn model that classifies a sample password as Weak (0), Medium (1), or Strong (2).

## Important data-safety note
The supplied dataset appears to contain leaked password material. The raw CSV is deliberately excluded from this repository/package. Do not upload, redistribute, or use real passwords. The app does not store submitted values. Use synthetic examples only.

## Run locally (Windows PowerShell)
1. Install Python 3.11 or newer (the bundled model was trained with scikit-learn 1.8.0).
2. Open this folder in VS Code.
3. Create and activate a virtual environment:
   `py -m venv .venv`
   `.venv\Scripts\Activate.ps1`
4. Install packages: `pip install -r requirements.txt`
5. Run the app: `python app.py`
6. Open http://127.0.0.1:5000

The trained model is included at `models/password_strength_model.joblib`.

## Retraining
Place an authorized, non-sensitive CSV with `password` and `strength` columns at `dataset/data.csv`, then run `python train_model.py`. The original dataset is not included because of its sensitive origin.

## Model
HistGradientBoostingClassifier, 17 engineered character-pattern features, stratified 80/20 split, random_state=42, class-balanced sample weights. Labels: 0=Weak, 1=Medium, 2=Strong.

## Test
Run `python test_model.py` after providing an authorized dataset and training the model. The test split used in the completed training run achieved 100.000% accuracy. This unusually high score may reflect label rules that correlate closely with the engineered features; it must not be interpreted as guaranteed real-world accuracy.

## GitHub
Create a new **private** repository, upload this project folder, and keep dataset files excluded. Do not commit API keys, secrets, or the raw password dataset.
