"""Load the selected model and predict sentiment."""
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]

def load_model(model_name=None):
    if model_name is None:
        best_file = ROOT / "results" / "best_model.txt"
        model_name = best_file.read_text().strip() if best_file.exists() else "linear_svm"
    path = ROOT / "models" / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Train models first.")
    return joblib.load(path)

def predict_sentiment(text, model=None):
    model = model or load_model()
    label = model.predict([text])[0]
    scores = None
    if hasattr(model, "predict_proba"):
        scores = dict(zip(model.classes_, model.predict_proba([text])[0].round(4)))
    elif hasattr(model, "decision_function"):
        raw = model.decision_function([text])
        if len(model.classes_) == 2:
            scores = {str(model.classes_[0]): float(-raw[0]),
                      str(model.classes_[1]): float(raw[0])}
        else:
            scores = dict(zip(model.classes_, raw[0].round(4)))
    return label, scores
