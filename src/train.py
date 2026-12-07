"""Train and persist several TF-IDF sentiment classifiers."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from preprocessing import prepare_dataframe

ROOT = Path(__file__).resolve().parents[1]

def train(data_path: str, text_col="text", label_col="sentiment"):
    data = pd.read_csv(data_path)
    data = prepare_dataframe(data, text_col, label_col)
    if data["sentiment"].nunique() < 2:
        raise ValueError("At least two sentiment classes are required.")
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["sentiment"], test_size=0.2,
        random_state=42, stratify=data["sentiment"]
    )
    models = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "linear_svm": LinearSVC(class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced_subsample",
            n_jobs=-1, max_features="sqrt"
        )
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    summary = []
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                      max_df=0.95, sublinear_tf=True,
                                      max_features=100_000)),
            ("classifier", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
         # Save confusion matrix
        labels = sorted(y_test.unique())
        cm = confusion_matrix(y_test, predictions, labels=labels)

        cm_df = pd.DataFrame(
            cm,
            index=[f"actual_{label}" for label in labels],
            columns=[f"predicted_{label}" for label in labels]
        )

        cm_df.to_csv(
            ROOT / "results" / f"{name}_confusion_matrix.csv"
        )
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="weighted", zero_division=0
        )
        summary.append({
            "model": name, "accuracy": accuracy_score(y_test, predictions),
            "precision_weighted": precision, "recall_weighted": recall,
            "f1_weighted": f1
        })
        joblib.dump(pipeline, ROOT / "models" / f"{name}.joblib")
        report = classification_report(y_test, predictions, zero_division=0)
        (ROOT / "results" / f"{name}_report.txt").write_text(report, encoding="utf-8")
        print(f"\n{name}\n{report}")
    metrics = pd.DataFrame(summary).sort_values("f1_weighted", ascending=False)
    metrics.to_csv(ROOT / "results" / "model_comparison.csv", index=False)
    print("\nModel comparison:\n", metrics.to_string(index=False))
    best_name = metrics.iloc[0]["model"]
    (ROOT / "results" / "best_model.txt").write_text(best_name, encoding="utf-8")
    print(f"\nBest model by weighted F1: {best_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "sentiment.csv"))
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="sentiment")
    args = parser.parse_args()
    train(args.data, args.text_col, args.label_col)
