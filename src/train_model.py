import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACT_DIR, DATA_PATH, FEATURES, MODEL_PATH, RANDOM_STATE, TARGET, TEST_SIZE


def train_and_evaluate(data_path=DATA_PATH):
    data = pd.read_csv(data_path)
    missing = sorted(set(FEATURES + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X, y = data[FEATURES], data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Fit preprocessing inside the pipeline, using training data only.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE,
            class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1
        )),
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    churn_idx = list(model.classes_).index(1)
    churn_probability = model.predict_proba(X_test)[:, churn_idx]

    metrics = {
        "dataset": "synthetic_customers.csv",
        "rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predicted)),
        "roc_auc": float(roc_auc_score(y_test, churn_probability)),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        "classification_report": classification_report(
            y_test, predicted, output_dict=True, zero_division=0
        ),
        "note": "Synthetic demonstration metrics; not original bank model results.",
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    importance = model.named_steps["classifier"].feature_importances_
    pd.DataFrame({"feature": FEATURES, "importance": importance}).sort_values(
        "importance", ascending=False
    ).to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)
    print(json.dumps({
        "accuracy": round(metrics["accuracy"], 4),
        "roc_auc": round(metrics["roc_auc"], 4),
        "confusion_matrix": metrics["confusion_matrix"],
    }, indent=2))
    return model, metrics


if __name__ == "__main__":
    train_and_evaluate()
