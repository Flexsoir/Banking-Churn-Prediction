import pandas as pd
import joblib

from src.config import DATA_PATH, MODEL_PATH, OUTPUT_DIR, FEATURES, RISK_THRESHOLDS


def risk_tier(probability):
    if probability >= RISK_THRESHOLDS["high"]:
        return "High", (
            "Prioritise personalised outreach; understand inactivity drivers and "
            "recommend relevant transaction or digital-channel options."
        )
    if probability >= RISK_THRESHOLDS["moderate"]:
        return "Moderate", (
            "Add to a monitored engagement queue; send relevant reminders or "
            "service education and review subsequent activity."
        )
    if probability >= RISK_THRESHOLDS["low"]:
        return "Low", "Use light-touch engagement and monitor for further activity decline."
    return "Very Low", "Maintain the relationship and continue routine monitoring."


def score_customers(data_path=DATA_PATH, model_path=MODEL_PATH):
    data = pd.read_csv(data_path)
    missing = sorted(set(FEATURES) - set(data.columns))
    if missing:
        raise ValueError(f"Scoring data missing required columns: {missing}")

    model = joblib.load(model_path)
    churn_idx = list(model.classes_).index(1)
    probabilities = model.predict_proba(data[FEATURES])[:, churn_idx]

    result = data.copy()
    result["churn_probability"] = probabilities.round(4)
    tiers = result["churn_probability"].apply(risk_tier)
    result["risk_tier"] = tiers.apply(lambda x: x[0])
    result["recommended_action"] = tiers.apply(lambda x: x[1])
    result["predicted_churn"] = (result["churn_probability"] >= 0.5).astype(int)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "customer_churn_scores.csv"
    result.to_csv(output, index=False)
    print(f"Scored {len(result):,} records -> {output}")
    print(result["risk_tier"].value_counts().to_string())
    return result


if __name__ == "__main__":
    score_customers()
