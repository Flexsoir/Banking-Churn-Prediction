from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_customers.csv"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.10

# The 0.70 high-risk cutoff reflects the original project resume.
# The other bands are illustrative and should be tuned with business owners.
RISK_THRESHOLDS = {"high": 0.70, "moderate": 0.40, "low": 0.20}

FEATURES = [
    "no_credits",
    "no_debits",
    "avg_trxn_amt",
    "total_trans",
    "monthly_avg_bal_ngn",
    "total_trxn_value",
    "digital_usage_score",
]
TARGET = "churn_status"
