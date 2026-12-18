import numpy as np
import pandas as pd

from src.config import DATA_PATH, RANDOM_STATE
from src.label import add_churn_label


def generate_synthetic_customers(n_rows: int = 3000, random_state: int = RANDOM_STATE):
    """Create fictional customer activity data for a reproducible demonstration."""
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 2200, n_rows)
    is_new = (tenure <= 30).astype(int)
    history = rng.binomial(1, np.clip(0.25 + tenure / 3000, 0.25, 0.92))
    deposit = rng.binomial(1, 0.18, n_rows)

    recent_days = rng.integers(0, 30, n_rows)
    inactive_days = rng.integers(31, 181, n_rows)
    days_since_last = np.where(
        history == 1,
        np.where(rng.random(n_rows) < 0.62, recent_days, inactive_days),
        rng.integers(0, 181, n_rows),
    )

    total_trans = np.where(
        history == 1,
        np.maximum(1, rng.poisson(np.maximum(1, 18 - days_since_last / 12))),
        0,
    )
    no_credits = np.where(history == 1, rng.poisson(7, n_rows), 0)
    no_debits = np.where(history == 1, rng.poisson(11, n_rows), 0)
    activity = np.clip(1 - days_since_last / 220, 0.08, 1.0)
    avg_amt = np.where(history == 1, rng.lognormal(9.0, 0.75, n_rows) * activity, 0)
    total_value = total_trans * avg_amt
    avg_balance = rng.lognormal(10.0, 1.0, n_rows) * np.where(deposit == 1, 1.8, activity)

    channel_p = np.clip(0.72 * activity, 0.03, 0.72)
    ussd = rng.binomial(1, channel_p, n_rows)
    app = rng.binomial(1, channel_p * 0.9, n_rows)
    card = rng.binomial(1, channel_p, n_rows)

    data = pd.DataFrame({
        "customer_id": [f"SYN-{i:05d}" for i in range(1, n_rows + 1)],
        "is_new_customer": is_new,
        "has_deposit": deposit,
        "has_trans_history": history,
        "days_since_last_tr": days_since_last,
        "days_acquired_for": tenure,
        "no_credits": no_credits,
        "no_debits": no_debits,
        "total_trans": total_trans,
        "avg_trxn_amt": avg_amt.round(2),
        "monthly_avg_bal_ngn": avg_balance.round(2),
        "total_trxn_value": total_value.round(2),
        "ussd_trans": ussd,
        "altbank_trans": app,
        "card_count": card,
        "digital_usage_score": ussd + app + card,
    })
    return add_churn_label(data)


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_synthetic_customers()
    frame.to_csv(DATA_PATH, index=False)
    print(f"Generated {len(frame):,} synthetic rows at {DATA_PATH}")
