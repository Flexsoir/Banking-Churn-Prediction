import pandas as pd

from src.label import derive_churn_label
from src.score_customers import risk_tier


def make_row(**updates):
    values = {
        "is_new_customer": 0, "has_deposit": 0, "has_trans_history": 1,
        "days_since_last_tr": 10, "days_acquired_for": 300,
    }
    values.update(updates)
    return pd.Series(values)


def test_new_customer_is_active():
    assert derive_churn_label(make_row(is_new_customer=1, days_since_last_tr=90)) == 0


def test_deposit_customer_is_active():
    assert derive_churn_label(make_row(has_deposit=1, days_since_last_tr=90)) == 0


def test_recent_activity_is_active():
    assert derive_churn_label(make_row(days_since_last_tr=29)) == 0


def test_more_than_thirty_days_is_churned():
    assert derive_churn_label(make_row(days_since_last_tr=31)) == 1


def test_day_thirty_preserves_original_fallthrough():
    assert derive_churn_label(make_row(days_since_last_tr=30)) == 0


def test_no_history_and_tenure_over_thirty_days_is_churned():
    assert derive_churn_label(make_row(has_trans_history=0, days_acquired_for=31)) == 1


def test_probability_tiers():
    assert risk_tier(0.75)[0] == "High"
    assert risk_tier(0.55)[0] == "Moderate"
    assert risk_tier(0.25)[0] == "Low"
    assert risk_tier(0.10)[0] == "Very Low"
