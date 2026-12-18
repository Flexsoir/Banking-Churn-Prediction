import pandas as pd


def derive_churn_label(row: pd.Series) -> int:
    """Apply the original operational inactivity rules: 0=active, 1=churned."""
    if row.get("is_new_customer", 0) > 0:
        return 0
    if row.get("has_deposit", 0) > 0:
        return 0
    if row.get("has_trans_history", 0) == 1 and row.get("days_since_last_tr", 0) <= 29:
        return 0
    if row.get("has_trans_history", 0) == 1 and row.get("days_since_last_tr", 0) > 30:
        return 1
    if row.get("has_trans_history", 0) == 0 and row.get("days_acquired_for", 0) > 30:
        return 1
    return 0


def add_churn_label(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["churn_status"] = result.apply(derive_churn_label, axis=1)
    return result
