# Implementation notes

## Source-to-demo mapping

The supplied original materials and resume describe a banking churn early-warning workflow. The resume states that the original work used Python, scikit-learn, PyCaret, Oracle SQL, PostgreSQL, and Azure Blob Storage; trained a 100-tree Random Forest; achieved 98.24% accuracy on a 10% hold-out; and assigned High / Moderate / Low / No risk tiers using a 0.70 probability cutoff.

The notebook's manually trained Random Forest uses seven features: `no_credits`, `no_debits`, `avg_trxn_amt`, `total_trans`, `monthly_avg_bal_ngn`, `total_trxn_value`, and `digital_usage_score`.

The deployment script imports private Oracle and PostgreSQL helper modules, loads an external PyCaret model, and uploads predictions to Azure Blob Storage. Those integrations and credentials are intentionally not reproduced in this public demo.

## Changes made for a safe, reproducible portfolio example

- Replaced bank extracts with generated synthetic records.
- Reimplemented the baseline using scikit-learn.
- Fit imputation and scaling inside a pipeline to avoid fitting preprocessing on the full dataset before the train/test split.
- Used the explicit probability of class 1 (churn) for risk tiers.
- Wrote scores to a local CSV rather than connecting to private bank systems.

## Production hardening

- Confirm the exact churn definition, including the day-30 boundary.
- Add time-based validation and probability calibration.
- Set thresholds based on campaign capacity and intervention economics.
- Secure data access and secrets through approved secret management.
- Track outreach, response, reactivation, and retention outcomes.
- Monitor data quality, drift, model performance, fairness, and access.
