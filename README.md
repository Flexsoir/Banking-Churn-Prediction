# Banking Customer Churn Prediction & Early-Warning Pipeline

A reproducible portfolio demonstration of a banking churn early-warning workflow: identify customers showing signs of inactivity, prioritise them by churn risk, and support targeted engagement intended to restore activity.

## Business objective

The goal is not simply to classify customers as churned (high-risk/warning-risk) or active (stable). It is to identify customers whose activity is declining or has stopped, so the bank can prioritise appropriate retention and reactivation actions.

## Workflow

1. Generate or load approved customer activity data.
2. Derive the operational churn label using transaction recency, customer tenure, new-customer status, and deposit status.
3. Prepare behavioural features covering transactions, balances, and digital-channel usage.
4. Train and evaluate a Random Forest classifier (Use classifier of your choice).
5. Score customers using the probability of the churn class.
6. Assign High, Moderate, Low, or Very Low risk tiers with recommended engagement actions.

## Churn definition from the original project

The original implementation derived a label because a ready-made churn outcome was not available:

- New customers (`is_new_customer > 0`) are labelled active.
- Customers with deposits (`has_deposit > 0`) are labelled active.
- Customers with transaction history and `days_since_last_tr <= 29` are labelled active.
- Customers with transaction history and `days_since_last_tr > 30` are labelled churned.
- Customers without transaction history and `days_acquired_for > 30` are labelled churned.
- Remaining records default to active.

**Boundary detail:** exactly 30 days since the last transaction does not meet the original `> 30` condition and falls through to active. The demo preserves this rule. Confirm the boundary with business owners before production use.

This is an operational inactivity proxy, not proof that a customer has permanently left the bank.

## Model features

The original notebook's manually trained Random Forest used these seven features:

| Feature | Meaning |
|---|---|
| `no_credits` | Number of credit transactions |
| `no_debits` | Number of debit transactions |
| `avg_trxn_amt` | Average transaction amount |
| `total_trans` | Total transaction count |
| `monthly_avg_bal_ngn` | Average monthly balance in NGN |
| `total_trxn_value` | Aggregate transaction value |
| `digital_usage_score` | Number of digital channels used (USSD, mobile app, card), from 0 to 3 |

Also included: Tenure (days with the bank), transaction recency, product usage, deposit status, facilities, restrictions, and channel-specific activity.

## Risk tiers and suggested actions

High-risk threshold was capped at `0.70` after post-EDA. Other bands below are illustrative and configurable in `src/config.py`.

| Churn probability | Tier | Suggested action |
|---|---|---|
| >= 0.70 | High | Prioritise personalised outreach; understand inactivity drivers and recommend relevant ways to transact or use digital channels. |
| >= 0.40 and < 0.70 | Moderate | Add to a monitored engagement queue; send relevant reminders or service education. |
| >= 0.20 and < 0.40 | Low | Use light-touch engagement and monitor for further decline. |
| < 0.20 | Very Low | Maintain the relationship and continue routine monitoring. |

## Interactive exploratory notebook

The notebook at [notebooks/banking_customer_churn_eda_and_modeling.ipynb](notebooks/banking_customer_churn_eda_and_modeling.ipynb) is designed for public review. It includes synthetic data generation, churn-label logic, customer and digital-channel exploration, churn-rate comparisons, a correlation heatmap, Random Forest training, confusion matrix, ROC and precision-recall curves, feature importance, risk-tier scoring, and retention recommendations.

Open it in GitHub to review the code, or launch it in [Google Colab](https://colab.research.google.com/) and run all cells to render the charts. All visualisations and metrics are based on synthetic records.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.generate_data
python -m src.train_model
python -m src.score_customers
pytest -q
```

The workflow creates a synthetic dataset, trains a Random Forest pipeline, reports hold-out metrics, and writes scored customers to `outputs/customer_churn_scores.csv`.

## Evaluation

The training script reports accuracy, churn-class precision/recall/F1, ROC-AUC, and a confusion matrix. For a retention use case, accuracy alone is not sufficient. Monitor recall of churners, precision of the outreach queue, false negatives, campaign capacity, reactivation rate, and incremental retention against a suitable comparison group.

## Original Project outcomes

- A 100-tree Random Forest trained on standardised transaction, balance, and digital-usage features.
- 98.24% accuracy on a 10% hold-out.
- High / Moderate / Low / No churn-risk tiers with a 0.70 probability cutoff.
- Early identification and engagement associated with a reported 40% reduction in churn and 22% month-on-month revenue uplift.


## Deployment

It should be noted that this project was based on real data, and then synthetic data for the purpose of knowledge sharing, and referenced Oracle SQL, PostgreSQL, PyCaret, and Azure Blob Storage. The deployment script imports private helper modules and refers to an externally stored model and Azure configuration. Those dependencies and confidential integrations are intentionally excluded.

## Production considerations

Before operational use:
- Validate the inactivity label and boundary conditions with business owners.
- Use time-based validation as well as random hold-out tests.
- Calibrate probabilities and choose thresholds based on campaign capacity and intervention economics.
- Secure data access and secrets; do not hard-code connection strings.
- Monitor data quality, drift, model performance, fairness, and access.
- Track customer contact, response, reactivation, and retention outcomes.
- Ensure outreach complies with privacy, consent, and customer communication policies.

## Repository structure

```text
data/       synthetic sample data
docs/       business context and implementation notes
src/        data generation, labelling, training, scoring
tests/      unit tests for label and risk-tier rules
```

**Jude Louis** · Data Scientist | Machine Learning & Applied AI · Lagos, Nigeria
