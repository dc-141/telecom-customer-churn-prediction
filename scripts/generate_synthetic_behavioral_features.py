"""Generate synthetic event-style behavioral features for the churn dataset.

Important: this script intentionally does not read or use the churn target.
The output is a synthetic enrichment table for experimentation only.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def positive_or_zero(values):
    return np.maximum(values, 0)


def main(input_path: Path, output_path: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    base = pd.read_csv(input_path, low_memory=False)

    required = {
        "customer_id", "age", "annual_income", "tenure", "contract",
        "monthlycharges", "totalcharges", "avg_monthly_gb",
        "customer_satisfaction", "num_complaints", "num_service_calls",
        "late_payments", "days_since_last_interaction", "num_services",
    }
    missing = required.difference(base.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    n = len(base)
    tenure = base["tenure"].fillna(base["tenure"].median()).clip(lower=1).to_numpy(float)
    monthly = base["monthlycharges"].fillna(base["monthlycharges"].median()).to_numpy(float)
    total = base["totalcharges"].fillna(base["totalcharges"].median()).to_numpy(float)
    avg_gb = base["avg_monthly_gb"].fillna(base["avg_monthly_gb"].median()).clip(lower=0).to_numpy(float)
    complaints = base["num_complaints"].fillna(0).clip(lower=0).to_numpy(float)
    service_calls = base["num_service_calls"].fillna(0).clip(lower=0).to_numpy(float)
    late_payments = base["late_payments"].fillna(0).clip(lower=0).to_numpy(float)
    recency = base["days_since_last_interaction"].fillna(base["days_since_last_interaction"].median()).clip(lower=0).to_numpy(float)
    satisfaction = base["customer_satisfaction"].fillna(base["customer_satisfaction"].median()).to_numpy(float)
    services = base["num_services"].fillna(0).clip(lower=0).to_numpy(float)

    # Usage snapshots: 7-day usage is a noisy fraction of the monthly baseline;
    # the 30-day value is a separate noisy historical observation.
    usage_30d = positive_or_zero(avg_gb * rng.lognormal(0, 0.12, n))
    usage_7d = positive_or_zero((avg_gb / 30 * 7) * rng.lognormal(0, 0.22, n))
    usage_change_pct = (usage_7d * 30 / 7 / np.maximum(usage_30d, 0.1)) - 1

    historical_monthly = positive_or_zero(total / tenure)
    charge_change_pct = monthly / np.maximum(historical_monthly, 1) - 1
    charge_change_pct = np.clip(charge_change_pct + rng.normal(0, 0.04, n), -0.95, 2.0)

    # Recent service/complaint activity is generated from lifetime intensity.
    call_rate = service_calls / tenure
    calls_recent = rng.poisson(np.maximum(call_rate * 1.0, 0.02)).astype(int)
    calls_prior = rng.poisson(np.maximum(call_rate * 3.0, 0.05)).astype(int)
    service_call_trend_pct = (calls_recent - calls_prior / 3) / np.maximum(calls_prior / 3, 1)

    complaint_rate = complaints / tenure
    complaints_recent = rng.poisson(np.maximum(complaint_rate, 0.01)).astype(int)
    complaint_recency = np.where(
        complaints > 0,
        rng.integers(1, 366, n),
        -1,
    )
    unresolved_probability = np.clip(
        0.08 + 0.12 * complaints + 0.04 * (satisfaction <= 5) + 0.03 * calls_recent,
        0,
        0.95,
    )
    unresolved_complaint = (rng.random(n) < unresolved_probability).astype(int)

    # Interaction recency is related to the supplied interaction recency, with
    # realistic measurement noise and a small range of recent activity.
    days_since_login = np.rint(positive_or_zero(recency + rng.normal(0, 8, n))).astype(int)
    interactions_recent = rng.poisson(np.maximum(0.5 + calls_recent + complaints_recent, 0.1)).astype(int)
    interactions_prior = rng.poisson(np.maximum(1.5 + calls_prior, 0.1)).astype(int)
    interaction_trend_pct = (interactions_recent - interactions_prior / 3) / np.maximum(interactions_prior / 3, 1)

    contract_months = base["contract"].map({"month_to_month": 1, "one_year": 12, "two_year": 24}).fillna(1).to_numpy(float)
    months_to_renewal = np.where(
        base["contract"].eq("month_to_month").to_numpy(),
        rng.integers(0, 46, n),
        positive_or_zero(contract_months - np.mod(tenure, contract_months)) * 30 + rng.normal(0, 10, n),
    )
    months_to_renewal = np.rint(positive_or_zero(months_to_renewal)).astype(int)

    payment_failures = rng.poisson(np.maximum(late_payments * 0.7, 0.03)).clip(0, 6).astype(int)
    downgrade_probability = np.clip(0.04 + 0.03 * (services <= 2) + 0.02 * (satisfaction <= 5), 0, 0.35)
    upgrade_probability = np.clip(0.05 + 0.02 * (services <= 2) + 0.01 * (monthly < np.nanmedian(monthly)), 0, 0.30)
    downgrade = (rng.random(n) < downgrade_probability).astype(int)
    upgrade = ((rng.random(n) < upgrade_probability) & (downgrade == 0)).astype(int)

    annual_income = base["annual_income"].fillna(base["annual_income"].median()).clip(lower=0).to_numpy(float)
    retention_factor = np.clip(0.55 + 0.03 * satisfaction - 0.04 * payment_failures, 0.25, 1.2)
    estimated_clv = positive_or_zero(monthly * 12 * (12 + tenure) * retention_factor * rng.lognormal(0, 0.08, n))
    estimated_clv += annual_income * 0.02

    enriched = pd.DataFrame({
        "customer_id": base["customer_id"],
        "usage_7d_gb": np.round(usage_7d, 2),
        "usage_30d_gb": np.round(usage_30d, 2),
        "usage_change_pct": np.round(usage_change_pct, 4),
        "charge_change_pct": np.round(charge_change_pct, 4),
        "service_calls_recent_30d": calls_recent,
        "service_calls_prior_90d": calls_prior,
        "service_call_trend_pct": np.round(service_call_trend_pct, 4),
        "complaints_recent_30d": complaints_recent,
        "days_since_last_complaint": complaint_recency,
        "unresolved_complaint_flag": unresolved_complaint,
        "days_since_last_login": days_since_login,
        "days_to_contract_renewal": months_to_renewal,
        "payment_failures_90d": payment_failures,
        "service_downgrade_flag": downgrade,
        "service_upgrade_flag": upgrade,
        "estimated_customer_lifetime_value": np.round(estimated_clv, 2),
        "interactions_recent_30d": interactions_recent,
        "interactions_prior_90d": interactions_prior,
        "interaction_frequency_trend_pct": np.round(interaction_trend_pct, 4),
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False)
    print(f"Wrote {len(enriched):,} rows and {enriched.shape[1]} columns to {output_path}")
    print("Target column used: none")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.input, args.output, args.seed)
