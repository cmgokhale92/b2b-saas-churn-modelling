import numpy as np
import pandas as pd

np.random.seed(42)

def generate_infringement_saas_churn_data(n=8000):
    # --- Categorical features ---
    contract_types = ["Trademark_Product", "Trademark_Name", "Copyright_Image", "Multi_Type"]
    contract_type = np.random.choice(
        contract_types, size=n, p=[0.3, 0.25, 0.25, 0.2]
    )

    volume_trend_3m = np.random.choice(
        ["Increasing", "Stable", "Decreasing"], size=n, p=[0.35, 0.4, 0.25]
    )

    # --- Numeric features ---
    monthly_revenue = np.random.lognormal(mean=8, sigma=0.6, size=n).clip(500, 50000)

    total_incoming_volume = np.random.poisson(lam=800, size=n).clip(50, None)

    customer_filtered_volume = (
        total_incoming_volume * np.random.uniform(0.3, 0.7, size=n)
    ).astype(int)

    enforcement_conversion_rate = np.clip(
        np.random.normal(loc=0.6, scale=0.15, size=n), 0.05, 0.95
    )

    enforcement_volume = (
        customer_filtered_volume * enforcement_conversion_rate
    ).astype(int)

    customer_action_rate = np.clip(
        np.random.normal(loc=0.75, scale=0.15, size=n), 0.1, 1.0
    )

    channels_covered = np.random.randint(1, 6, size=n)
    regions_monitored = np.random.randint(1, 10, size=n)

    monthly_login_count = np.random.poisson(lam=6, size=n)
    avg_session_duration_minutes = np.clip(
        np.random.normal(loc=18, scale=6, size=n), 3, 60
    )

    days_since_last_login = np.random.exponential(scale=12, size=n).clip(0, 90)

    # --- Encode churn logic ---
    churn_score = (
        0.35 * (1 - enforcement_conversion_rate) +
        0.2 * (days_since_last_login / 90) +
        0.15 * (monthly_login_count < 2).astype(int) +
        0.15 * (volume_trend_3m == "Decreasing").astype(int) +
        0.1 * (contract_type != "Multi_Type").astype(int) -
        0.15 * (monthly_revenue > 15000).astype(int)
    )

    churn_probability = np.clip(churn_score, 0, 1)
    churned = np.random.binomial(1, churn_probability)

    df = pd.DataFrame({
        "contract_type": contract_type,
        "monthly_revenue": monthly_revenue.round(2),
        "total_incoming_volume": total_incoming_volume,
        "customer_filtered_volume": customer_filtered_volume,
        "enforcement_volume": enforcement_volume,
        "enforcement_conversion_rate": enforcement_conversion_rate.round(3),
        "customer_action_rate": customer_action_rate.round(3),
        "channels_covered": channels_covered,
        "regions_monitored": regions_monitored,
        "monthly_login_count": monthly_login_count,
        "avg_session_duration_minutes": avg_session_duration_minutes.round(1),
        "days_since_last_login": days_since_last_login.astype(int),
        "volume_trend_3m": volume_trend_3m,
        "churned": churned
    })

    return df

# Generate dataset
df = generate_infringement_saas_churn_data()
print(df.head())
print("\nChurn rate:", df["churned"].mean())
