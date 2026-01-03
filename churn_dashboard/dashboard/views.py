import pandas as pd
from django.shortcuts import render
import numpy as np

def dashboard(request):
    df = pd.read_csv("ui_data.csv")

    summary = {
        "total_accounts": len(df),
        "high_risk_pct": round((df["risk_bucket"] == "High").mean() * 100, 1),
        "avg_risk": round(df["churn_risk"].mean() * 100, 1)
    }

    accounts = df.to_dict(orient="records")

    return render(
        request,
        "dashboard.html",
        {"summary": summary, "accounts": accounts}
    )
    
def account_analysis(request):
    df = pd.read_csv("ui_data.csv")
    
    df["account_id"] = [f"ACC-{10000 + i}" for i in range(len(df))]
    df["monthly_revenue"] = np.expm1(df["log_monthly_revenue"]).round(0).astype(int)

    account_id = request.GET.get("account_id", df.iloc[0]["account_id"])
    row = df[df["account_id"] == account_id].iloc[0]

    # Simple SHAP-style explanation (Iteration 1)
    drivers = []

    if row["enforcement_conversion_rate"] < 0.4:
        drivers.append(("Low enforcement conversion", "up"))
    if row["days_since_last_login"] > 30:
        drivers.append(("High inactivity", "up"))
    if row["volume_trend_3m"] == -1:
        drivers.append(("Declining infringement volume", "up"))
    if row["monthly_revenue"] > 15000:
        drivers.append(("High revenue account", "down"))
        
    EXCLUDE_FIELDS = {
        "churn_risk",
        "churn_risk_pct",
        "risk_bucket"
    }

    def prettify(key):
        return key.replace("_", " ").title()

    snapshot = {
        prettify(k): v
        for k, v in row.to_dict().items()
        if k not in EXCLUDE_FIELDS
    }

    context = {
        "accounts": df["account_id"].tolist(),
        "selected": account_id,
        "risk_pct": int(row["churn_risk"] * 100),
        "risk_bucket": row["risk_bucket"],
        "drivers": drivers,
        "snapshot": snapshot
    }

    return render(request, "account_analysis.html", context)