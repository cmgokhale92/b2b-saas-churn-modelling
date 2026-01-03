import pandas as pd
from django.shortcuts import render

def dashboard(request):
    df = pd.read_csv("ui_data.csv")
    
    df["churn_risk_pct"] = (df["churn_risk"] * 100).round(0).astype(int)
    
    trend_label_map = {
        1: "Increasing",
        0: "Stable",
        -1: "Decreasing"
    }

    df["volume_trend_label"] = df["volume_trend_3m"].map(trend_label_map)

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