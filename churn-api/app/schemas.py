from pydantic import BaseModel, Field
from typing import Literal


class ChurnPredictionRequest(BaseModel):
    contract_type: Literal[
        "Trademark_Name",
        "Trademark_Product",
        "Copyright_Image",
        "Multi_Type"
    ]

    total_incoming_volume: int = Field(ge=0)
    customer_filtered_volume: int = Field(ge=0)
    enforcement_volume: int = Field(ge=0)

    enforcement_conversion_rate: float = Field(ge=0, le=1)
    customer_action_rate: float = Field(ge=0, le=1)

    channels_covered: int = Field(ge=0)
    regions_monitored: int = Field(ge=0)

    monthly_login_count: int = Field(ge=0)

    avg_session_duration_minutes: float = Field(ge=0)

    days_since_last_login: int = Field(ge=0)

    volume_trend_3m: Literal[-1, 0, 1]
    log_monthly_revenue: float



class ChurnPredictionResponse(BaseModel):
    churn_probability: float
    churn_bucket: Literal["High", "Medium", "Low"]