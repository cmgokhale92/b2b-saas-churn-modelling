from django.urls import path
from .views import dashboard, account_analysis

urlpatterns = [
    path("", dashboard, name="dashboard"),
    path("account/", account_analysis, name="account_analysis")
]