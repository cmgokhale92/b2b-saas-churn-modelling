# Churn Risk Intelligence – B2B SaaS (Brand Protection)

An end-to-end machine learning prototype that predicts **brand churn risk** for a B2B SaaS platform. As an example I have chosen a company from **online fraud detection** industry.

The project demonstrates how last-month platform usage, value creation outcomes, and engagement trends can be translated into **actionable churn insights** for Customer Success and business teams.

---

## 📸 App Preview

> Below is a live snapshot of the current UI built on top of the trained churn model. The UI processes a sample of 50 accounts using their historical data and predicts the risk of churn - eventually displaying it in the below format.

![Churn Dashboard Preview](screenshots/dashboard.png)

*(Screenshot taken from the local Django app)*

---

## 🧠 Problem Statement

B2B SaaS businesses operating in online fraud industry (or any industry where B2B SaaS operates at scale) face a unique churn challenge:

- There are **no end-users or seats**, only accounts
- Value is realized through **scraping volume from web → review → legally flagging the fraud**
- Churn is driven more by **perceived effectiveness and engagement** than price alone

Even a small number of high-value brands churning can have a **material impact on revenue and reputation**.

This project builds an early warning system to identify accounts at risk **before renewal**, enabling proactive intervention.

---

## 📊 Data Snapshot & Target Definition

Each row in the dataset represents a **monthly snapshot of a brand account**.

- All metrics reflect the **most recently completed month**
- Trend indicators summarize behavior over the **previous 3 months**
- The target variable (`churned`) indicates whether the account **churned in the subsequent billing cycle**

This mirrors how churn prediction models are used operationally in real SaaS environments.

---

## 🔍 Feature Signals (High Level)

The model learns from a combination of:

- **Value creation outcomes** (volume, conversion, customer actions)
- **Engagement signals** (logins, session duration, inactivity)
- **Coverage breadth** (channels and regions monitored)
- **Commercial context** (contract type, revenue)
- **Trend indicators** (increasing / stable / decreasing value signals)

Synthetic data is generated to closely reflect real-world distributions and relationships seen in brand protection SaaS platforms.

---

## 🤖 Modeling Approach

- **Model:** Logistic Regression (intentionally chosen for interpretability)
- **Output:** Churn probability (0–100%)
- **Splits:** Train / Validation / Test
- **Metric:** ROC-AUC (appropriate for imbalanced churn problems)

The model is designed to prioritize **explainability and business usability** over raw complexity.

---

## 🧩 Explainability

Model predictions are supported by **feature-level explanations** (via SHAP-style reasoning), enabling users to understand:

- Why an account is considered high risk
- Which behavioral or enforcement signals are driving that risk
- What can be acted upon operationally

This is critical for trust and adoption in enterprise settings.

---

## 🖥️ User Interface

The Django-based UI presents the model outputs as a **Customer Success–style dashboard**, including:

- Portfolio-level churn overview
- Color-coded risk segmentation
- Account-level churn probabilities
- Clear, plain-English interpretation of what the model is signaling

The UI is intentionally minimal, enterprise-focused, and non-technical.

---

## ▶️ How to Run Locally

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run Django server
python manage.py runserver
