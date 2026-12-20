"""Compare drift alerts with real fraud labels.
1) In the app: load real_sample.csv, go to 'Alerts & Report', download the report (drift_report.csv).
2) Run:  python check_fraud.py
"""
import pandas as pd

BASE_DAYS = 90   # baseline length used by the app for this dataset
tx = pd.read_csv("real_sample.csv", parse_dates=["timestamp"], dtype={"user_id": str})
rep = pd.read_csv("drift_report.csv", dtype={"user_id": str}, parse_dates=["first_alert"])
fraud = pd.read_csv("fraud_events.csv", dtype={"user_id": str}, parse_dates=["first_fraud"])

cut = tx.timestamp.min().normalize() + pd.Timedelta(days=BASE_DAYS)
alerts = rep[rep.status == "ALERT"].set_index("user_id").first_alert
n_cards = tx.user_id.nunique()
non_fraud = n_cards - len(fraud)
fp = len(set(alerts.index) - set(fraud.user_id))

f = fraud[fraud.first_fraud >= cut].copy()          # only frauds that happen AFTER the baseline can be detected
f["alert"] = f.user_id.map(alerts)
f["hit_7d"] = f.alert.notna() & (f.alert <= f.first_fraud + pd.Timedelta(days=7))

print(f"Cards: {n_cards} ({len(fraud)} with fraud, {non_fraud} without)")
print(f"False-alarm rate on non-fraud cards : {fp / non_fraud:.0%}")
print(f"Fraud cards detectable (fraud after baseline): {len(f)}")
print(f"  got any drift alert                : {f.alert.notna().mean():.0%}")
print(f"  alert by 7 days after first fraud  : {f.hit_7d.mean():.0%}")
lead = (f.first_fraud - f.alert).dt.days.dropna()
if len(lead): print(f"  median lead time (days before fraud): {lead.median():.0f}")
