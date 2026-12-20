"""Evaluate all detectors against the injected drift labels."""
import numpy as np
import pandas as pd
from drift import run_user, first_flag, DETECTORS, TRAIN_DAYS
from generate_data import N_DAYS

def main():
    tx = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    users = pd.read_csv("data/users.csv")
    start = pd.Timestamp("2026-01-05")
    groups = dict(tuple(tx.groupby("user_id")))
    rows = []
    for _, u in users.iterrows():
        res = run_user(groups[u.user_id], N_DAYS, start)
        for name in DETECTORS:
            ff = first_flag(res[("any", name)])
            rows.append(dict(user_id=u.user_id, detector=name, drift_type=u.drift_type,
                             drift_day=u.drift_day, first_flag=ff))
    df = pd.DataFrame(rows)
    out = []
    for name, g in df.groupby("detector"):
        drifting = g[g.drift_day >= 0]
        clean = g[g.drift_day < 0]
        # true positive: first flag on/after drift start (allow no early credit)
        tp = drifting[(drifting.first_flag.notna()) & (drifting.first_flag >= drifting.drift_day)]
        early_fp = drifting[(drifting.first_flag.notna()) & (drifting.first_flag < drifting.drift_day)]
        fp = len(clean[clean.first_flag.notna()]) + len(early_fp)
        fn = len(drifting) - len(tp)
        prec = len(tp) / max(1, len(tp) + fp)
        rec = len(tp) / max(1, len(drifting))
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        delay = (tp.first_flag - tp.drift_day).median()
        out.append(dict(detector=name, precision=round(prec, 3), recall=round(rec, 3),
                        f1=round(f1, 3), median_delay_days=delay, false_alarm_users=fp,
                        false_alarm_rate=round(fp / max(1, len(clean)), 3)))
    summary = pd.DataFrame(out).sort_values("f1", ascending=False)
    print(summary.to_string(index=False))
    summary.to_csv("data/results_summary.csv", index=False)
    df.to_csv("data/results_per_user.csv", index=False)

if __name__ == "__main__":
    main()
