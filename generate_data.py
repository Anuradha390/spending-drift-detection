"""Generate synthetic credit-card transactions with injected behaviour drift.

Each user has a baseline daily transaction rate with a weekday pattern.
~35% of users drift at a random day (labelled in users.csv):
  - 'burst'   : sudden jump in transaction velocity (card-testing / takeover)
  - 'ramp'    : gradual increase in velocity
  - 'drop'    : sudden fall in velocity (card abandoned / switched)
Drifted users also get shorter gaps between transactions and higher amounts.
"""
import numpy as np
import os
import pandas as pd

N_USERS, N_DAYS, SEED = 200, 180, 42
WEEKDAY = np.array([0.9, 0.9, 0.95, 1.0, 1.25, 1.35, 1.1])  # Mon..Sun


def make_user(uid, rng, start):
    base = rng.uniform(1.5, 6.0)
    drift_type, drift_day, mult = "none", -1, 1.0
    if rng.random() < 0.35:
        drift_type = rng.choice(["burst", "ramp", "drop"], p=[0.5, 0.3, 0.2])
        drift_day = int(rng.integers(95, 150))
        mult = rng.uniform(2.0, 3.2) if drift_type != "drop" else rng.uniform(0.2, 0.4)
    rows = []
    for d in range(N_DAYS):
        day = start + pd.Timedelta(days=d)
        rate = base * WEEKDAY[day.dayofweek]
        amt_mu = 3.6  # lognormal mean of amount
        if drift_type != "none" and d >= drift_day:
            if drift_type == "ramp":
                frac = min(1.0, (d - drift_day) / 14)
                rate *= 1 + (mult - 1) * frac
                amt_mu += 0.5 * frac
            else:
                rate *= mult
                amt_mu += 0.5 if drift_type == "burst" else 0
        n = rng.poisson(rate)
        # waking-hours timestamps (bursty users keep clustering tighter)
        hours = np.sort(rng.uniform(7, 23, n))
        for h in hours:
            ts = day + pd.Timedelta(hours=float(h))
            rows.append((uid, ts, float(rng.lognormal(amt_mu, 0.7))))
    return rows, dict(user_id=uid, base_rate=base, drift_type=drift_type,
                      drift_day=drift_day, drift_mult=mult)


def main(seed=SEED, prefix=""):
    os.makedirs("data", exist_ok=True)
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-05")  # a Monday
    tx, meta = [], []
    for u in range(N_USERS):
        r, m = make_user(u, rng, start)
        tx += r
        meta.append(m)
    pd.DataFrame(tx, columns=["user_id", "timestamp", "amount"]).to_csv(f"data/{prefix}transactions.csv", index=False)
    pd.DataFrame(meta).to_csv(f"data/{prefix}users.csv", index=False)
    print(f"{len(tx):,} transactions, {N_USERS} users, {sum(m['drift_type']!='none' for m in meta)} drifting")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "val":   # separate validation set for threshold tuning
        main(seed=7, prefix="val_")
    else:
        main()
