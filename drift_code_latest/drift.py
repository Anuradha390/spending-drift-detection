"""Drift detection on per-user transaction series.

Pipeline per user:
  1. Build daily series: transaction count (velocity) and mean gap in hours (interval).
  2. Remove weekday seasonality using factors learned on the baseline window only.
  3. Detectors (all calibrated on the baseline window, so no look-ahead):
       - Moving average : rolling-mean z-score
       - Exp smoothing  : EWMA control chart (SES-style), time-varying limits
       - ARIMA residual : ARIMA(1,0,1) fit on baseline, one-step-ahead residuals,
                          flagged when the rolling mean of standardized residuals
                          exceeds a threshold for `persist` consecutive days
"""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

TRAIN_DAYS = 90


# ---------- feature building ----------
def daily_series(tx: pd.DataFrame, n_days: int, start: pd.Timestamp) -> pd.DataFrame:
    tx = tx.sort_values("timestamp").copy()
    tx["date"] = tx["timestamp"].dt.normalize()
    tx["gap_h"] = tx["timestamp"].diff().dt.total_seconds() / 3600
    g = tx.groupby("date")
    idx = pd.date_range(start, periods=n_days, freq="D")
    out = pd.DataFrame(index=idx)
    out["count"] = g.size().reindex(idx).fillna(0)
    out["amount"] = g["amount"].sum().reindex(idx).fillna(0)
    # gap between consecutive txns; days with no txn get the max gap (16 waking hrs)
    out["gap_h"] = np.log1p(g["gap_h"].mean().reindex(idx).clip(upper=16).fillna(16))  # log: tames skew
    return out


def deseasonalize(s: pd.Series, train: int) -> pd.Series:
    base = s.iloc[:train]
    factors = base.groupby(base.index.dayofweek).mean() / base.mean()
    f = s.index.dayofweek.map(factors).to_numpy()
    return s / f


def standardize(s: pd.Series, train: int) -> pd.Series:
    mu, sd = s.iloc[:train].mean(), s.iloc[:train].std() + 1e-9
    return (s - mu) / sd


# ---------- detectors: each returns (score, flag) ----------
def moving_average_detector(z, train, window=7, thr=6.0):
    ma = z.rolling(window).mean()
    sd = ma.iloc[window:train].std() + 1e-9
    mu = ma.iloc[window:train].mean()
    score = (ma - mu) / sd
    return score, score.abs() > thr


def ewma_detector(z, train, lam=0.2, L=5.0):
    ew = z.ewm(alpha=lam, adjust=False).mean()
    sd_inf = z.iloc[:train].std() * np.sqrt(lam / (2 - lam))
    score = ew / (sd_inf + 1e-9)
    return score, score.abs() > L


def arima_detector(z, train, order=(1, 0, 1), window=7, thr=5.5, persist=2):
    fit = ARIMA(z.iloc[:train].to_numpy(), order=order).fit()
    full = fit.apply(z.to_numpy())              # fixed params, one-step-ahead
    resid = pd.Series(full.resid, index=z.index)
    sigma = resid.iloc[5:train].std() + 1e-9
    rz = resid / sigma
    # rolling mean of standardized residuals, rescaled so it is ~N(0,1) without drift
    score = rz.rolling(window).mean() * np.sqrt(window)
    flag = (score.abs() > thr).rolling(persist).sum() >= persist
    return score, flag.fillna(False)


DETECTORS = {"Moving average": moving_average_detector,
             "Exp. smoothing (EWMA)": ewma_detector,
             "ARIMA residual": arima_detector}


def global_factors(df, start, n_days, train):
    """Portfolio-wide daily average (per card) of count and amount, normalised to 1.0 on the baseline.
    Dividing each card's series by this removes shared effects (holidays, month-end, weekday mix),
    so an alert means *this card* changed, not that everybody changed."""
    idx = pd.date_range(start, periods=n_days, freq="D")
    day = df["timestamp"].dt.normalize()
    n_cards = df["user_id"].nunique()
    cnt = day.value_counts().reindex(idx).fillna(0) / n_cards
    amt = df.groupby(day)["amount"].sum().reindex(idx).fillna(0) / n_cards
    return {"count": cnt / max(cnt.iloc[:train].mean(), 1e-9), "amount": amt / max(amt.iloc[:train].mean(), 1e-9)}


def run_user(tx_user, n_days, start, train=TRAIN_DAYS, params=None, only=None,
             signals=("count", "gap_h"), global_adj=None):
    params = params or {}
    names = [only] if only else list(DETECTORS)
    ds = daily_series(tx_user, n_days, start)
    res = {"series": ds}
    for col in signals:
        x = ds[col] / global_adj[col] if (global_adj and col in global_adj) else ds[col]
        z = standardize(deseasonalize(x, train), train)
        for name in names:
            fn = DETECTORS[name]
            kw = params.get(name, {})
            score, flag = fn(z, train, **kw)
            res[(col, name)] = (score, flag.astype(bool))
    # combined flag per detector: velocity OR interval drift (post-training only)
    for name in names:
        f = res[(signals[0], name)][1].copy()
        for col in signals[1:]:
            f = f | res[(col, name)][1]
        f.iloc[:train] = False
        res[("any", name)] = f
    return res


def first_flag(flag: pd.Series):
    idx = np.flatnonzero(flag.to_numpy())
    return int(idx[0]) if len(idx) else None
