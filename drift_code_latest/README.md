# Credit Card Spending Behaviour Drift Detection (Time Series Project)

Detects subtle changes in a cardholder's **spending velocity** (transactions/day) and **transaction intervals** (gap between purchases) using classical time-series methods.

## Method
1. Build per-user daily series: transaction count and (log) mean inter-transaction gap.
2. Remove weekday seasonality; standardize using the **baseline window only** (first 90 days, no look-ahead).
3. Three detectors:
   - **Moving average** - z-score of a 7-day rolling mean.
   - **Exponential smoothing** - EWMA control chart (alpha = 0.2).
   - **ARIMA residual** - ARIMA(1,0,1) fit on baseline, frozen, then one-step-ahead residuals on the full series; flag when the rescaled 7-day mean residual exceeds a threshold on 2 consecutive days.
4. A user is alerted if velocity OR interval series drifts.

## Run
```
pip install -r requirements.txt
python generate_data.py        # synthetic transactions + drift labels
python evaluate.py             # benchmark all detectors
streamlit run app.py           # interactive dashboard
```
Thresholds were tuned on a separate validation set (`python generate_data.py val`), then evaluated on a different seed.

## Results (200 users, 67 with injected drift: burst / ramp / drop)
| Detector | Precision | Recall | F1 | Median delay (days) | False-alarm rate |
|---|---|---|---|---|---|
| Exp. smoothing (EWMA) | 0.92 | 0.91 | 0.92 | 5 | 3.8% |
| Moving average | 0.98 | 0.84 | 0.90 | 6 | 0.8% |
| ARIMA residual | 0.90 | 0.84 | 0.87 | 6.5 | 4.5% |

## Honest notes (good for viva/interviews)
- Data is **synthetic** because real card data is private; swap in the Kaggle "Credit Card Transactions" or IEEE-CIS data by producing `user_id, timestamp, amount` columns.
- On this simple level-shift drift, EWMA matches or beats ARIMA; ARIMA's advantage appears with autocorrelated/seasonal real data.
- Possible extensions: CUSUM, Holt-Winters, SARIMA, Isolation Forest on drift features, amount/merchant-category series.
