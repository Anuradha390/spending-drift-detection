"""Spending Drift Detection - web app.   Run:  streamlit run app.py"""
import os
import numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px, streamlit as st
from plotly.subplots import make_subplots
import auth
from drift import run_user, DETECTORS, global_factors

st.set_page_config(page_title="DriftGuard - Spending Drift Detection", page_icon="💳", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.5rem}
div[data-testid="stMetric"]{background:rgba(120,120,160,.10);padding:12px 16px;border-radius:12px}
</style>""", unsafe_allow_html=True)
auth.init()
_v = tuple(int(x) for x in st.__version__.split(".")[:2])
FULL = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}  # works on old and new Streamlit
os.makedirs("data/uploads", exist_ok=True)
DEFAULT_THR = {"Moving average": 8.0, "Exp. smoothing (EWMA)": 8.0, "ARIMA residual": 6.5}
SYNTH_THR = {"Moving average": 6.0, "Exp. smoothing (EWMA)": 5.5, "ARIMA residual": 5.5}   # clean synthetic data needs lower thresholds
SIG_LABEL = {"count": "Velocity (txn count)", "gap_h": "Interval (gap between txns)", "amount": "Spend amount"}
S = st.session_state


# ------------------------------------------------------------------ helpers
def vmark(fig, x, text, color):
    x = x.to_pydatetime()
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper", line=dict(color=color, dash="dot", width=2))
    fig.add_annotation(x=x, y=1.04, xref="x", yref="paper", text=text, showarrow=False, font=dict(color=color))


def clean_df(raw, cmap):
    df = raw.rename(columns={cmap["user_id"]: "user_id", cmap["timestamp"]: "timestamp", cmap["amount"]: "amount"})[["user_id", "timestamp", "amount"]].copy()
    n0 = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["user_id"] = df["user_id"].astype(str)
    df = df.dropna().sort_values("timestamp").reset_index(drop=True)
    return df, n0 - len(df)


def set_dataset(df, name, labels=None):
    S.df, S.labels = df, labels
    df.to_csv(f"data/uploads/{S.user}.csv", index=False)
    auth.log_upload(S.user, name, len(df), df.user_id.nunique())


def params_for(df):
    ts = df["timestamp"]
    start = ts.min().normalize()
    n_days = (ts.max().normalize() - start).days + 1
    train = int(min(90, max(30, n_days // 2)))
    has_time = bool((ts != ts.dt.normalize()).any())
    return start, n_days, train, has_time


def active_signals(has_time):
    sig = [s for s in S.get("sigs", ["count", "gap_h", "amount"]) if s != "gap_h" or has_time]
    return tuple(sig) or ("count",)


def combined_flag(res, det, sigs, train):
    f = res[(sigs[0], det)][1].copy()
    for c in sigs[1:]:
        f = f | res[(c, det)][1]
    f.iloc[:train] = False
    return f


@st.cache_data(show_spinner=False)
def scan(df, det, thr, train, sigs, adj):
    start, n_days, _, _ = params_for(df)
    gf = global_factors(df, start, n_days, train) if adj else None
    key = "L" if det.startswith("Exp") else "thr"
    rows = []
    for uid, g in df.groupby("user_id"):
        if len(g) < 20:
            rows.append(dict(user_id=uid, transactions=len(g), status="Insufficient data"))
            continue
        try:
            res = run_user(g, n_days, start, train, {det: {key: thr}}, only=det, signals=sigs, global_adj=gf)
            f = combined_flag(res, det, sigs, train)
            ds = res["series"]
            sc = max(res[(c, det)][0].iloc[train:].abs().max() for c in sigs)
            trig = ", ".join(SIG_LABEL[c].split(" (")[0] for c in sigs if res[(c, det)][1].iloc[train:].any())
            vel = ds["count"].iloc[-14:].mean() / max(ds["count"].iloc[:train].mean(), 1e-9) - 1
            idx = np.flatnonzero(f.to_numpy())
            rows.append(dict(user_id=uid, transactions=len(g),
                             status="ALERT" if len(idx) else "Normal", triggered_by=trig if len(idx) else "",
                             first_alert=ds.index[idx[0]].date() if len(idx) else None,
                             peak_score=round(float(sc), 1), velocity_change_pct=round(vel * 100, 1),
                             severity=("High" if abs(vel) >= 1 else "Medium" if abs(vel) >= .5 else "Low") if len(idx) else "-"))
        except Exception:
            rows.append(dict(user_id=uid, transactions=len(g), status="Insufficient data"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ login
def login_page():
    st.title("💳 DriftGuard")
    st.caption("Credit card fraud & spending-behaviour drift detection (time-series analysis)")
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        t1, t2 = st.tabs(["Login", "Register"])
        with t1:
            with st.form("login"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                if st.form_submit_button("Log in", **FULL):
                    if auth.login(u, p):
                        S.user = u
                        path = f"data/uploads/{u}.csv"
                        if os.path.exists(path):
                            S.df = pd.read_csv(path, parse_dates=["timestamp"], dtype={"user_id": str}); S.labels = None
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
            st.info("Demo account:  **demo / demo123**")
        with t2:
            with st.form("reg"):
                u = st.text_input("Choose a username")
                p = st.text_input("Choose a password", type="password")
                if st.form_submit_button("Create account", **FULL):
                    ok, msg = auth.register(u, p)
                    (st.success if ok else st.error)(msg)


# ------------------------------------------------------------------ pages
def need_data():
    if "df" not in S:
        st.warning("No dataset yet. Go to **Upload & Check Data** and upload a CSV or load the sample dataset.")
        st.stop()
    return S.df


def page_upload():
    st.header("Upload & Check Data")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Upload your transactions (CSV)")
        up = st.file_uploader("CSV with columns: user_id, timestamp, amount", type="csv")
        if up is not None:
            raw = pd.read_csv(up)
            guess = lambda names: next((c for c in raw.columns if c.lower().strip() in names), raw.columns[0])
            st.caption("Map your columns (auto-detected, change if wrong):")
            m1, m2, m3 = st.columns(3)
            cmap = {"user_id": m1.selectbox("User / card ID", raw.columns, list(raw.columns).index(guess(["user_id", "user", "card", "card_id", "customer_id", "cc_num"]))),
                    "timestamp": m2.selectbox("Date-time", raw.columns, list(raw.columns).index(guess(["timestamp", "date", "datetime", "trans_date_trans_time", "time"]))),
                    "amount": m3.selectbox("Amount", raw.columns, list(raw.columns).index(guess(["amount", "amt", "value"])))}
            if st.button("Validate & analyse", type="primary"):
                df, dropped = clean_df(raw, cmap)
                if len(df) == 0:
                    st.error("No valid rows after parsing dates and amounts."); st.stop()
                n_days = (df.timestamp.max().normalize() - df.timestamp.min().normalize()).days + 1
                if n_days < 60:
                    st.error(f"Need at least 60 days of history (found {n_days})."); st.stop()
                set_dataset(df, up.name)
                st.success(f"Loaded {len(df):,} transactions, {df.user_id.nunique()} users, {n_days} days. Dropped {dropped} invalid rows.")
        st.download_button("Download CSV template", "user_id,timestamp,amount\n101,2026-01-05 10:30:00,45.20\n101,2026-01-05 18:10:00,12.99\n",
                           "template.csv", "text/csv")
    with c2:
        st.subheader("Or use the sample dataset")
        st.caption("200 synthetic users, 180 days, with injected drift.")
        if st.button("Load sample dataset"):
            if not os.path.exists("data/transactions.csv"):
                import generate_data; generate_data.main()
            df = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"], dtype={"user_id": str})
            u = pd.read_csv("data/users.csv", dtype={"user_id": str})
            labels = {r.user_id: (r.drift_type, int(r.drift_day)) for r in u.itertuples()}
            set_dataset(df, "sample_dataset"); S.labels = labels
            st.success("Sample dataset loaded.")
    if "df" in S:
        st.divider()
        st.subheader("Add a single transaction manually")
        with st.form("manual"):
            a, b, c, d = st.columns(4)
            uid = a.text_input("User / card ID"); dt = b.date_input("Date"); tm = c.time_input("Time"); amt = d.number_input("Amount", min_value=0.0, step=1.0)
            if st.form_submit_button("Add transaction"):
                row = pd.DataFrame([{"user_id": str(uid), "timestamp": pd.Timestamp.combine(dt, tm), "amount": amt}])
                set_dataset(pd.concat([S.df, row]).sort_values("timestamp").reset_index(drop=True), "manual entry")
                st.success("Added. Dashboard and alerts now include it.")
        st.subheader("Current dataset preview")
        st.dataframe(S.df.tail(100), **FULL, hide_index=True)
    h = auth.history(S.user)
    if len(h):
        st.subheader("Your upload history"); st.dataframe(h, hide_index=True, **FULL)


def page_dashboard(det, thr):
    st.header("Dashboard")
    df = need_data(); start, n_days, train, has_time = params_for(df)
    with st.spinner("Scanning all users..."):
        r = scan(df, det, thr, train, active_signals(has_time), ADJ)
    alerts = r[r.status == "ALERT"]
    k = st.columns(5)
    k[0].metric("Users", df.user_id.nunique()); k[1].metric("Transactions", f"{len(df):,}")
    k[2].metric("Days of data", n_days); k[3].metric("Users with drift alert", len(alerts))
    k[4].metric("Alert rate", f"{100*len(alerts)/max(1,(r.status!='Insufficient data').sum()):.1f}%")
    if not has_time:
        st.info("Your data has dates but no time of day, so only transaction-velocity drift is checked (interval drift needs timestamps).")
    a, b = st.columns(2)
    daily = df.set_index("timestamp").resample("D").size()
    f1 = go.Figure([go.Scatter(x=daily.index, y=daily, name="daily", opacity=.4), go.Scatter(x=daily.index, y=daily.rolling(7).mean(), name="7-day avg")])
    f1.update_layout(title="All transactions per day", height=340); a.plotly_chart(f1, **FULL)
    ok = r[r.status.isin(["ALERT", "Normal"])]
    f2 = px.histogram(ok, x="velocity_change_pct", color="status", nbins=30, title="Velocity change: last 14 days vs baseline (%)", height=340)
    b.plotly_chart(f2, **FULL)
    st.subheader("Top alerts")
    if len(alerts):
        st.dataframe(alerts.sort_values("peak_score", ascending=False).head(10), **FULL, hide_index=True)
    else:
        st.success("No drift alerts at the current threshold.")


def page_analysis(det, thr):
    st.header("User Drift Analysis")
    df = need_data(); start, n_days, train, has_time = params_for(df)
    users = sorted(df.user_id.unique(), key=lambda x: (len(x), x))
    c1, c2 = st.columns([1, 2])
    uid = c1.selectbox("User / card", users)
    sigs = active_signals(has_time)
    series = c2.radio("Series", sigs, horizontal=True, format_func=lambda x: SIG_LABEL[x])
    g = df[df.user_id == uid]
    if len(g) < 20:
        st.warning("This user has fewer than 20 transactions - not enough to model."); return
    key = "L" if det.startswith("Exp") else "thr"
    try:
        gf = global_factors(df, start, n_days, train) if ADJ else None
        res = run_user(g, n_days, start, train, {det: {key: thr}}, only=det, signals=sigs, global_adj=gf)
    except Exception as e:
        st.error(f"Could not fit model for this user: {e}"); return
    ds = res["series"].copy(); score, flag = res[(series, det)]; flag = flag.copy(); flag.iloc[:train] = False
    ds["ma7"] = ds[series].rolling(7).mean(); ds["ses"] = ds[series].ewm(alpha=0.2, adjust=False).mean()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.65, .35], subplot_titles=("Series with smoothing", f"{det} score"))
    fig.add_trace(go.Scatter(x=ds.index, y=ds[series], name="daily", opacity=.35), 1, 1)
    fig.add_trace(go.Scatter(x=ds.index, y=ds["ma7"], name="7-day moving avg"), 1, 1)
    fig.add_trace(go.Scatter(x=ds.index, y=ds["ses"], name="exp. smoothing (alpha=0.2)"), 1, 1)
    fl = ds[flag]
    fig.add_trace(go.Scatter(x=fl.index, y=fl[series], mode="markers", name="flagged", marker=dict(color="red", size=7)), 1, 1)
    fig.add_trace(go.Scatter(x=score.index, y=score, name="score", line=dict(color="gray")), 2, 1)
    vmark(fig, ds.index[train], "end of baseline", "gray")
    lab = (S.get("labels") or {}).get(uid)
    if lab and lab[1] >= 0:
        vmark(fig, ds.index[lab[1]], f"true drift ({lab[0]})", "green")
    fig.update_layout(height=620, legend=dict(orientation="h")); st.plotly_chart(fig, **FULL)
    idx = np.flatnonzero(combined_flag(res, det, sigs, train).to_numpy())
    vel = ds["count"].iloc[-14:].mean() / max(ds["count"].iloc[:train].mean(), 1e-9) - 1
    m = st.columns(4)
    m[0].metric("Status", "🚨 DRIFT" if len(idx) else "✅ Normal")
    m[1].metric("First alert", str(ds.index[idx[0]].date()) if len(idx) else "-")
    m[2].metric("Velocity vs baseline", f"{vel*100:+.0f}%")
    m[3].metric("Avg txns/day (baseline)", f"{ds['count'].iloc[:train].mean():.1f}")
    if len(idx):
        st.error(f"Behaviour of card {uid} changed from day {idx[0]}: transaction pattern deviates from its own normal baseline. Recommend review / temporary hold.")


def page_alerts(det, thr):
    st.header("Alerts & Report")
    df = need_data(); _, _, train, has_time = params_for(df)
    r = scan(df, det, thr, train, active_signals(has_time), ADJ)
    f = st.multiselect("Show", ["ALERT", "Normal", "Insufficient data"], ["ALERT"])
    view = r[r.status.isin(f)].sort_values("peak_score", ascending=False, na_position="last")
    st.dataframe(view, **FULL, hide_index=True)
    st.download_button("Download report (CSV)", view.to_csv(index=False), "drift_report.csv", "text/csv")
    st.caption(f"Detector: {det}, threshold {thr}. Severity is based on how far the last 14 days' velocity is from the user's baseline.")


def page_about():
    st.header("About & Benchmark")
    st.markdown("""
**Method** - for each user we build daily series of transaction **count** (velocity) and **mean gap** between purchases (interval), remove the weekday pattern, and learn "normal" from the baseline window only.
Three detectors then watch for deviations:
- **Moving average**: z-score of a 7-day rolling mean.
- **Exponential smoothing (EWMA)**: control chart giving more weight to recent days.
- **ARIMA residual**: ARIMA(1,0,1) fitted on the baseline; if one-step-ahead forecast errors stay large for consecutive days, it flags drift.

A higher threshold means fewer false alarms but slower detection.
""")
    if os.path.exists("data/results_summary.csv"):
        st.subheader("Benchmark on synthetic data (precision / recall vs injected drift)")
        st.dataframe(pd.read_csv("data/results_summary.csv"), hide_index=True, **FULL)


# ------------------------------------------------------------------ router
if "user" not in S:
    login_page(); st.stop()

with st.sidebar:
    st.title("💳 DriftGuard")
    st.caption(f"Logged in as **{S.user}**")
    page = st.radio("Navigate", ["Dashboard", "Upload & Check Data", "User Drift Analysis", "Alerts & Report", "About & Benchmark"])
    st.divider(); st.subheader("Detector settings")
    _pick = st.multiselect("Signals to monitor", list(SIG_LABEL.values()), list(SIG_LABEL.values()))
    S.sigs = [k for k, v in SIG_LABEL.items() if v in _pick] or ["count"]
    ADJ = st.checkbox("Adjust for portfolio-wide trends", True, help="Divides each card by the all-card daily average so holidays/seasonality don't trigger alerts.")
    det = st.selectbox("Detector", list(DETECTORS), index=1)
    _syn = bool(S.get("labels"))
    thr = st.slider("Threshold (sigma)", 2.0, 12.0, (SYNTH_THR if _syn else DEFAULT_THR)[det], 0.5, key=f"thr_{det}_{_syn}",
                    help="Higher = fewer false alarms but slower detection. Real data is noisier than synthetic, so it needs a higher value.")
    st.divider()
    if st.button("Log out"):
        for k in list(S.keys()): del S[k]
        st.rerun()

{"Dashboard": lambda: page_dashboard(det, thr), "Upload & Check Data": page_upload,
 "User Drift Analysis": lambda: page_analysis(det, thr), "Alerts & Report": lambda: page_alerts(det, thr),
 "About & Benchmark": page_about}[page]()
