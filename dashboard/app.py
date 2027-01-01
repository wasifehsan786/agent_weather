"""AgentWeather dashboard: forecasts, the weather report, agent activity, drift, models, EDA.

  streamlit run dashboard/app.py
  AW_DASHBOARD_DEMO=1 streamlit run dashboard/app.py      # made-up data, no Hopsworks
"""
import os

import altair as alt
import pandas as pd
import streamlit as st

import data as D

st.set_page_config(page_title="AgentWeather · Islamabad", page_icon="🌤️", layout="wide")

# Streamlit Community Cloud keeps keys in st.secrets; the pipeline code reads os.environ.
try:
    for key in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "HOPSWORKS_HOST"):
        if key in st.secrets and key not in os.environ:
            os.environ[key] = str(st.secrets[key])
except Exception:  # noqa: BLE001 - no secrets file when run locally
    pass

LEVEL_COLOR = {"advisory": "#d9a400", "warning": "#e8590c", "danger": "#c92a2a",
               "emergency": "#7b1fa2"}
AUDIENCE = {"general_public": "General public", "sensitive_groups": "Sensitive groups",
            "outdoor_workers": "Outdoor workers"}


@st.cache_data(ttl=1800, show_spinner="Loading the latest data from the feature store...")
def load(hour_key: str) -> dict:
    return D.load_all(pd.Timestamp(hour_key))


now = pd.Timestamp.now(tz="UTC").floor("s")
try:
    data = load(now.floor("30min").isoformat())
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load data from Hopsworks right now ({type(exc).__name__}). "
             "Please try again in a few minutes.")
    st.stop()

ledger = data["ledger"]
out = D.outlook(ledger, now)

st.title("AgentWeather · Islamabad")
st.caption("24-hour forecasts for air quality and weather, written and checked by four "
           "agents every hour. Times are Islamabad time (PKT).")

tabs = st.tabs(["Weather report", "Agent activity", "Drift", "Models & explanations",
                "EDA"])

# ---------------- Weather report ----------------
with tabs[0]:
    reports = data["reports"]
    if len(reports):
        r = reports.assign(issued_ts=pd.to_datetime(reports["issued_ts"], utc=True)) \
                   .sort_values("issued_ts").iloc[-1]
        st.subheader(r["headline"])
        when = r["issued_ts"].tz_convert(D.LOCAL_TZ).strftime("%a %d %b, %H:%M")
        why = "after a new alert" if r["reason"] == "new_alert" else "daily report"
        src = "written by the Report Agent" if r["text_source"] == "llm" \
            else "written from the template (fallback)"
        st.caption(f"{when} · {why} · {src}")
        st.write(r["body"])
    else:
        st.info("No weather report yet.")

    alerts_now = D.current_alerts(ledger)
    for a in alerts_now.itertuples() if len(alerts_now) else []:
        st.markdown(
            f"<div style='border-left:6px solid {LEVEL_COLOR.get(a.level, '#888')};"
            f"padding:6px 12px;margin:6px 0'><b>{a.level.upper()}</b> · {a.metric} · "
            f"{a.general_public}</div>", unsafe_allow_html=True)

    st.markdown("### Next 24 hours")
    cards = D.summary_cards(out)
    if not cards:
        st.info("No forecasts yet.")
    cols = st.columns(4)
    for i, c in enumerate(cards):
        cols[i % 4].metric(c["label"], c["value"], c["detail"], delta_color="off",
                           delta_arrow="off", border=True)

    if len(out):
        st.markdown("#### Forecast by hour")
        shown = [m for m in D.METRICS if m in set(out["metric"])]
        pick = st.multiselect("Metrics", shown, default=shown[:4],
                              format_func=lambda m: D.METRICS[m][0])
        chart_cols = st.columns(2)
        for i, m in enumerate(pick):
            s = out[out["metric"] == m]
            label, unit = D.METRICS[m]
            chart = alt.Chart(s).mark_line(point=True).encode(
                x=alt.X("time:T", title=None),
                y=alt.Y("value:Q", title=f"{label} {unit}".strip(),
                        scale=alt.Scale(zero=m in ("rain", "precip_mm", "uv_index"))),
                tooltip=[alt.Tooltip("time:T", format="%a %H:%M"),
                         alt.Tooltip("value:Q", format=".1f"), "model_family"],
            ).properties(height=220, title=label)
            chart_cols[i % 2].altair_chart(chart, width="stretch")

# ---------------- Agent activity ----------------
with tabs[1]:
    st.markdown("### Current alerts")
    if len(alerts_now):
        for a in alerts_now.itertuples():
            with st.container(border=True):
                st.markdown(f"**{a.level.upper()} · {a.metric}**")
                for key, name in AUDIENCE.items():
                    st.markdown(f"*{name}:* {getattr(a, key)}")
    else:
        st.success("No hazards in the next 24 hours.")

    st.markdown("### Alert level over the last 7 days")
    st.caption("0 = no alert, 1 = advisory, 2 = warning, 3 = danger, 4 = emergency")
    tl = D.alert_timeline(ledger)
    if len(tl):
        st.altair_chart(alt.Chart(tl).mark_area(interpolate="step-after", opacity=0.6)
                        .encode(x=alt.X("time:T", title=None),
                                y=alt.Y("level:Q", title="alert level",
                                        scale=alt.Scale(domain=[0, 4])),
                                tooltip=["time:T", "alerts"]).properties(height=180),
                        width="stretch")

    st.markdown("### Language model calls (last 7 days)")
    cs = D.call_stats(data["calls"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Calls", cs["calls"])
    c2.metric("Succeeded", cs["ok"])
    c3.metric("Failed", cs["failed"])
    c4.metric("Median time", f"{cs['median_ms'] / 1000:.1f} s" if cs["median_ms"] else "-")
    if len(data["calls"]):
        by = data["calls"].groupby(["agent", "status"], as_index=False).size()
        st.altair_chart(alt.Chart(by).mark_bar().encode(
            x=alt.X("size:Q", title="calls"), y=alt.Y("agent:N", title=None),
            color=alt.Color("status:N")).properties(height=120), width="stretch")
    st.markdown("#### Failed calls (last 30 days)")
    f = data["failures"]
    if len(f):
        f = f.assign(time=D.to_local(f["ts"])).sort_values("time", ascending=False)
        f["time"] = f["time"].dt.strftime("%a %d %b %H:%M")
        st.dataframe(f[["time", "agent", "model", "status", "error", "latency_ms"]],
                     hide_index=True, width="stretch")
    else:
        st.success("No failed calls.")

    st.markdown("#### Reports")
    if len(reports):
        rr = reports.assign(time=D.to_local(reports["issued_ts"])) \
                    .sort_values("time", ascending=False)
        rr["time"] = rr["time"].dt.strftime("%a %d %b %H:%M")
        st.dataframe(rr[["time", "reason", "text_source", "headline"]], hide_index=True,
                     width="stretch")

# ---------------- Drift ----------------
with tabs[2]:
    last = D.latest_drift(data["drift"])
    if last.empty:
        st.info("No drift checks yet.")
    else:
        when = last["ts"].iloc[0].tz_convert(D.LOCAL_TZ).strftime("%a %d %b, %H:%M")
        st.markdown(f"### Latest check · {when}")
        st.caption("Data drift: PSI of the last 7 days against the same season in earlier "
                   "years (drift above each input's own threshold: the level 99% of normal weeks in the "
                   "last two years stay under, at least 0.25). Model drift: recent forecast error divided by "
                   "the usual validation error (drift at 1.5).")
        st.altair_chart(alt.Chart(last).mark_bar().encode(
            x=alt.X("share_of_threshold:Q", title="score / threshold (1 = drift)"),
            y=alt.Y("metric:N", title=None),
            color=alt.condition("datum.drifted == 1", alt.value("#c92a2a"),
                                alt.value("#4c6ef5")),
            row=alt.Row("drift_type:N", title=None),
            tooltip=["metric", "drift_type", alt.Tooltip("score:Q", format=".3f"),
                     "threshold", "samples", "reference", "action"],
        ).properties(height=170).resolve_scale(y="independent"), width="stretch")
        st.markdown("#### Drift events (last 30 days)")
        ev = D.drift_events(data["drift"])
        if len(ev):
            ev["time"] = ev["time"].dt.strftime("%a %d %b %H:%M")
            st.dataframe(ev[["time", "metric", "drift_type", "score", "threshold", "action"]],
                         hide_index=True, width="stretch")
        else:
            st.success("No drift events.")

# ---------------- Models & explanations ----------------
with tabs[3]:
    st.markdown("### Models in use")
    m = data["models"]
    if len(m):
        st.dataframe(m, hide_index=True, width="stretch",
                     column_config={"better_than_naive_pct": st.column_config.NumberColumn(
                         "better than naive (%)", format="%.1f")})
        st.caption("Naive baseline = the value 24 hours earlier. Validation = the last 120 "
                   "days, never seen in training.")
    st.markdown("### What drives each forecast (SHAP)")
    groups = D.shap_groups(data["shap"])
    if groups.empty:
        st.info("No explanations yet.")
    else:
        metric = st.selectbox("Forecast", sorted(groups["metric"].unique()),
                              format_func=lambda x: D.METRICS.get(x, (x,))[0])
        g = groups[groups["metric"] == metric]
        st.altair_chart(alt.Chart(g).mark_bar().encode(
            x=alt.X("share:Q", title="share of total importance", axis=alt.Axis(format="%")),
            y=alt.Y("group:N", sort="-x", title=None),
            tooltip=["group", alt.Tooltip("share:Q", format=".1%")]).properties(height=260),
            width="stretch")
        top = data["shap"][data["shap"]["metric"] == metric].sort_values("rank").head(10)
        st.dataframe(top[["rank", "feature", "mean_abs_shap", "mean_shap", "model"]],
                     hide_index=True, width="stretch")
        st.caption("mean |SHAP|: how much a feature moves the forecast on average, in the "
                   "forecast's own units. Grouped by the measurement each feature comes from.")

# ---------------- EDA ----------------
with tabs[4]:
    feats = data["features"]
    if feats.empty:
        st.info("No feature data.")
    else:
        metric = st.selectbox("Metric", [m for m in D.EDA_METRICS if m in feats],
                              key="eda_metric")
        st.caption(f"{len(feats):,} hourly rows from "
                   f"{D.to_local(feats['ts']).min():%d %b %Y} to "
                   f"{D.to_local(feats['ts']).max():%d %b %Y}.")
        c1, c2 = st.columns(2)
        c1.altair_chart(alt.Chart(feats[[metric]].dropna()).mark_bar().encode(
            x=alt.X(f"{metric}:Q", bin=alt.Bin(maxbins=50), title=metric),
            y=alt.Y("count():Q", title="hours")).properties(height=250, title="Distribution"),
            width="stretch")
        prof = D.hourly_profile(feats, metric)
        c2.altair_chart(alt.Chart(prof).mark_line(point=True).encode(
            x=alt.X("hour:O", title="hour of day (PKT)"), y=alt.Y("mean:Q", title=metric))
            .properties(height=250, title="Average by hour of day"), width="stretch")
        mon = D.monthly(feats, metric)
        st.altair_chart(alt.Chart(mon).mark_line().encode(
            x=alt.X("month:T", title=None), y=alt.Y("value:Q", title=metric))
            .properties(height=230, title="Monthly average"), width="stretch")
        corr = feats[[m for m in D.EDA_METRICS if m in feats]].corr().round(2)
        cl = corr.reset_index().melt("index", var_name="other", value_name="r")
        st.altair_chart(alt.Chart(cl).mark_rect().encode(
            x=alt.X("other:N", title=None), y=alt.Y("index:N", title=None),
            color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])),
            tooltip=["index", "other", "r"]).properties(height=320, title="Correlation"),
            width="stretch")

st.caption("Data: OpenWeather, AQICN and Open-Meteo · Feature store and model registry: "
           "Hopsworks · Updated hourly by GitHub Actions.")
