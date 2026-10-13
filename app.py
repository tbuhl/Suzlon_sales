from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from intel.common import load_quarterly_results
from intel.ui import get_intel, render_executive_briefing, render_intelligence_lab

APP_TITLE = "Suzlon Sales Intelligence Dashboard"
APP_DIR = Path(__file__).resolve().parent
CACHE_FILE = APP_DIR / "data_cache" / "suzlon_parsed_data.pkl"

OEM_COLOR = "#2F8FCE"

INDIA_STATE_COORDS = {
    "Andhra Pradesh": (15.9129, 79.7400),
    "Gujarat": (22.2587, 71.1924),
    "Karnataka": (15.3173, 75.7139),
    "Madhya Pradesh": (22.9734, 78.6569),
    "Maharashtra": (19.7515, 75.7139),
    "Rajasthan": (27.0238, 74.2179),
    "Tamil Nadu": (11.1271, 78.6569),
    "Telangana": (18.1124, 79.0193),
}

INDIA_STATE_ALIASES = {
    "andhra pradesh++": "Andhra Pradesh",
    "barmer, rajasthan": "Rajasthan",
    "sidhpur": "Gujarat",
    "95/97": None,
}


def normalize_india_state(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    low = re.sub(r"\s+", " ", text.lower()).strip()
    if low in {"nan", "none", "na", "n/a", "unknown"}:
        return None
    if low in INDIA_STATE_ALIASES:
        return INDIA_STATE_ALIASES[low]

    hits: list[tuple[int, str]] = []
    for state in INDIA_STATE_COORDS:
        idx = low.find(state.lower())
        if idx >= 0:
            hits.append((idx, state))
    if hits:
        hits.sort(key=lambda x: x[0])
        return hits[0][1]
    return None


def extract_india_states(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []

    text = str(value).strip()
    if not text:
        return []
    low = re.sub(r"\s+", " ", text.lower()).strip()
    if low in INDIA_STATE_ALIASES:
        state = INDIA_STATE_ALIASES[low]
        return [state] if state else []

    hits: list[tuple[int, str]] = []
    for state in INDIA_STATE_COORDS:
        idx = low.find(state.lower())
        if idx >= 0:
            hits.append((idx, state))
    if hits:
        hits.sort(key=lambda x: x[0])
        ordered: list[str] = []
        for _, state in hits:
            if state not in ordered:
                ordered.append(state)
        return ordered

    out: list[str] = []
    tokens = re.split(r"[,&;/]|\band\b|\+", low)
    for token in tokens:
        state = normalize_india_state(token)
        if state and state not in out:
            out.append(state)
    return out


def build_india_state_bubbles(orders: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    if orders.empty:
        return pd.DataFrame(columns=["state", "ordered_mw", "orders_equiv", "lat", "lon"]), 0.0, 0.0

    rows: list[dict[str, Any]] = []
    total_mw = float(pd.to_numeric(orders["size_mw"], errors="coerce").fillna(0.0).sum())
    mapped_mw = 0.0

    for _, row in orders.iterrows():
        mw = pd.to_numeric(row.get("size_mw"), errors="coerce")
        if pd.isna(mw) or float(mw) <= 0:
            continue
        mw = float(mw)
        raw_state = row.get("state_raw")
        if raw_state is None or (isinstance(raw_state, float) and math.isnan(raw_state)):
            raw_state = row.get("state")
        if raw_state is None or (isinstance(raw_state, float) and math.isnan(raw_state)):
            raw_state = row.get("wind_farm")

        states = extract_india_states(raw_state)
        if not states:
            fallback = normalize_india_state(row.get("state"))
            states = [fallback] if fallback else []
        states = [s for s in states if s in INDIA_STATE_COORDS]
        if not states:
            continue

        mapped_mw += mw
        state_share = mw / len(states)
        order_share = 1.0 / len(states)
        for state in states:
            lat, lon = INDIA_STATE_COORDS[state]
            rows.append(
                {
                    "state": state,
                    "ordered_mw": state_share,
                    "orders_equiv": order_share,
                    "lat": lat,
                    "lon": lon,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["state", "ordered_mw", "orders_equiv", "lat", "lon"]), mapped_mw, total_mw

    agg = (
        pd.DataFrame(rows)
        .groupby(["state", "lat", "lon"], as_index=False)
        .agg(ordered_mw=("ordered_mw", "sum"), orders_equiv=("orders_equiv", "sum"))
        .sort_values("ordered_mw", ascending=False)
    )
    return agg, mapped_mw, total_mw


def apply_page_style(dark_mode: bool) -> None:
    if dark_mode:
        text_color = "#f5f7fb"
        muted_color = "#a6b3c3"
        bg_main = (
            "radial-gradient(1200px 620px at 96% -12%, rgba(250, 204, 21, 0.16) 0%, rgba(250, 204, 21, 0) 52%),"
            "radial-gradient(900px 520px at -4% 18%, rgba(16, 185, 129, 0.18) 0%, rgba(16, 185, 129, 0) 48%),"
            "linear-gradient(180deg, #090d16 0%, #0d1424 100%)"
        )
        bg_sidebar = "linear-gradient(180deg, rgba(11, 17, 31, 0.95) 0%, rgba(8, 12, 22, 0.98) 100%)"
        header_bg = "rgba(9, 14, 26, 0.82)"
        header_border = "rgba(250, 204, 21, 0.20)"
        card_bg = "rgba(17, 24, 39, 0.62)"
        card_border = "rgba(148, 163, 184, 0.28)"
        card_shadow = "0 24px 56px rgba(0, 0, 0, 0.48), 0 8px 18px rgba(0, 0, 0, 0.25)"
        card_glow = "rgba(250, 204, 21, 0.26)"
        frame_border = "rgba(148, 163, 184, 0.25)"
        metric_label_color = "#d5deea"
        metric_value_color = "#ffffff"
        metric_delta_color = "#f8fafc"
        tab_bg = "rgba(17, 24, 39, 0.66)"
        tab_active_bg = "linear-gradient(120deg, rgba(234, 179, 8, 0.30), rgba(16, 185, 129, 0.28))"
        tab_hover_bg = "rgba(30, 41, 59, 0.80)"
        tab_border = "rgba(148, 163, 184, 0.25)"
        tab_active_border = "rgba(250, 204, 21, 0.40)"
        tab_text_color = "#d7e0ec"
        tab_active_text_color = "#ffffff"
        input_bg = "rgba(15, 23, 42, 0.78)"
        input_border = "rgba(148, 163, 184, 0.30)"
        input_focus = "rgba(250, 204, 21, 0.42)"
        accent_start = "#facc15"
        accent_end = "#10b981"
        link_color = "#a7f3d0"
        link_hover = "#fde047"
        chart_wrap_bg = "rgba(17, 24, 39, 0.56)"
        chart_wrap_border = "rgba(148, 163, 184, 0.25)"
    else:
        text_color = "#0f172a"
        muted_color = "#475569"
        bg_main = (
            "radial-gradient(1200px 620px at 94% -10%, rgba(250, 204, 21, 0.28) 0%, rgba(250, 204, 21, 0) 50%),"
            "radial-gradient(1000px 540px at -8% 20%, rgba(52, 211, 153, 0.24) 0%, rgba(52, 211, 153, 0) 46%),"
            "linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%)"
        )
        bg_sidebar = "linear-gradient(180deg, rgba(255, 255, 255, 0.88) 0%, rgba(248, 250, 252, 0.94) 100%)"
        header_bg = "rgba(255, 255, 255, 0.78)"
        header_border = "rgba(15, 23, 42, 0.10)"
        card_bg = "rgba(255, 255, 255, 0.66)"
        card_border = "rgba(15, 23, 42, 0.10)"
        card_shadow = "0 26px 52px rgba(2, 6, 23, 0.12), 0 8px 18px rgba(2, 6, 23, 0.08)"
        card_glow = "rgba(16, 185, 129, 0.20)"
        frame_border = "rgba(15, 23, 42, 0.11)"
        metric_label_color = "#334155"
        metric_value_color = "#0f172a"
        metric_delta_color = "#0f172a"
        tab_bg = "rgba(255, 255, 255, 0.72)"
        tab_active_bg = "linear-gradient(120deg, rgba(254, 240, 138, 0.74), rgba(167, 243, 208, 0.72))"
        tab_hover_bg = "rgba(255, 255, 255, 0.90)"
        tab_border = "rgba(15, 23, 42, 0.12)"
        tab_active_border = "rgba(16, 185, 129, 0.44)"
        tab_text_color = "#334155"
        tab_active_text_color = "#0f172a"
        input_bg = "rgba(255, 255, 255, 0.80)"
        input_border = "rgba(15, 23, 42, 0.14)"
        input_focus = "rgba(16, 185, 129, 0.36)"
        accent_start = "#eab308"
        accent_end = "#10b981"
        link_color = "#0f766e"
        link_hover = "#a16207"
        chart_wrap_bg = "rgba(255, 255, 255, 0.58)"
        chart_wrap_border = "rgba(15, 23, 42, 0.11)"

    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300..700,0..1,-50..200');
@import url('https://fonts.googleapis.com/icon?family=Material+Icons');

html, body, .stApp {{
  font-family: 'Nunito Sans', sans-serif;
  color: {text_color};
}}

.stApp {{
  background: {bg_main};
  background-attachment: fixed;
}}

.block-container {{
  padding-top: 1.2rem;
  padding-bottom: 2rem;
}}

h1, h2, h3, h4, h5, h6 {{
  letter-spacing: -0.01em;
  font-weight: 700;
}}

h1 {{
  font-weight: 800;
  background-image: linear-gradient(110deg, {accent_start} 0%, {accent_end} 56%, {text_color} 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}}

p, span, label, li {{
  color: {text_color};
}}

section[data-testid="stSidebar"] {{
  background: {bg_sidebar};
  border-right: 1px solid {frame_border};
  backdrop-filter: blur(9px);
}}

section[data-testid="stSidebar"] * {{
  color: {text_color};
}}

[data-testid="stHeader"],
[data-testid="stToolbar"] {{
  background: {header_bg} !important;
  border-bottom: 1px solid {header_border} !important;
  backdrop-filter: blur(12px);
}}

[data-testid="stDecoration"] {{
  background: transparent !important;
}}

[class*="material-icons"],
[class*="material-symbols"],
[data-testid="stHeader"] button span,
[data-testid="stToolbar"] button span,
[data-testid="collapsedControl"] span,
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarNav"] button span,
button[aria-label*="sidebar"] span,
button[aria-label*="Sidebar"] span,
button[title*="sidebar"] span,
button[title*="Sidebar"] span {{
  font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
  font-feature-settings: "liga" 1, "calt" 1;
  -webkit-font-feature-settings: "liga" 1, "calt" 1;
}}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
section[data-testid="stSidebar"] div[data-testid="stNumberInput"] input,
section[data-testid="stSidebar"] div[data-testid="stTextInput"] input {{
  background: {input_bg};
  border: 1px solid {input_border};
  color: {text_color};
  border-radius: 10px;
}}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div:focus-within,
section[data-testid="stSidebar"] div[data-testid="stNumberInput"] input:focus,
section[data-testid="stSidebar"] div[data-testid="stTextInput"] input:focus {{
  border-color: {input_focus} !important;
  box-shadow: 0 0 0 2px {input_focus} !important;
}}

div[data-testid="stAlert"],
div[data-testid="stDataFrame"] {{
  background: radial-gradient(65% 80% at 50% 0%, {card_glow} 0%, rgba(255,255,255,0) 100%), {card_bg};
  border: 1px solid {card_border};
  border-radius: 14px;
  box-shadow: {card_shadow};
  backdrop-filter: blur(8px);
}}

div[data-testid="stMetric"] {{
  background: radial-gradient(65% 80% at 50% 0%, {card_glow} 0%, rgba(255,255,255,0) 100%), {card_bg};
  border: 1px solid {card_border};
  border-radius: 14px;
  padding: 0.45rem 0.82rem;
  box-shadow: {card_shadow};
  backdrop-filter: blur(8px);
}}

div[data-testid="stMetric"] div[data-testid="stMetricLabel"] {{
  color: {metric_label_color} !important;
  font-weight: 700 !important;
}}

div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
  color: {metric_value_color} !important;
  letter-spacing: -0.01em;
}}

.st-key-header_kpis div[data-testid="stMetricValue"] {{
  font-size: 1.5rem;
}}

.st-key-header_kpis div[data-testid="stMetricValue"] > div,
.st-key-header_kpis div[data-testid="stMetricDelta"] > div {{
  overflow: visible !important;
  text-overflow: clip !important;
}}

.st-key-header_kpis div[data-testid="stMetricDelta"] > div {{
  white-space: normal !important;
}}

div[data-testid="stMetricDelta"] {{
  color: {metric_delta_color} !important;
  font-size: 0.72rem !important;
  line-height: 1.05 !important;
}}

div[data-testid="stPlotlyChart"] {{
  background: radial-gradient(65% 80% at 50% 0%, {card_glow} 0%, rgba(255,255,255,0) 100%), {chart_wrap_bg};
  border: 1px solid {chart_wrap_border};
  border-radius: 16px;
  padding: 0.35rem 0.45rem 0.2rem 0.45rem;
  box-shadow: {card_shadow};
  backdrop-filter: blur(8px);
}}

.stTabs [data-baseweb="tab-list"] {{
  gap: 0.4rem;
  padding-bottom: 0.1rem;
}}

.stTabs [data-baseweb="tab"] {{
  background: {tab_bg};
  border: 1px solid {tab_border};
  color: {tab_text_color} !important;
  border-radius: 11px 11px 0 0;
  padding-top: 0.42rem;
  padding-bottom: 0.48rem;
  transition: all 0.18s ease;
}}

.stTabs [data-baseweb="tab"]:hover {{
  background: {tab_hover_bg};
  border-color: {tab_active_border};
  transform: translateY(-1px);
}}

.stTabs [data-baseweb="tab"][aria-selected="true"] {{
  background: {tab_active_bg} !important;
  color: {tab_active_text_color} !important;
  border-color: {tab_active_border} !important;
  box-shadow: 0 10px 24px rgba(2, 6, 23, 0.18);
}}

[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span,
.small-note {{
  color: {muted_color} !important;
}}

section[data-testid="stSidebar"] > div:first-child {{
  display: flex;
  flex-direction: column;
  height: 100%;
}}

.sidebar-footer-wrap {{
  margin-top: auto;
  padding-top: 0.8rem;
}}

.sidebar-footer {{
  border-top: 1px solid {frame_border};
  color: {muted_color};
  font-size: 0.66rem;
  line-height: 1.35;
  padding-top: 0.55rem;
}}
</style>
        """,
        unsafe_allow_html=True,
    )


def plotly_template() -> str:
    return "plotly_dark" if st.session_state.get("dark_mode", False) else "plotly_white"


def fmt_int(v: float) -> str:
    if pd.isna(v):
        return "-"
    return f"{float(v):,.0f}"


def fmt_float(v: float, d: int = 1) -> str:
    if pd.isna(v):
        return "-"
    return f"{float(v):,.{d}f}"


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c) for c in out.columns]
    return out


def show_table(df: pd.DataFrame) -> None:
    st.dataframe(sanitize_columns(df), width="stretch", hide_index=True)


def metric_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


@st.cache_data(show_spinner=False)
def load_payload(cache_key: str, cache_path: str) -> dict[str, Any]:
    _ = cache_key
    p = Path(cache_path)
    if not p.exists():
        return {}
    try:
        payload = pd.read_pickle(p)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def pick_metric(metrics: list[str], token_sets: list[list[str]]) -> str | None:
    for tokens in token_sets:
        for m in metrics:
            key = metric_key(m)
            if all(t in key for t in tokens):
                return m
    return None


def latest_data_caption(payload: dict[str, Any]) -> str:
    economy = payload.get("economy", pd.DataFrame())
    orders = payload.get("orders", pd.DataFrame())
    fx = payload.get("fx_yearly", pd.DataFrame())
    generated = payload.get("generated_utc")

    econ_year = pd.to_numeric(economy.get("year"), errors="coerce").dropna().max() if isinstance(economy, pd.DataFrame) and not economy.empty else np.nan
    order_date = pd.to_datetime(orders.get("order_date"), errors="coerce").max() if isinstance(orders, pd.DataFrame) and not orders.empty else pd.NaT
    order_year = pd.to_numeric(orders.get("order_year"), errors="coerce").dropna().max() if isinstance(orders, pd.DataFrame) and not orders.empty else np.nan
    fx_year = pd.to_numeric(fx.get("year"), errors="coerce").dropna().max() if isinstance(fx, pd.DataFrame) and not fx.empty else np.nan

    econ_txt = str(int(econ_year)) if pd.notna(econ_year) else "-"
    order_txt = order_date.strftime("%Y-%m-%d") if pd.notna(order_date) else (str(int(order_year)) if pd.notna(order_year) else "-")
    fx_txt = str(int(fx_year)) if pd.notna(fx_year) else "-"
    gen_txt = str(generated) if generated else "-"

    results = load_quarterly_results()
    results_txt = str(results["quarterly"].iloc[-1]["label"]) if results else "-"
    return f"Latest handled data -> Economy year: {econ_txt}; Orders: {order_txt}; Quarterly results: {results_txt}; FX year: {fx_txt}; Cache generated (UTC): {gen_txt}."


def apply_filters(orders: pd.DataFrame, platforms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if orders.empty:
        return orders, platforms

    years = pd.to_numeric(orders["order_year"], errors="coerce").dropna()
    y_min = int(years.min())
    y_max = int(years.max())

    states = []
    if "state" in orders.columns:
        states = sorted([s for s in orders["state"].fillna("Unknown").astype(str).unique().tolist() if s != "Unknown"])
    customers = sorted(orders["customer"].fillna("Unknown").astype(str).unique().tolist())
    platform_options = sorted(platforms["platform"].fillna("Unknown").astype(str).unique().tolist()) if not platforms.empty else []

    st.sidebar.header("Global Filters")
    year_range = st.sidebar.slider("Order year range", y_min, y_max, (y_min, y_max))
    selected_states = st.sidebar.multiselect("States", options=states, default=[])
    selected_customers = st.sidebar.multiselect("Customers", options=customers, default=[])
    selected_platforms = st.sidebar.multiselect("Platforms", options=platform_options, default=[])

    min_mw = float(pd.to_numeric(orders["size_mw"], errors="coerce").min()) if orders["size_mw"].notna().any() else 0.0
    max_mw = float(pd.to_numeric(orders["size_mw"], errors="coerce").max()) if orders["size_mw"].notna().any() else 1.0
    mw_floor = st.sidebar.slider("Minimum order MW", min_value=min_mw, max_value=max_mw, value=min_mw)

    o = orders[
        orders["order_year"].between(year_range[0], year_range[1])
        & (orders["size_mw"].fillna(0.0) >= mw_floor)
    ].copy()

    if selected_states and "state" in o.columns:
        o = o[o["state"].isin(selected_states)]
    if selected_customers:
        o = o[o["customer"].isin(selected_customers)]
    p = platforms[platforms["order_id"].isin(o["order_id"])] if not platforms.empty else platforms.copy()

    if selected_platforms and not p.empty:
        p = p[p["platform"].isin(selected_platforms)]
        o = o[o["order_id"].isin(p["order_id"])]

    return o, p


def render_header_metrics(orders: pd.DataFrame, platforms: pd.DataFrame) -> None:
    if orders.empty:
        return

    total_mw = pd.to_numeric(orders["size_mw"], errors="coerce").sum()
    orders_n = orders["order_id"].nunique()
    avg_order = pd.to_numeric(orders["size_mw"], errors="coerce").mean()
    customers = orders["customer"].fillna("Unknown").nunique()
    states_covered = (
        orders["state"].fillna("Unknown").replace("Unknown", np.nan).nunique()
        if "state" in orders.columns
        else 0
    )

    avg_rating = np.nan
    if not platforms.empty:
        vals = pd.to_numeric(platforms["mw_rating"], errors="coerce")
        avg_rating = vals.mean() if vals.notna().any() else np.nan

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Ordered MW", fmt_int(total_mw))
    c2.metric("Orders", fmt_int(orders_n))
    c3.metric("Average Order MW", fmt_float(avg_order, 1))
    c4.metric("Average Turbine MW", fmt_float(avg_rating, 2))
    c5.metric("Customers", fmt_int(customers))
    c6.metric("States", fmt_int(states_covered))


def render_overall_economics(payload: dict[str, Any], orders: pd.DataFrame) -> None:
    st.subheader("Overall Economics")
    st.info(
        "Financial values from annual reports are primarily in INR Cr and converted to EUR million using yearly average EUR/INR. "
        "Converted EUR values are approximate and intended for comparability."
    )
    all_orders = payload.get("orders", pd.DataFrame())
    if isinstance(all_orders, pd.DataFrame) and not all_orders.empty:
        start_year = int(pd.to_numeric(all_orders["order_year"], errors="coerce").dropna().min())
    else:
        start_year = 2016
    st.caption(f"Note: all orders found from {start_year} onward are in India.")

    economy = payload.get("economy", pd.DataFrame())
    economy_raw = payload.get("economy_raw", pd.DataFrame())
    economy_inr = payload.get("economy_inr_cr", pd.DataFrame())
    economy_eur = payload.get("economy_eur_million", pd.DataFrame())
    fx_yearly = payload.get("fx_yearly", pd.DataFrame())
    report_candidates = payload.get("report_candidates", pd.DataFrame())
    report_highlights = payload.get("report_highlights", pd.DataFrame())

    if not isinstance(economy, pd.DataFrame) or economy.empty:
        st.warning("No economy data found in cache.")
        return

    economy = economy.copy()
    economy["year"] = pd.to_numeric(economy["year"], errors="coerce")
    economy["value"] = pd.to_numeric(economy["value"], errors="coerce")
    economy = economy.dropna(subset=["year", "value"]).copy()
    economy["year"] = economy["year"].astype(int)

    years = sorted(economy["year"].unique().tolist())
    y_min, y_max = int(min(years)), int(max(years))
    yr = st.slider("Economy year range", y_min, y_max, (y_min, y_max), key="econ_year_range")
    econ_f = economy[economy["year"].between(yr[0], yr[1])].copy()

    metrics = sorted(econ_f["metric"].astype(str).unique().tolist(), key=metric_key)
    rev_inr = pick_metric(metrics, [["revenue", "inr", "cr"], ["revenue", "inr"]])
    rev_eur = pick_metric(metrics, [["revenue", "meur"], ["revenue", "converted"]])
    backlog_mw = pick_metric(metrics, [["order", "backlog", "mw"], ["backlog", "mw"]])
    intake_mw = pick_metric(metrics, [["order", "intake", "mw"]])

    def metric_delta(metric_name: str | None) -> tuple[str, str | None]:
        if not metric_name:
            return "-", None
        s = econ_f[econ_f["metric"] == metric_name].sort_values("year")
        if s.empty:
            return "-", None
        latest = float(s.iloc[-1]["value"])
        if len(s) < 2:
            return fmt_float(latest, 2), None
        prev = float(s.iloc[-2]["value"])
        return fmt_float(latest, 2), f"{(latest - prev):+,.2f} ({int(s.iloc[-2]['year'])})"

    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    v, d = metric_delta(rev_inr)
    c_m1.metric("Revenue (INR Cr)", v, d)
    v, d = metric_delta(rev_eur)
    c_m2.metric("Revenue (mEUR, converted)", v, d)
    v, d = metric_delta(backlog_mw)
    c_m3.metric("Order Backlog (MW)", v, d)
    v, d = metric_delta(intake_mw)
    c_m4.metric("Order Intake (MW)", v, d)

    g1, g2 = st.columns(2)
    with g1:
        if rev_inr:
            fig_rev_inr = px.line(
                econ_f[econ_f["metric"] == rev_inr],
                x="year",
                y="value",
                markers=True,
                template=plotly_template(),
                title="Revenue Trend (INR Cr)",
                color_discrete_sequence=[OEM_COLOR],
                height=380,
            )
            fig_rev_inr.update_layout(margin=dict(l=10, r=10, t=60, b=10), yaxis_title="INR Cr")
            st.plotly_chart(fig_rev_inr, width="stretch")
    with g2:
        if rev_eur:
            fig_rev_eur = px.line(
                econ_f[econ_f["metric"] == rev_eur],
                x="year",
                y="value",
                markers=True,
                template=plotly_template(),
                title="Revenue Trend (mEUR, converted)",
                color_discrete_sequence=["#10b981"],
                height=380,
            )
            fig_rev_eur.update_layout(margin=dict(l=10, r=10, t=60, b=10), yaxis_title="mEUR")
            st.plotly_chart(fig_rev_eur, width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        metric_candidates = [m for m in [intake_mw, backlog_mw] if m is not None]
        metric_candidates = [m for m in metric_candidates if m in set(econ_f["metric"])]
        if metric_candidates:
            fig_o = px.line(
                econ_f[econ_f["metric"].isin(metric_candidates)],
                x="year",
                y="value",
                color="metric",
                markers=True,
                template=plotly_template(),
                title="Order Intake and Backlog",
                height=380,
            )
            fig_o.update_layout(margin=dict(l=10, r=10, t=60, b=10), legend_title_text="")
            st.plotly_chart(fig_o, width="stretch")
    with g4:
        raw_plot = economy_raw.copy() if isinstance(economy_raw, pd.DataFrame) else pd.DataFrame()
        if not raw_plot.empty:
            raw_plot["year"] = pd.to_numeric(raw_plot["year"], errors="coerce")
            raw_plot["value"] = pd.to_numeric(raw_plot["value"], errors="coerce")
            raw_plot = raw_plot.dropna(subset=["year", "value"])
            raw_plot = raw_plot[raw_plot["year"].between(yr[0], yr[1])]
            selectable = sorted(raw_plot["metric"].astype(str).unique().tolist(), key=metric_key)
            defaults = [m for m in selectable if "revenue" in metric_key(m) or "staff" in metric_key(m)]
            defaults = defaults or selectable[: min(2, len(selectable))]
            sel = st.multiselect("Raw economy metrics", options=selectable, default=defaults, key="suzlon_raw_metric_sel")
            if sel:
                fig_r = px.line(
                    raw_plot[raw_plot["metric"].isin(sel)],
                    x="year",
                    y="value",
                    color="metric",
                    markers=True,
                    template=plotly_template(),
                    title="Economy Metrics from Workbook (raw units)",
                    height=380,
                )
                fig_r.update_layout(margin=dict(l=10, r=10, t=60, b=10), legend_title_text="")
                st.plotly_chart(fig_r, width="stretch")

    if isinstance(fx_yearly, pd.DataFrame) and not fx_yearly.empty:
        f = fx_yearly.copy()
        f["year"] = pd.to_numeric(f["year"], errors="coerce")
        f["avg_eur_inr"] = pd.to_numeric(f["avg_eur_inr"], errors="coerce")
        f = f.dropna(subset=["year", "avg_eur_inr"]) 
        f = f[f["year"].between(yr[0], yr[1])]
        if not f.empty:
            fig_fx = px.line(
                f,
                x="year",
                y="avg_eur_inr",
                markers=True,
                template=plotly_template(),
                title="Average EUR/INR by Year (used for conversion)",
                color_discrete_sequence=["#f59e0b"],
                height=360,
            )
            fig_fx.update_layout(margin=dict(l=10, r=10, t=60, b=10), yaxis_title="INR per EUR")
            st.plotly_chart(fig_fx, width="stretch")

    if not orders.empty:
        yearly_orders = (
            orders.groupby("order_year", as_index=False)
            .agg(ordered_mw=("size_mw", "sum"), orders=("order_id", "nunique"), avg_order_mw=("size_mw", "mean"))
            .sort_values("order_year")
        )
        yearly_orders = yearly_orders[yearly_orders["order_year"].between(yr[0], yr[1])]
        fig_orders = px.bar(
            yearly_orders,
            x="order_year",
            y="ordered_mw",
            template=plotly_template(),
            title="Order Intake (MW) by Year",
            color_discrete_sequence=["#2563eb"],
            height=360,
        )
        fig_orders.update_layout(margin=dict(l=10, r=10, t=60, b=10), xaxis_title="Year", yaxis_title="MW")
        st.plotly_chart(fig_orders, width="stretch")

    if isinstance(economy_inr, pd.DataFrame) and not economy_inr.empty and isinstance(economy_eur, pd.DataFrame):
        with st.expander("Converted INR Cr -> mEUR values used in charts"):
            conv = economy_inr.merge(
                economy_eur[["year", "metric", "value_eur_million", "fx_eur_inr"]],
                on="year",
                how="left",
                suffixes=("_inr", "_eur"),
            )
            conv = conv.rename(
                columns={
                    "metric_inr": "Metric (INR Cr)",
                    "value_inr_cr": "Value (INR Cr)",
                    "metric_eur": "Metric (mEUR)",
                    "value_eur_million": "Value (mEUR, converted)",
                    "fx_eur_inr": "Avg EUR/INR",
                }
            )
            show_table(conv)

    with st.expander("Annual report extracted finance lines (for review)"):
        if isinstance(report_highlights, pd.DataFrame) and not report_highlights.empty:
            st.markdown("**Report highlights (best candidate per year + keyword)**")
            show_table(report_highlights)
        if isinstance(report_candidates, pd.DataFrame) and not report_candidates.empty:
            k_opts = sorted(report_candidates["keyword"].dropna().astype(str).unique().tolist())
            k_sel = st.multiselect("Keywords", options=k_opts, default=k_opts)
            rf = report_candidates[report_candidates["keyword"].isin(k_sel)] if k_sel else report_candidates
            show_table(rf.head(500))
        else:
            st.info("No report extraction rows available.")

def render_yearly_overview(orders: pd.DataFrame, platforms: pd.DataFrame) -> None:
    st.subheader("Year-by-Year Order Intake Overview")
    if orders.empty:
        st.info("No order rows after filters.")
        return

    yearly = (
        orders.groupby("order_year", as_index=False)
        .agg(
            ordered_mw=("size_mw", "sum"),
            orders=("order_id", "nunique"),
            avg_order_mw=("size_mw", "mean"),
            customers=("customer", "nunique"),
        )
        .sort_values("order_year")
    )

    platform_year = (
        platforms.groupby("order_year", as_index=False)["platform"]
        .nunique()
        .rename(columns={"platform": "platforms"})
        .sort_values("order_year")
        if not platforms.empty
        else pd.DataFrame(columns=["order_year", "platforms"])
    )
    yearly = yearly.merge(platform_year, on="order_year", how="left")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(
            yearly,
            x="order_year",
            y="ordered_mw",
            markers=True,
            template=plotly_template(),
            title="Ordered MW by Year",
            height=420,
        )
        fig.update_layout(margin=dict(l=10, r=10, t=60, b=10), yaxis_title="MW")
        st.plotly_chart(fig, width="stretch")

    with c2:
        fig = px.bar(
            yearly,
            x="order_year",
            y="orders",
            template=plotly_template(),
            title="Number of Orders by Year",
            color_discrete_sequence=["#0ea5e9"],
            height=420,
        )
        fig.update_layout(margin=dict(l=10, r=10, t=60, b=10), yaxis_title="Orders")
        st.plotly_chart(fig, width="stretch")

    show_table(
        yearly.rename(
            columns={
                "order_year": "Year",
                "ordered_mw": "Ordered MW",
                "orders": "Orders",
                "avg_order_mw": "Average Order MW",
                "customers": "Customers",
                "platforms": "Platforms",
            }
        )
    )


def render_across_years(orders: pd.DataFrame, platforms: pd.DataFrame) -> None:
    st.subheader("Across Years")
    if orders.empty:
        st.info("No order rows after filtering.")
        return

    tab_platform, tab_rotor, tab_customer = st.tabs(
        ["Platform", "Rotor & MW", "Customer"]
    )

    with tab_platform:
        if platforms.empty:
            st.info("No platform rows available.")
        else:
            p = platforms[platforms["platform"] != "Unknown"].copy()
            if p.empty:
                st.info("No named platform rows available.")
            else:
                top = (
                    p.groupby("platform", as_index=False)["slot_mw"]
                    .sum()
                    .sort_values("slot_mw", ascending=False)
                    .head(10)["platform"]
                    .tolist()
                )
                p_year = (
                    p[p["platform"].isin(top)]
                    .groupby(["order_year", "platform"], as_index=False)["slot_mw"]
                    .sum()
                    .sort_values("order_year")
                )
                fig = px.line(
                    p_year,
                    x="order_year",
                    y="slot_mw",
                    color="platform",
                    markers=True,
                    template=plotly_template(),
                    title="Top Platform MW Across Years",
                    height=420,
                )
                fig.update_layout(margin=dict(l=10, r=10, t=60, b=10), legend_title_text="")
                st.plotly_chart(fig, width="stretch")

    with tab_rotor:
        if platforms.empty:
            st.info("No platform rows available.")
        else:
            rot = platforms.copy()
            rotor_stats = (
                rot.dropna(subset=["rotor_m"])
                .groupby("order_year", as_index=False)
                .agg(rotor_avg=("rotor_m", "mean"), rotor_min=("rotor_m", "min"), rotor_max=("rotor_m", "max"))
            )
            mw_stats = (
                rot.dropna(subset=["mw_rating"])
                .groupby("order_year", as_index=False)
                .agg(mw_avg=("mw_rating", "mean"), mw_min=("mw_rating", "min"), mw_max=("mw_rating", "max"))
            )
            c1, c2 = st.columns(2)
            with c1:
                fig = px.line(
                    rotor_stats,
                    x="order_year",
                    y=["rotor_min", "rotor_avg", "rotor_max"],
                    markers=True,
                    template=plotly_template(),
                    title="Rotor Diameter (min/avg/max)",
                    height=390,
                )
                st.plotly_chart(fig, width="stretch")
            with c2:
                fig = px.line(
                    mw_stats,
                    x="order_year",
                    y=["mw_min", "mw_avg", "mw_max"],
                    markers=True,
                    template=plotly_template(),
                    title="Platform MW Rating (min/avg/max)",
                    height=390,
                )
                st.plotly_chart(fig, width="stretch")

    with tab_customer:
        top_customers = (
            orders.groupby("customer", as_index=False)["size_mw"]
            .sum()
            .sort_values("size_mw", ascending=False)
            .head(15)
        )
        fig = px.bar(
            top_customers,
            x="size_mw",
            y="customer",
            orientation="h",
            template=plotly_template(),
            title="Top Customers by Ordered MW",
            color_discrete_sequence=["#10b981"],
            height=520,
        )
        fig.update_layout(margin=dict(l=10, r=10, t=60, b=10), xaxis_title="MW", yaxis_title="")
        st.plotly_chart(fig, width="stretch")


def render_platform_analytics(platforms: pd.DataFrame) -> None:
    st.subheader("Platform Analytics")
    if platforms.empty:
        st.info("No platform data after filtering.")
        return

    base = platforms[platforms["platform"] != "Unknown"].copy()
    if base.empty:
        st.info("No named platform rows available.")
        return

    options = sorted(base["platform"].unique().tolist())
    default = options[: min(6, len(options))]
    selected = st.multiselect("Select platforms", options=options, default=default)
    view = base[base["platform"].isin(selected)] if selected else base

    timeline = view.groupby(["order_year", "platform"], as_index=False)["slot_mw"].sum()
    fig = px.line(
        timeline,
        x="order_year",
        y="slot_mw",
        color="platform",
        markers=True,
        template=plotly_template(),
        title="Sold MW by Platform and Year",
        height=440,
    )
    fig.update_layout(margin=dict(l=10, r=10, t=60, b=10), legend_title_text="")
    st.plotly_chart(fig, width="stretch")

    cust = (
        view.groupby(["platform", "customer"], as_index=False)["slot_mw"]
        .sum()
        .sort_values("slot_mw", ascending=False)
        .head(80)
    )
    fig2 = px.treemap(
        cust,
        path=["platform", "customer"],
        values="slot_mw",
        template=plotly_template(),
        title="Platform -> Customer MW",
        height=520,
    )
    fig2.update_layout(margin=dict(l=10, r=28, t=64, b=10))
    _, mid, _ = st.columns([0.06, 0.88, 0.06])
    with mid:
        st.plotly_chart(fig2, width="stretch")


def render_india_state_map(orders: pd.DataFrame) -> None:
    st.subheader("India State Bubble Map")
    if orders.empty:
        st.info("No order rows after filtering.")
        return

    state_data, mapped_mw, total_mw = build_india_state_bubbles(orders)
    if state_data.empty:
        st.info("No state-level rows available for mapping.")
        return

    coverage = (mapped_mw / total_mw * 100.0) if total_mw > 0 else 0.0
    st.caption(
        f"State mapping coverage: {mapped_mw:,.1f} MW of {total_mw:,.1f} MW ({coverage:.1f}%). "
        "Orders that reference multiple states are split evenly across the listed states."
    )

    fig = px.scatter_geo(
        state_data,
        lat="lat",
        lon="lon",
        size="ordered_mw",
        color="ordered_mw",
        hover_name="state",
        hover_data={"ordered_mw": ":,.1f", "orders_equiv": ":,.1f", "lat": False, "lon": False},
        color_continuous_scale="Turbo",
        template=plotly_template(),
        title="Ordered MW by Indian State",
        height=640,
    )
    fig.update_geos(
        projection_type="mercator",
        center={"lat": 22.5, "lon": 79.0},
        lataxis_range=[6.0, 38.5],
        lonaxis_range=[67.0, 98.0],
        showcountries=True,
        countrycolor="rgba(120,120,120,0.7)",
        showland=True,
        landcolor="rgb(233, 236, 239)" if plotly_template() == "plotly_white" else "rgb(24, 32, 43)",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=64, b=10), coloraxis_colorbar_title="MW")
    st.plotly_chart(fig, width="stretch")

    top_states = state_data.sort_values("ordered_mw", ascending=False)
    fig2 = px.bar(
        top_states,
        x="ordered_mw",
        y="state",
        orientation="h",
        template=plotly_template(),
        title="Ordered MW by State",
        color_discrete_sequence=["#2F8FCE"],
        height=420,
    )
    fig2.update_layout(margin=dict(l=10, r=10, t=64, b=10), xaxis_title="MW", yaxis_title="")
    st.plotly_chart(fig2, width="stretch")


def render_correlations(orders: pd.DataFrame, platforms: pd.DataFrame) -> None:
    st.subheader("Additional Correlations")
    if orders.empty:
        st.info("No rows for correlation analysis.")
        return

    base = orders.copy()
    base["size_mw"] = pd.to_numeric(base["size_mw"], errors="coerce")
    base["customer"] = base["customer"].fillna("Unknown").astype(str)
    base["primary_platform"] = base["primary_platform"].fillna("Unknown").astype(str)

    if "state" not in base.columns:
        base["state"] = np.nan
    if "state_raw" not in base.columns:
        base["state_raw"] = np.nan
    if "wind_farm" not in base.columns:
        base["wind_farm"] = np.nan

    state_norm = base["state"].apply(normalize_india_state)
    raw_norm = base["state_raw"].apply(normalize_india_state)
    wf_norm = base["wind_farm"].apply(normalize_india_state)
    base["state"] = state_norm
    base["state"] = base["state"].fillna(raw_norm)
    base["state"] = base["state"].fillna(wf_norm)
    base["state"] = base["state"].fillna("Unknown")
    base = base.dropna(subset=["size_mw"]).copy()

    known = base[base["state"] != "Unknown"].copy()

    tab_state, tab_customer_state, tab_platform_state = st.tabs(
        ["State vs Order Size", "Customer x State", "Platform x State"]
    )

    with tab_state:
        if known.empty:
            st.info("No state-level rows available.")
        else:
            state_stats = (
                known.groupby("state", as_index=False)
                .agg(
                    total_mw=("size_mw", "sum"),
                    orders=("order_id", "nunique"),
                    avg_order_mw=("size_mw", "mean"),
                    median_order_mw=("size_mw", "median"),
                )
                .sort_values("total_mw", ascending=False)
            )
            c1, c2 = st.columns(2)
            with c1:
                fig_s = px.scatter(
                    state_stats,
                    x="orders",
                    y="avg_order_mw",
                    size="total_mw",
                    color="total_mw",
                    hover_name="state",
                    hover_data={"median_order_mw": ":.1f", "total_mw": ":,.1f"},
                    color_continuous_scale="Turbo",
                    template=plotly_template(),
                    title="State Concentration: Orders vs Avg Order Size",
                    height=460,
                )
                fig_s.update_layout(
                    margin=dict(l=10, r=10, t=64, b=10),
                    xaxis_title="Orders (#)",
                    yaxis_title="Average order size (MW)",
                )
                st.plotly_chart(fig_s, width="stretch")
            with c2:
                fig_b = px.box(
                    known,
                    x="state",
                    y="size_mw",
                    color="state",
                    points="outliers",
                    template=plotly_template(),
                    title="Order Size Distribution by State",
                    height=460,
                )
                fig_b.update_layout(
                    margin=dict(l=10, r=10, t=64, b=10),
                    showlegend=False,
                    xaxis_title="State",
                    yaxis_title="Order size (MW)",
                )
                st.plotly_chart(fig_b, width="stretch")

    with tab_customer_state:
        if known.empty:
            st.info("No state-level rows available.")
        else:
            top_n = st.slider("Top customers in heatmap", min_value=8, max_value=30, value=15, key="corr_top_n_customers")
            customer_tot = (
                known.groupby("customer", as_index=False)["size_mw"]
                .sum()
                .sort_values("size_mw", ascending=False)
            )
            top_customers = customer_tot.head(top_n)["customer"].tolist()
            cs = (
                known[known["customer"].isin(top_customers)]
                .groupby(["customer", "state"], as_index=False)["size_mw"]
                .sum()
            )
            if cs.empty:
                st.info("No customer-state combinations available.")
            else:
                pivot = cs.pivot(index="customer", columns="state", values="size_mw").fillna(0.0)
                pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index, pivot.sum(axis=0).sort_values(ascending=False).index]
                fig_h = px.imshow(
                    pivot,
                    text_auto=".0f",
                    aspect="auto",
                    color_continuous_scale="YlGnBu",
                    template=plotly_template(),
                    title="Customer x State Heatmap (MW)",
                    height=470,
                )
                fig_h.update_layout(
                    margin=dict(l=10, r=10, t=64, b=10),
                    xaxis_title="State",
                    yaxis_title="Customer",
                    coloraxis_colorbar_title="MW",
                )
                st.plotly_chart(fig_h, width="stretch")

                fig_t = px.treemap(
                    cs.sort_values("size_mw", ascending=False),
                    path=["state", "customer"],
                    values="size_mw",
                    template=plotly_template(),
                    title="Customer Concentration Inside Each State",
                    height=520,
                )
                fig_t.update_layout(margin=dict(l=10, r=10, t=64, b=10))
                st.plotly_chart(fig_t, width="stretch")

    with tab_platform_state:
        if platforms.empty:
            st.info("No platform rows available.")
        else:
            p = platforms.copy()
            p["slot_mw"] = pd.to_numeric(p["slot_mw"], errors="coerce")
            p["platform"] = p["platform"].fillna("Unknown").astype(str)
            if "state" not in p.columns:
                p["state"] = np.nan
            if "state_raw" not in p.columns:
                p["state_raw"] = np.nan
            if "wind_farm" not in p.columns:
                p["wind_farm"] = np.nan

            p_state = p["state"].apply(normalize_india_state).fillna(p["state_raw"].apply(normalize_india_state)).fillna(
                p["wind_farm"].apply(normalize_india_state)
            )
            p["state"] = p_state.fillna("Unknown")
            p = p[(p["state"] != "Unknown") & (p["platform"] != "Unknown")].dropna(subset=["slot_mw"])
            if p.empty:
                st.info("No platform-state rows available.")
            else:
                top_platforms = (
                    p.groupby("platform", as_index=False)["slot_mw"]
                    .sum()
                    .sort_values("slot_mw", ascending=False)
                    .head(10)["platform"]
                    .tolist()
                )
                ps = (
                    p[p["platform"].isin(top_platforms)]
                    .groupby(["state", "platform"], as_index=False)["slot_mw"]
                    .sum()
                )
                pivot_ps = ps.pivot(index="state", columns="platform", values="slot_mw").fillna(0.0)
                pivot_ps = pivot_ps.loc[
                    pivot_ps.sum(axis=1).sort_values(ascending=False).index,
                    pivot_ps.sum(axis=0).sort_values(ascending=False).index,
                ]
                c1, c2 = st.columns(2)
                with c1:
                    fig_ph = px.imshow(
                        pivot_ps,
                        text_auto=".0f",
                        aspect="auto",
                        color_continuous_scale="Blues",
                        template=plotly_template(),
                        title="State x Platform Heatmap (MW)",
                        height=470,
                    )
                    fig_ph.update_layout(
                        margin=dict(l=10, r=10, t=64, b=10),
                        xaxis_title="Platform",
                        yaxis_title="State",
                        coloraxis_colorbar_title="MW",
                    )
                    st.plotly_chart(fig_ph, width="stretch")
                with c2:
                    fig_pb = px.bar(
                        ps,
                        x="state",
                        y="slot_mw",
                        color="platform",
                        barmode="stack",
                        template=plotly_template(),
                        title="Platform Mix by State",
                        height=470,
                    )
                    fig_pb.update_layout(margin=dict(l=10, r=10, t=64, b=10), xaxis_title="State", yaxis_title="MW")
                    st.plotly_chart(fig_pb, width="stretch")

def render_information_page() -> None:
    st.subheader("Information")
    st.markdown("**Data source**")
    st.write(
        "This dashboard is built on publicly available Suzlon order announcements and annual reports, combined with "
        "manual structuring in the source workbook."
    )

    st.write(
        "Quarterly deliveries, revenue, EBITDA, PAT and order book come from Suzlon's results press releases (`data/suzlon_quarterly_results.json`); "
        "orders announced after the workbook's last row come from press releases and trade press (`data/suzlon_orders_supplement.json`). "
        "Fiscal years end in March (FY27 = April 2026 - March 2027)."
    )

    st.markdown("**INR to EUR conversion**")
    st.write(
        "Most financial values are presented in Indian Rupees Crore (INR Cr). Converted EUR values are estimated as "
        "`EUR million = INR Cr * 10 / yearly average EURINR`."
    )
    st.write(
        "FX series uses yearly average ECB reference rates via Frankfurter API. Converted values are approximate."
    )

    st.markdown("**How to use and navigate**")
    st.write("Use sidebar filters to restrict years, states, customers, platforms, and minimum order size.")
    st.write(
        "Start with the Executive Briefing for the company-level story and the Intelligence Lab for deeper analytics, then drill into Year-by-Year, Across Years, Platform Analytics, India state map, and Correlations."
    )

    st.markdown("**Disclaimer**")
    st.write(
        'The data and dashboard are provided "as is" without warranties of any kind. No guarantee is made on '
        "accuracy, completeness, or fitness for a particular purpose."
    )
    st.write(
        "Always verify critical datapoints against original source documents before using results for financial, legal, or strategic decisions."
    )

    st.markdown("**No affiliation / no endorsement**")
    st.write(
        "This is an unofficial, independent dashboard and is not affiliated with, endorsed by, or sponsored by Suzlon."
    )


def render_sidebar_footer() -> None:
    st.sidebar.markdown(
        """
<div class="sidebar-footer-wrap">
  <div class="sidebar-footer">
    Unofficial dashboard - not affiliated with or endorsed by Suzlon. Data compiled manually from public reports and announcements; verify against original sources. Provided "as is" without warranty.
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="S", layout="wide")
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    st.sidebar.toggle("Dark mode", key="dark_mode")
    apply_page_style(bool(st.session_state.get("dark_mode", False)))

    st.title(APP_TITLE)
    st.caption("Build on public available data.")

    if not CACHE_FILE.exists():
        st.error("Parsed Suzlon cache not found: `data_cache/suzlon_parsed_data.pkl`. Run `python build_suzlon_data.py` first.")
        return

    stat = CACHE_FILE.stat()
    cache_key = f"{CACHE_FILE.resolve()}::{stat.st_mtime_ns}::{stat.st_size}"
    payload = load_payload(cache_key, str(CACHE_FILE))
    if not payload:
        st.error("Could not load dataset from `data_cache/suzlon_parsed_data.pkl`.")
        return

    orders = payload.get("orders", pd.DataFrame())
    platforms = payload.get("platforms", pd.DataFrame())
    if not isinstance(orders, pd.DataFrame) or orders.empty:
        st.error("No order intake records were parsed from year sheets.")
        return
    if not isinstance(platforms, pd.DataFrame):
        platforms = pd.DataFrame()

    st.caption(latest_data_caption(payload))
    orders_f, platforms_f = apply_filters(orders, platforms)
    render_sidebar_footer()

    if orders_f.empty:
        st.warning("Filters returned no rows. Adjust the sidebar filters.")
        return

    intel = get_intel(payload.get("economy", pd.DataFrame(columns=["metric", "year", "value"])), orders, platforms, payload.get("fx_yearly"))

    with st.container(key="header_kpis"):
        render_header_metrics(orders_f, platforms_f)
    tabs = st.tabs(
        [
            "Economy Summary",
            "Executive Briefing",
            "Intelligence Lab",
            "Year-by-Year Overview",
            "Across Years",
            "Platform Analytics",
            "India State Map",
            "Correlations",
            "Information",
        ]
    )
    with tabs[0]:
        render_overall_economics(payload, orders_f)
    with tabs[1]:
        render_executive_briefing(intel)
    with tabs[2]:
        render_intelligence_lab(intel, orders_f, platforms_f)
    with tabs[3]:
        render_yearly_overview(orders_f, platforms_f)
    with tabs[4]:
        render_across_years(orders_f, platforms_f)
    with tabs[5]:
        render_platform_analytics(platforms_f)
    with tabs[6]:
        render_india_state_map(orders_f)
    with tabs[7]:
        render_correlations(orders_f, platforms_f)
    with tabs[8]:
        render_information_page()


if __name__ == "__main__":
    main()
