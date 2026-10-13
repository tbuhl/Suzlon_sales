"""Streamlit layout for the Executive Briefing and the Intelligence Lab."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from . import charts_outlook as co
from . import charts_structure as cs
from . import quality, structure
from .bundle import Intel, build_intel
from .common import GIGA_MW, MEGA_MW, UNKNOWN, load_quarterly_results, prepare_orders, prepare_platforms, reported_results_path, supplement_path
from .insights import cr, generate_insights, gw, mwf, pc, watchlist
from .theme import finding_card_html, inject_css, show, table_view, tokens

LAB_SECTIONS = ["Momentum & Outlook", "Market Structure", "Accounts", "Compare Lab", "Data Quality"]


def _mtime(path) -> str:
    return f"{path.stat().st_mtime_ns}" if path.exists() else "missing"


def _data_signature(economy, orders, platforms, fx) -> str:
    """Cheap fingerprint of the inputs, so the cached analytics refresh only when the data changes."""
    return "|".join(
        [
            str(len(orders)), str(orders["order_date"].max()), f"{orders['size_mw'].sum():.2f}", str(len(platforms)), f"{platforms['slot_mw'].sum():.2f}",
            str(len(economy)), f"{economy['value'].sum():.2f}", str(None if fx is None else fx.shape), _mtime(reported_results_path()), _mtime(supplement_path()),
        ]
    )


@st.cache_data(show_spinner="Computing the intelligence layer...")
def _cached_intel(signature: str, _economy, _orders, _platforms, _fx) -> Intel:  # noqa: ARG001 - signature drives the cache
    return build_intel(_economy, _orders, _platforms, _fx, load_quarterly_results())


def get_intel(economy, orders, platforms, fx=None) -> Intel:
    return _cached_intel(_data_signature(economy, orders, platforms, fx), economy, orders, platforms, fx)


def _scope_note(text: str) -> None:
    st.markdown(f'<div class="intel-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def _csv_button(df: pd.DataFrame, label: str, name: str, key: str) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv", key=key)


def _fy(fy: int) -> str:
    return f"FY{fy % 100:02d}"


# ======================================================================================
# Executive Briefing
# ======================================================================================
def render_executive_briefing(intel: Intel) -> None:
    inject_css()
    t = tokens()
    res = intel.res
    pr = intel.projection
    last = res.iloc[-1] if len(res) else None

    st.markdown(
        f'<div class="intel-hero"><h2>Executive Briefing</h2>'
        f'<p class="intel-sub">Company-level view. Quarterly results run to {last["label"] if last is not None else "n/a"} (Suzlon results releases); the latest announced order is '
        f"{intel.as_of:%d %B %Y}. Fiscal years end in March (FY27 = April 2026 - March 2027). Every number is computed from the data - sidebar filters apply to the other tabs, not to this one.</p></div>",
        unsafe_allow_html=True,
    )

    cols = st.columns(6)
    if last is not None:
        cols[0].metric(f"Deliveries, {last['label']}", mwf(last["deliveries_mw"]), f"{last['deliveries_yoy']:+.0%} vs a year earlier")
        cols[1].metric(f"Revenue, {last['label']}", cr(last["revenue_cr"]), f"{last['revenue_yoy']:+.0%} vs a year earlier")
        prev = res[(res["fy"] == last["fy"] - 1) & (res["quarter"] == last["quarter"])]
        if len(prev):
            cols[2].metric(f"EBITDA margin, {last['label']}", pc(last["ebitda_margin"], 1), f"{(last['ebitda_margin'] - prev.iloc[0]['ebitda_margin']) * 100:+.1f} pp vs a year earlier")
        cols[3].metric(f"Order book, {last['label']}", gw(last["order_book_mw"]), f"{last['cover_years']:.1f} yrs of deliveries", delta_color="off", delta_arrow="off")
    y = intel.ytd
    cur_fy = int(y.index.max())
    if cur_fy - 1 in y.index:
        cols[4].metric(f"Announced MW, {_fy(cur_fy)} to date", mwf(y.loc[cur_fy, "ytd_mw"]), f"{y.loc[cur_fy, 'ytd_mw'] / y.loc[cur_fy - 1, 'ytd_mw'] - 1:+.0%} vs same date {_fy(cur_fy - 1)}")
    e = intel.econ.dropna(subset=["revenue_cr"])
    if len(e):
        row = e.iloc[-1]
        cols[5].metric(f"Revenue {_fy(int(e.index[-1]))}", cr(row["revenue_cr"]), f"{row['revenue_growth_inr']:+.0%} in INR, {row['revenue_growth_eur']:+.0%} in EUR", delta_color="off", delta_arrow="off")

    c1, c2 = st.columns(2)
    with c1:
        show(co.fig_deliveries_revenue(intel), "brief_dr")
    with c2:
        show(co.fig_order_book(intel), "brief_ob")
    st.caption(
        "Order inflow is implied from the order book (closing book - opening book + deliveries) because Suzlon does not report quarterly order intake; the book is quoted in rounded 0.1 GW steps, so inflow is approximate. "
        "FY25 quarters before Q1 FY26 are incomplete in the data."
    )
    c3, c4 = st.columns(2)
    with c3:
        show(co.fig_margins_quarterly(intel), "brief_margin")
    with c4:
        show(co.fig_announced_fy(intel), "brief_ann")

    st.subheader("Key findings")
    items = generate_insights(intel)
    if items:
        st.markdown('<div class="intel-grid">' + "".join(finding_card_html(i, t) for i in items) + "</div>", unsafe_allow_html=True)
    else:
        st.info("Not enough data to generate findings.")

    st.subheader("What to watch next")
    wl = watchlist(intel)
    if wl:
        st.markdown('<ul class="intel-watch">' + "".join(f"<li>{html.escape(w)}</li>" for w in wl) + "</ul>", unsafe_allow_html=True)
    with st.expander("How these findings are generated"):
        st.markdown(
            "- Findings are rule-based: each template pulls its numbers from the same tables used on the Intelligence Lab tab, so every claim can be traced to a chart there.\n"
            "- **Quarterly results** (deliveries, revenue, EBITDA, PAT, order book) come from Suzlon's results press releases and coverage; amounts are consolidated INR crore.\n"
            "- **Announced MW** is the order list (workbook plus press-release orders), dated by announcement; fiscal years run April-March.\n"
            "- **Implied order inflow** = closing order book - opening order book + deliveries.\n"
            "- **Seasonality arithmetic** scales the quarters reported so far with last year's quarterly shares; with one complete year of quarterly history it is an illustration, not a forecast.\n"
            "- EUR figures use the calendar-year average EUR/INR rate (Frankfurter / ECB) and are approximate."
        )


# ======================================================================================
# Intelligence Lab
# ======================================================================================
def render_intelligence_lab(intel: Intel, orders_f: pd.DataFrame, platforms_f: pd.DataFrame) -> None:
    inject_css()
    st.markdown(
        '<div class="intel-hero"><h2>Intelligence Lab</h2><p class="intel-sub">Deeper analytics derived from quarterly results, the announced order list and the company economics.</p></div>',
        unsafe_allow_html=True,
    )
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control("Section", LAB_SECTIONS, default=LAB_SECTIONS[0], key="intel_lab_section", label_visibility="collapsed")
    else:  # older Streamlit
        choice = st.radio("Section", LAB_SECTIONS, horizontal=True, key="intel_lab_section", label_visibility="collapsed")
    choice = choice or LAB_SECTIONS[0]
    if choice == "Momentum & Outlook":
        _section_momentum(intel)
    elif choice == "Market Structure":
        _section_structure(intel, orders_f, platforms_f)
    elif choice == "Accounts":
        _section_accounts(intel, orders_f)
    elif choice == "Compare Lab":
        _section_compare(intel)
    else:
        _section_quality(intel)


# --------------------------------------------------------------------------------------
def _section_momentum(intel: Intel) -> None:
    _scope_note("Company-level section: uses the full dataset and ignores the sidebar filters.")
    pr = intel.projection
    res = intel.res

    st.subheader("Quarterly results")
    c1, c2 = st.columns(2)
    with c1:
        show(co.fig_deliveries_revenue(intel), "lab_dr")
    with c2:
        show(co.fig_profit_quarterly(intel), "lab_profit")
    c3, c4 = st.columns(2)
    with c3:
        show(co.fig_margins_quarterly(intel), "lab_margin")
    with c4:
        show(co.fig_seasonality(intel), "lab_season")
    cols = ["label", "deliveries_mw", "revenue_cr", "ebitda_cr", "ebitda_margin", "pat_cr", "order_book_mw", "new_orders_mw", "implied_orders_mw", "cover_years", "deliveries_yoy", "revenue_yoy", "ltm_deliveries_mw", "ltm_revenue_cr", "ltm_ebitda_margin"]
    table_view(res[cols].rename(columns={"label": "Quarter"}).set_index("Quarter").round(3), "Data table: quarterly results (INR crore, MW)")
    notes = res[res["note"].astype(str).str.len() > 0][["label", "note"]].rename(columns={"label": "Quarter", "note": "Note"})
    if len(notes):
        with st.expander("Notes on individual quarters"):
            st.dataframe(notes, width="stretch", hide_index=True)

    st.subheader("Order book and order inflow")
    c5, c6 = st.columns(2)
    with c5:
        show(co.fig_order_book(intel), "lab_ob")
    with c6:
        show(co.fig_announced_fy(intel), "lab_annfy")
    fq = intel.ann_fq.copy()
    fq["announced_vs_implied"] = fq["announced_vs_implied"].round(2)
    table_view(fq, "Data table: announced MW against the order-book roll-forward, by fiscal quarter")
    ann = intel.ann_fy
    table_view(ann.round(2), "Data table: announced MW by fiscal year")
    st.caption(
        "Implied inflow rests on order-book figures rounded to 0.1 GW (and one aggregator quotes a different Q1 FY27 figure), so a quarter can be off by about 100 MW. "
        "Announcements are dated by press release and can lag the booking."
    )

    st.subheader("Fiscal-year arithmetic")
    if pr:
        with st.expander("Working: seasonality scale-up and the margin guidance", expanded=True):
            fyn = pr["fy"]
            rows = [
                (f"Deliveries, first {pr['quarters_reported']} quarter(s)", mwf(pr["deliveries_ytd"]), f"same quarter(s) last year: {mwf(pr['deliveries_prev_ytd'])}; last year's full year: {mwf(pr['deliveries_prev_full'])}"),
                ("Share of last year's deliveries in those quarters", pc(pr["season_share_deliveries"], 1), "from the complete previous fiscal year"),
                (f"{_fy(fyn)} deliveries if the pattern repeats", mwf(pr["deliveries_scaled"]), f"{pc(pr['deliveries_scaled_growth'], signed=True)} vs {_fy(fyn - 1)}"),
                (f"{_fy(fyn)} revenue if the pattern repeats", cr(pr["revenue_scaled"]), f"{pc(pr['revenue_scaled_growth'], signed=True)} vs {_fy(fyn - 1)} ({cr(pr['revenue_prev_full'])})"),
            ]
            g = pr["guidance"].get("ebitda_margin")
            if g and pr.get("margin_needed_remaining"):
                rows.append((f"{_fy(fyn)} EBITDA at the guided {g[0]:.0%}-{g[1]:.0%} margin", f"{cr(pr['ebitda_needed_full_year'][0])} - {cr(pr['ebitda_needed_full_year'][1])}", f"EBITDA to date {cr(pr['ebitda_ytd'])}"))
                rows.append(("Margin the remaining quarters must average", f"{pr['margin_needed_remaining'][0]:.1%} - {pr['margin_needed_remaining'][1]:.1%}", "on the remaining scaled revenue"))
            st.dataframe(pd.DataFrame(rows, columns=["Item", "Value", "Basis"]), width="stretch", hide_index=True)
            st.caption(f"Guidance as of: {pr['guidance'].get('as_of', 'n/a')}. Suzlon gives no revenue or delivery guidance in the sources used. One complete year of quarterly history makes this an illustration, not a forecast.")

    st.subheader("Announced orders by fiscal year")
    show(co.fig_cumulative_curves(intel, height=480, width_hint=1150), "lab_cum")
    qe = intel.qe_overall
    st.caption(
        f"Timing: {pc(qe['mw_share'])} of announced MW falls in the last {qe['window_days']} days of a calendar quarter and {pc(qe['early_mw_share'])} in the first {qe['window_days']} "
        f"(an even spread gives {pc(qe['expected_if_uniform'])} each); {qe['orders']} orders over {qe['years']} years."
    )

    st.subheader("Fiscal-year economics")
    if intel.econ.empty:
        st.info("Economy data not available.")
        return
    c7, c8 = st.columns(2)
    with c7:
        show(co.fig_revenue_fx(intel), "lab_rev")
    with c8:
        show(co.fig_fx_effect(intel), "lab_fx")
    c9, c10 = st.columns(2)
    with c9:
        show(co.fig_order_book_fy(intel), "lab_obfy")
    with c10:
        show(co.fig_staff(intel), "lab_staff")
    cols_view = ["revenue_cr", "revenue_eur_m", "fx_eur_inr", "revenue_growth_inr", "revenue_growth_eur", "fx_effect_pp", "deliveries_mw", "ebitda_cr", "ebitda_margin", "pat_cr", "order_book_mw", "employees", "staff_cost_cr", "staff_cost_share", "revenue_per_employee_lakh"]
    table_view(intel.econ[[c for c in cols_view if c in intel.econ]].dropna(how="all").round(3), "Data table: derived economics by fiscal year")
    st.caption("Staff cost is treated as INR crore (the workbook labels it M EUR, which cannot be right). EUR revenue uses the calendar-year average rate of the fiscal-year label.")


# --------------------------------------------------------------------------------------
def _section_structure(intel: Intel, orders_f: pd.DataFrame, platforms_f: pd.DataFrame) -> None:
    _scope_note("This section respects the sidebar filters (year range, state, customer, platform, minimum MW). It covers announced orders only.")
    o = prepare_orders(orders_f)
    p = prepare_platforms(platforms_f)
    if o.empty:
        st.info("No orders after filtering.")
        return
    as_of = intel.as_of

    st.subheader("Order size and lumpiness")
    conc = structure.concentration_by_year(o, as_of)
    mode = st.radio("Size-class view", ["Absolute MW", "Share of MW"], horizontal=True, key="str_size_mode")
    c1, c2 = st.columns(2)
    with c1:
        show(cs.fig_top_share(conc), "str_top")
    with c2:
        show(cs.fig_size_class_mix(o, share=(mode == "Share of MW")), "str_size")
    st.markdown("**Largest orders in scope**")
    st.dataframe(structure.largest_orders(o, 15), width="stretch", hide_index=True)
    table_view(conc[["orders", "mw", "median_mw", "top1_share", "top5_share", "top10_share", "mega_orders", "mega_share", "giga_orders"]].round(3), "Data table: concentration by year")
    st.caption(f"Mega orders are {MEGA_MW:,.0f} MW or more; jumbo orders {GIGA_MW:,.0f} MW or more. Years without listed orders (2020-2021) do not appear.")

    st.subheader("Product mix")
    mix = structure.mix_by_year(p)
    if mix.empty:
        st.info("No platform-level rows for the current filters.")
    else:
        c3, c4 = st.columns(2)
        with c3:
            show(cs.fig_rating_mix(structure.rating_bucket_mix(p)), "str_ratingmix")
        with c4:
            show(cs.fig_series_mix(structure.series_mix(p)), "str_series")
        show(cs.fig_rating_rotor(mix), "str_ratingrotor")
        years = sorted(int(y) for y in p.loc[p["slot_mw"].fillna(0) > 0, "order_year"].unique())
        pick = st.selectbox("Platforms ordered in", years, index=len(years) - 1, key="str_plat_year")
        pm = structure.platform_mw(p, int(pick), 12)
        if len(pm):
            show(cs.fig_platform_mw(pm, f"Platforms by ordered MW, {pick}"), "str_platforms")
        lead = structure.leading_platforms(p, 3)
        if not lead.empty:
            lt = lead.pivot(index="year", columns="rank", values="platform").rename(columns=lambda r: f"#{r} platform")
            sh = lead.pivot(index="year", columns="rank", values="share").rename(columns=lambda r: f"#{r} share")
            tbl = pd.concat([lt, sh.map(lambda v: pc(v))], axis=1)
            tbl = tbl[[c for r in (1, 2, 3) for c in (f"#{r} platform", f"#{r} share") if c in tbl.columns]]
            st.markdown("**Leading platforms by order year** (share of platform-mapped MW)")
            st.dataframe(tbl.sort_index(ascending=False), width="stretch")
        st.caption("Series are classified from the platform name: S95-S111 (older 2 MW), S120 (2.1 MW), S133/S144 (3 MW class) and the new S175 (5 MW).")
        table_view(structure.series_mix(p).round(3), "Data table: product series share by order year")

    st.subheader("Geography (Indian states)")
    window = st.radio("Compare", ["Last 12 months vs the 12 before", "Last full calendar year vs the year before"], horizontal=True, key="str_geo_window")
    if window.startswith("Last 12"):
        cur = (as_of - pd.DateOffset(years=1), as_of)
        prior = (as_of - pd.DateOffset(years=2), as_of - pd.DateOffset(years=1))
        title = f"State movers: last 12 months vs prior 12 months (to {as_of:%d %b %Y})"
    else:
        y = as_of.year - 1
        cur = (pd.Timestamp(y - 1, 12, 31), pd.Timestamp(y, 12, 31))
        prior = (pd.Timestamp(y - 2, 12, 31), pd.Timestamp(y - 1, 12, 31))
        title = f"State movers: {y} vs {y - 1}"
    pcmp = structure.period_compare(o, cur, prior)
    c5, c6 = st.columns([3, 2])
    with c5:
        if pcmp["delta_mw"].abs().sum() == 0:
            st.info("No state-level orders in these windows for the current filters.")
        else:
            show(cs.fig_diverging(pcmp["delta_mw"], 10, title), "str_movers")
    with c6:
        show(cs.fig_state_mix(o), "str_statemix")
    table_view(pcmp.sort_values("delta_mw", ascending=False).round(3), "Data table: state movers")
    c7, c8 = st.columns(2)
    markets = structure.market_status(o, as_of)
    with c7:
        show(cs.fig_breadth(conc), "str_breadth")
    with c8:
        if not markets.empty:
            show(cs.fig_market_status(markets, 16), "str_markets")
    if not markets.empty:
        counts = markets["status"].value_counts()
        st.caption("State status by months since the last order: Active <= 12, Cooling 13-36, Dormant > 36; Emerging = first order within the last 5 years. " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ". Orders without a state are excluded.")
        table_view(markets.round(1), "Data table: state lifecycle")


# --------------------------------------------------------------------------------------
def _section_accounts(intel: Intel, orders_f: pd.DataFrame) -> None:
    _scope_note("This section respects the sidebar filters. Customer names are grouped across spellings (for example five Tata Power and Jindal variants); customers are unknown for part of the older list.")
    o = prepare_orders(orders_f)
    if o.empty:
        st.info("No orders after filtering.")
        return
    as_of = intel.as_of
    radar = structure.account_radar(o, as_of)
    if radar.empty:
        st.info("No disclosed customers in the filtered data.")
        return
    min_mw = st.slider("Minimum lifetime MW for an account to appear", 50, 1500, 300, step=50, key="acc_min_mw")
    key_accounts = radar[(radar["lifetime_mw"] >= min_mw) & radar["repeat_buyer"]]
    summ = structure.account_status_summary(radar, float(min_mw), repeat_only=True)
    m = st.columns(4)
    for col, status in zip(m[:3], ["Active", "Cooling", "Dormant"]):
        n = int(summ.loc[status, "accounts"]) if status in summ.index else 0
        mw = float(summ.loc[status, "lifetime_mw"]) if status in summ.index else 0.0
        col.metric(f"{status} repeat accounts", f"{n}", f"{mw / 1000:.1f} GW lifetime", delta_color="off", delta_arrow="off")
    psu = float(o.loc[o["customer_type"] == "PSU", "size_mw"].sum() / max(o["size_mw"].sum(), 1))
    m[3].metric("PSU share of MW", pc(psu), "NTPC, GAIL, oil & gas PSUs", delta_color="off", delta_arrow="off")
    show(cs.fig_account_radar(radar, float(min_mw)), "acc_radar")
    st.caption("Status by time since the last announced order: Active <= 12 months, Cooling 12-24, Dormant > 24. Bubble size reflects the number of orders; only identified customers are included.")

    c1, c2 = st.columns([2, 3])
    with c1:
        show(cs.fig_diverging(radar.set_index("customer")["ltm_delta_mw"], 8, "Account movers: last 12 months vs prior 12 months", height=520), "acc_movers")
    with c2:
        st.markdown("**Re-engagement watchlist** - repeat accounts that have gone quiet")
        status_pick = st.multiselect("Status", ["Cooling", "Dormant", "Active"], default=["Cooling", "Dormant"], key="acc_status_pick")
        wl = key_accounts[key_accounts["status"].isin(status_pick)].copy().sort_values("lifetime_mw", ascending=False)
        view = wl[["customer", "status", "orders", "lifetime_mw", "last_order", "days_since_last", "median_gap_days", "top_country"]].rename(
            columns={"customer": "Customer", "status": "Status", "orders": "Orders", "lifetime_mw": "Lifetime MW", "last_order": "Last order", "days_since_last": "Days since",
                     "median_gap_days": "Typical gap (days)", "top_country": "Main state"}
        )
        st.dataframe(view.round(0), width="stretch", hide_index=True, height=470)
        _csv_button(view, "Download watchlist (CSV)", "suzlon_account_watchlist.csv", "acc_dl")

    st.subheader("Customer type")
    typ = o.groupby(["fiscal_year", "customer_type"])["size_mw"].sum().unstack(fill_value=0.0)
    if not typ.empty:
        share = typ.div(typ.sum(axis=1), axis=0)
        table_view(share.round(3), "Data table: share of announced MW by customer type and fiscal year")
        st.caption("PSU = NTPC Green Energy, GAIL, Oil India, IOCL, HPCL, NALCO, Tehri Hydro and Gujarat Industries Power. Suzlon itself reports that most of its order book comes from PSU and C&I customers.")


# --------------------------------------------------------------------------------------
def _section_compare(intel: Intel) -> None:
    _scope_note("Head-to-head comparison uses the full dataset and ignores the sidebar filters.")
    o, p, as_of = intel.orders, intel.platforms, intel.as_of
    st.subheader("Compare Lab")
    dim = st.radio("Compare", structure.COMPARE_DIMENSIONS, horizontal=True, key="cmp_dim")
    options = structure.entity_options(o, p, dim)
    if len(options) < 2:
        st.info("Not enough entities to compare.")
        return
    ca, cb = st.columns(2)
    a = ca.selectbox("Side A", options, index=0, key=f"cmp_a_{dim}")
    b = cb.selectbox("Side B", options, index=1, key=f"cmp_b_{dim}")
    pa = structure.entity_profile(o, p, dim, a, as_of)
    pb = structure.entity_profile(o, p, dim, b, as_of)

    def fmt(profile: dict) -> dict[str, str]:
        return {
            "Announced MW": f"{profile['mw']:,.0f}",
            "Share of total MW": pc(profile["share_of_total"], 1),
            "Orders": f"{profile['orders']:,}",
            "Average order (MW)": f"{profile['avg_order_mw']:,.0f}",
            "Largest order (MW)": f"{profile['largest_order_mw']:,.0f}",
            "Last 12 months (MW)": f"{profile['ltm_mw']:,.0f}",
            "Prior 12 months (MW)": f"{profile['prior_ltm_mw']:,.0f}",
            "12-month change": pc(profile["ltm_growth"], 0, signed=True),
            "Share on 3 MW-class or larger platforms": pc(profile["three_mw_plus_share"]),
            "PSU share of MW": pc(profile["psu_share"]),
            "Avg turbine rating (MW)": "n/a" if pd.isna(profile["avg_rating_mw"]) else f"{profile['avg_rating_mw']:.2f}",
            "Avg rotor (m)": "n/a" if pd.isna(profile["avg_rotor_m"]) else f"{profile['avg_rotor_m']:.0f}",
            "First order": str(profile["first_order"]),
            "Last order": str(profile["last_order"]),
            "Active order years": f"{profile['active_years']}",
            "States": f"{profile['states']}",
            "Named customers": f"{profile['customers']}",
        }

    table = pd.DataFrame({a: fmt(pa), b: fmt(pb)})
    table.index.name = "Metric"
    st.dataframe(table.reset_index(), width="stretch", height=600, hide_index=True, column_config={"Metric": st.column_config.TextColumn("Metric", width="large")})
    c1, c2 = st.columns(2)
    with c1:
        show(cs.fig_compare_yearly(structure.entity_yearly(o, p, dim, a), structure.entity_yearly(o, p, dim, b)), "cmp_yearly")
    with c2:
        by_options = [x for x in ["State", "Customer", "Platform family"] if x != dim]
        by = st.selectbox("Break down by", by_options, index=0, key=f"cmp_by_{dim}")
        show(cs.fig_compare_mix(structure.entity_breakdown(o, p, dim, a, by), structure.entity_breakdown(o, p, dim, b, by), a, b, by), "cmp_mix")
    st.caption("Platform-family comparisons count platform-slot MW; other comparisons count order MW. 'Other' groups the tail beyond the top eight.")


# --------------------------------------------------------------------------------------
SEVERITY_LABEL = {"High": "▲ High", "Medium": "● Medium", "Low": "○ Low", "OK": "✓ OK", "Info": "i Info"}


def _section_quality(intel: Intel) -> None:
    _scope_note("Data-quality section: full dataset, ignoring the sidebar filters.")
    st.subheader("Data quality and reconciliation")
    summary = intel.anomalies.copy()
    m = st.columns(4)
    m[0].metric("High-severity checks", int((summary["Severity"] == "High").sum()), delta_color="off", delta_arrow="off")
    m[1].metric("Medium", int((summary["Severity"] == "Medium").sum()), delta_color="off", delta_arrow="off")
    m[2].metric("Passed / informational", int(summary["Severity"].isin(["OK", "Info"]).sum()), delta_color="off", delta_arrow="off")
    meta = intel.supplement_meta or {}
    m[3].metric("Orders last checked", str(meta.get("orders_checked_through", "n/a")), delta_color="off", delta_arrow="off")
    summary["Severity"] = summary["Severity"].map(lambda s: SEVERITY_LABEL.get(s, s))
    st.table(summary.set_index("Check"))
    if meta.get("orders_check_note"):
        st.caption(meta["orders_check_note"])

    c1, c2 = st.columns(2)
    with c1:
        show(co.fig_announced_fy(intel), "dq_ann")
    with c2:
        show(cs.fig_completeness_heatmap(intel.completeness), "dq_complete")
    if intel.results:
        with st.expander("Quarterly results used"):
            st.dataframe(intel.res[["label", "deliveries_mw", "revenue_cr", "ebitda_cr", "pat_cr", "order_book_mw", "new_orders_mw", "basis"]].rename(columns={"label": "Quarter"}), width="stretch", hide_index=True)
            st.caption(f"Source: {intel.results['source']} (retrieved {intel.results['retrieved']}). {intel.results['notes']}")
    details = quality.anomaly_rows(intel.orders)
    if details:
        st.markdown("**Record-level detail**")
        for name, frame in details.items():
            with st.expander(f"{name} ({len(frame)})"):
                st.dataframe(frame, width="stretch", hide_index=True)
    with st.expander("Definitions and method notes"):
        st.markdown(
            "- **Fiscal year**: April-March (FY27 = April 2026 - March 2027); Q1 = April-June. Calendar-year charts of announced MW say so.\n"
            "- **Announced MW**: order sizes from the yearly sheets and press releases (turbines x rated MW), dated by announcement; states come from the order text.\n"
            "- **Implied order inflow**: closing order book - opening order book + deliveries; order books are rounded to 0.1 GW.\n"
            f"- **Mega / jumbo orders**: {MEGA_MW:,.0f} MW and above / {GIGA_MW:,.0f} MW and above.\n"
            "- **Customers**: spellings are grouped (for example TPREL and Tata Power Renewable); PSU = public-sector buyers.\n"
            "- **EUR conversion**: INR crore x 10 / average EUR/INR of the calendar year of the fiscal-year label (ECB reference rates via Frankfurter).\n"
            "- **Seasonality arithmetic**: not a forecast; see the working on the Momentum & Outlook section."
        )
