"""Charts for the Executive Briefing and the Momentum & Outlook section."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import outlook
from .bundle import Intel
from .common import GIGA_MW
from .theme import style_figure, tokens, year_axis


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _bar(t: dict, color: str | None = None) -> dict:
    return dict(color=color or t["blue"], line=dict(color=t["surface"], width=2))


def _line(t: dict, color: str, width: float = 2.4) -> dict:
    return dict(color=color, width=width)


def _y2(t: dict, title: str, fmt: str | None = None) -> dict:
    d = dict(overlaying="y", side="right", showgrid=False, rangemode="tozero", title=dict(text=title, font=dict(color=t["muted"], size=11)))
    if fmt:
        d["tickformat"] = fmt
    return d


def _fy(fy: int) -> str:
    return f"FY{fy % 100:02d}"


# --------------------------------------------------------------------------------------
# Reported quarterly results
# --------------------------------------------------------------------------------------
def fig_deliveries_revenue(intel: Intel, height: int = 440) -> go.Figure:
    """Deliveries (MW) and revenue (INR crore) per fiscal quarter."""
    t = tokens()
    r = intel.res[intel.res["deliveries_mw"].notna()]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=r["label"], y=r["deliveries_mw"], name="Deliveries (MW)", marker=_bar(t), hovertemplate="%{x}: %{y:,.0f} MW delivered<extra></extra>"))
    rr = r[r["revenue_cr"].notna()]
    fig.add_trace(go.Scatter(x=rr["label"], y=rr["revenue_cr"], name="Revenue (INR crore, right axis)", yaxis="y2", mode="lines+markers", line=_line(t, t["orange"]),
                             marker=dict(size=8, line=dict(color=t["surface"], width=2)), hovertemplate="%{x}: INR %{y:,.0f} crore<extra>Revenue</extra>"))
    style_figure(fig, title="Deliveries and revenue per fiscal quarter", height=height, ytitle="MW", hovermode="x unified")
    fig.update_layout(bargap=0.3, yaxis2=_y2(t, "INR crore"))
    fig.update_xaxes(type="category", tickangle=-45)
    return fig


def fig_margins_quarterly(intel: Intel, height: int = 400) -> go.Figure:
    t = tokens()
    r = intel.res.dropna(subset=["ebitda_margin"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["label"], y=r["ebitda_margin"], name="EBITDA margin", mode="lines+markers", line=_line(t, t["blue"]),
                             marker=dict(size=8, line=dict(color=t["surface"], width=2)), hovertemplate="%{x}: %{y:.1%}<extra>EBITDA margin</extra>"))
    g = (intel.results or {}).get("guidance", {}).get("ebitda_margin")
    if g:
        fig.add_hrect(y0=g[0], y1=g[1], fillcolor=rgba(t["aqua"], 0.18), line_width=0, annotation_text=f"FY{(intel.results['guidance'].get('fy', 0)) % 100} guidance {g[0]:.0%}-{g[1]:.0%}",
                      annotation_position="top left", annotation_font=dict(size=10, color=t["ink2"]))
    style_figure(fig, title="EBITDA margin per quarter", height=height, ytitle="Share of revenue", yformat=".0%", legend=False, hovermode="x unified")
    fig.update_xaxes(type="category", tickangle=-45)
    fig.update_yaxes(range=[0.10, 0.22])
    return fig


def fig_profit_quarterly(intel: Intel, height: int = 400) -> go.Figure:
    """EBITDA and PAT per quarter (INR crore): PAT is distorted by deferred-tax items in FY26."""
    t = tokens()
    r = intel.res.dropna(subset=["ebitda_cr"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=r["label"], y=r["ebitda_cr"], name="EBITDA", marker=_bar(t), hovertemplate="%{x}: INR %{y:,.0f} crore<extra>EBITDA</extra>"))
    fig.add_trace(go.Bar(x=r["label"], y=r["pat_cr"], name="PAT (includes deferred-tax items)", marker=_bar(t, t["orange"]), hovertemplate="%{x}: INR %{y:,.0f} crore<extra>PAT</extra>"))
    style_figure(fig, title="EBITDA and profit after tax per quarter (INR crore)", height=height, ytitle="INR crore", hovermode="x unified")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.update_xaxes(type="category", tickangle=-45)
    return fig


def fig_order_book(intel: Intel, height: int = 420) -> go.Figure:
    """Order book (MW) with implied order inflow and deliveries per quarter."""
    t = tokens()
    r = intel.res.dropna(subset=["order_book_mw"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=r["label"], y=r["order_book_mw"], name="Order book (MW)", marker=_bar(t), hovertemplate="%{x}: %{y:,.0f} MW<extra>Order book</extra>"))
    imp = r.dropna(subset=["implied_orders_mw"])
    fig.add_trace(go.Scatter(x=imp["label"], y=imp["implied_orders_mw"], name="Implied order inflow (MW)", mode="lines+markers", line=_line(t, t["orange"]),
                             marker=dict(size=8, line=dict(color=t["surface"], width=2)), hovertemplate="%{x}: %{y:,.0f} MW<extra>Implied inflow</extra>"))
    fig.add_trace(go.Scatter(x=r["label"], y=r["deliveries_mw"], name="Deliveries (MW)", mode="lines+markers", line=_line(t, t["ink"], 2.0),
                             marker=dict(size=7, symbol="diamond-open", line=dict(width=2, color=t["ink"])), hovertemplate="%{x}: %{y:,.0f} MW<extra>Deliveries</extra>"))
    style_figure(fig, title="Order book, implied inflow and deliveries (MW)", height=height, ytitle="MW", hovermode="x unified")
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(type="category", tickangle=-45)
    fig.update_yaxes(rangemode="tozero")
    return fig


def fig_seasonality(intel: Intel, height: int = 380) -> go.Figure:
    t = tokens()
    s = intel.season
    fig = go.Figure()
    if s.empty:
        return style_figure(fig, title="Quarterly share of the fiscal year", height=height)
    for fy, c in zip(sorted(s["fy"].unique()), (t["blue"], t["orange"], t["aqua"])):
        d = s[s["fy"] == fy]
        fig.add_trace(go.Bar(x=[f"Q{q}" for q in d["quarter"]], y=d["deliveries_share"], name=f"Deliveries {_fy(int(fy))}", marker=_bar(t, c), hovertemplate="%{x}: %{y:.0%}<extra>Deliveries</extra>"))
        fig.add_trace(go.Bar(x=[f"Q{q}" for q in d["quarter"]], y=d["revenue_share"], name=f"Revenue {_fy(int(fy))}", marker=_bar(t, t["neutral"]), hovertemplate="%{x}: %{y:.0%}<extra>Revenue</extra>"))
    style_figure(fig, title="Share of the fiscal year delivered in each quarter (complete years)", height=height, ytitle="Share", yformat=".0%", hovermode="x unified")
    fig.update_layout(barmode="group", bargap=0.3)
    return fig


# --------------------------------------------------------------------------------------
# Announced orders (fiscal years)
# --------------------------------------------------------------------------------------
def fig_announced_fy(intel: Intel, first_fy: int = 2016, height: int = 440) -> go.Figure:
    """Announced MW per fiscal year (PSU / other) next to the inflow implied by the order book."""
    t = tokens()
    a = intel.ann_fy.loc[first_fy:]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=a.index, y=a["announced_mw"] - a["psu_mw"], name="Private / IPP / C&I", marker=_bar(t), hovertemplate="%{x}: %{y:,.0f} MW<extra>Private</extra>"))
    fig.add_trace(go.Bar(x=a.index, y=a["psu_mw"], name="PSU buyers", marker=_bar(t, t["orange"]), hovertemplate="%{x}: %{y:,.0f} MW<extra>PSU</extra>"))
    imp = a.dropna(subset=["implied_orders_mw"])
    if len(imp):
        fig.add_trace(go.Scatter(x=imp.index, y=imp["implied_orders_mw"], name="Inflow implied by the order book", mode="markers",
                                 marker=dict(symbol="diamond-open", size=13, color=t["ink"], line=dict(width=2, color=t["ink"])),
                                 hovertemplate="FY%{x}: ~%{y:,.0f} MW implied<extra></extra>"))
    style_figure(fig, title="Announced orders by fiscal year (MW)", height=height, ytitle="MW", hovermode="x unified")
    fig.update_layout(barmode="stack", bargap=0.28)
    year_axis(fig)
    return fig


def fig_cumulative_curves(intel: Intel, first_fy: int = 2016, height: int = 470, width_hint: int = 540) -> go.Figure:
    """Cumulative announced MW by day of the fiscal year (April-March): the running year against every earlier one."""
    t = tokens()
    cur_fy = int(intel.as_of.year + 1 if intel.as_of.month >= 4 else intel.as_of.year)
    curves = outlook.cumulative_curves(intel.orders, intel.as_of, first_fy)
    past = [int(y) for y in sorted(curves["fy"].unique()) if y != cur_fy]
    finals = curves[curves["fy"] != cur_fy].groupby("fy")["cum_mw"].max()
    label_years = set(finals.nlargest(2).index.tolist()) | {cur_fy - 1}
    fig = go.Figure()
    first_gray = True
    for y in past:
        c = curves[curves["fy"] == y]
        prev = bool(y == cur_fy - 1)
        fig.add_trace(go.Scatter(
            x=c["plot_date"], y=c["cum_mw"], mode="lines", name=_fy(y) if prev else f"Earlier years ({_fy(first_fy)}-{_fy(cur_fy - 2)})", legendgroup="prev" if prev else "earlier",
            showlegend=prev or first_gray, line=dict(color=t["orange"] if prev else t["neutral"], width=2.4 if prev else 1.2), opacity=1.0 if prev else 0.55,
            hovertemplate=f"{_fy(y)}: " + "%{y:,.0f} MW at %{x|%d %b}<extra></extra>",
        ))
        if not prev:
            first_gray = False
        if y in label_years:
            fig.add_annotation(x=c["plot_date"].iloc[-1], y=c["cum_mw"].iloc[-1], text=_fy(y), showarrow=False, xanchor="left", xshift=4, font=dict(size=10, color=t["muted"]))
    cur = curves[curves["fy"] == cur_fy]
    fig.add_trace(go.Scatter(x=cur["plot_date"], y=cur["cum_mw"], mode="lines", name=_fy(cur_fy), line=dict(color=t["blue"], width=3.6),
                             hovertemplate=f"{_fy(cur_fy)}: " + "%{y:,.0f} MW at %{x|%d %b}<extra></extra>"))
    big = intel.orders[(intel.orders["fiscal_year"] == cur_fy) & (intel.orders["size_mw"] >= 250)]
    if len(big):
        pts = cur.set_index("date").reindex(big["order_date"].dt.normalize())
        fig.add_trace(go.Scatter(x=pts["plot_date"], y=pts["cum_mw"], mode="markers", name=f"Orders of 250 MW+ in {_fy(cur_fy)}",
                                 marker=dict(size=11, color=t["blue"], line=dict(color=t["surface"], width=2.5), symbol="diamond"),
                                 text=[f"{c} - {m:,.0f} MW" for c, m in zip(big["customer"], big["size_mw"])], hovertemplate="%{text}<br>%{x|%d %b}<extra></extra>"))
    style_figure(fig, title=f"Cumulative announced MW by day of the fiscal year: {_fy(cur_fy)} (to {intel.as_of:%d %b}) vs earlier", height=height, ytitle="Cumulative MW", hovermode="closest", width_hint=width_hint)
    fig.update_xaxes(tickformat="%b", range=[pd.Timestamp("2024-03-25"), pd.Timestamp("2025-04-20")])
    return fig


# --------------------------------------------------------------------------------------
# Fiscal-year economics
# --------------------------------------------------------------------------------------
def fig_revenue_fx(intel: Intel, first_year: int = 2016, height: int = 420) -> go.Figure:
    """Revenue in INR crore and in converted EUR m, with the average EUR/INR rate."""
    t = tokens()
    e = intel.econ.loc[first_year:].dropna(subset=["revenue_cr"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=e.index, y=e["revenue_cr"], name="Revenue (INR crore)", marker=_bar(t), hovertemplate="FY%{x}: INR %{y:,.0f} crore<extra></extra>"))
    ee = e.dropna(subset=["revenue_eur_m"])
    fig.add_trace(go.Scatter(x=ee.index, y=ee["revenue_eur_m"], name="Revenue (EUR m, converted, right axis)", yaxis="y2", mode="lines+markers", line=_line(t, t["orange"]),
                             marker=dict(size=8, line=dict(color=t["surface"], width=2)), hovertemplate="FY%{x}: EUR %{y:,.0f}m<extra></extra>"))
    style_figure(fig, title="Revenue by fiscal year: INR crore and converted EUR m", height=height, ytitle="INR crore", hovermode="x unified")
    fig.update_layout(bargap=0.28, yaxis2=_y2(t, "EUR m"))
    year_axis(fig)
    return fig


def fig_fx_effect(intel: Intel, first_year: int = 2017, height: int = 380) -> go.Figure:
    t = tokens()
    e = intel.econ.loc[first_year:].dropna(subset=["revenue_growth_inr", "revenue_growth_eur"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=e.index, y=e["revenue_growth_inr"], name="Revenue growth in INR", marker=_bar(t), hovertemplate="FY%{x}: %{y:+.0%}<extra>INR</extra>"))
    fig.add_trace(go.Bar(x=e.index, y=e["revenue_growth_eur"], name="Revenue growth in EUR", marker=_bar(t, t["orange"]), hovertemplate="FY%{x}: %{y:+.0%}<extra>EUR</extra>"))
    fig.add_hline(y=0, line=dict(color=t["ink2"], width=1.2))
    style_figure(fig, title="Revenue growth: rupee vs euro terms", height=height, ytitle="Year-on-year", yformat=".0%", hovermode="x unified")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
    year_axis(fig)
    return fig


def fig_order_book_fy(intel: Intel, height: int = 380) -> go.Figure:
    t = tokens()
    e = intel.econ.dropna(subset=["order_book_mw"])
    fig = go.Figure(go.Bar(x=e.index, y=e["order_book_mw"], name="Order book at year-end (MW)", marker=_bar(t), hovertemplate="FY%{x}: %{y:,.0f} MW<extra></extra>"))
    style_figure(fig, title="Order book at fiscal year-end (MW)", height=height, ytitle="MW", legend=False, hovermode="x unified")
    fig.update_layout(bargap=0.3)
    year_axis(fig)
    return fig


def fig_staff(intel: Intel, height: int = 380) -> go.Figure:
    t = tokens()
    e = intel.econ.dropna(subset=["employees"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=e.index, y=e["employees"], name="Employees", marker=_bar(t), hovertemplate="FY%{x}: %{y:,.0f}<extra>Employees</extra>"))
    if e["revenue_per_employee_lakh"].notna().any():
        fig.add_trace(go.Scatter(x=e.index, y=e["revenue_per_employee_lakh"], name="Revenue per employee, INR lakh (right axis)", yaxis="y2", mode="lines+markers", line=_line(t, t["orange"]),
                                 marker=dict(size=8, line=dict(color=t["surface"], width=2)), hovertemplate="FY%{x}: INR %{y:,.0f} lakh<extra></extra>"))
    style_figure(fig, title="Employees and revenue per employee", height=height, ytitle="Employees", hovermode="x unified")
    fig.update_layout(bargap=0.5, yaxis2=_y2(t, "INR lakh"))
    year_axis(fig)
    return fig
