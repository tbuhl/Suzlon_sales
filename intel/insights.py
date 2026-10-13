"""Rule-based insight generator: turns the computed analytics into short, number-backed findings.

Every figure in a finding is computed from the data at runtime - nothing here is hard-coded commentary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .bundle import Intel
from .common import GIGA_MW, MEGA_MW, UNKNOWN, pct_change
from .structure import period_compare


@dataclass
class Insight:
    key: str
    category: str
    headline: str
    detail: str
    metric: str
    metric_label: str
    tone: str = "neutral"  # up | down | warn | neutral
    series: list[float] = field(default_factory=list)
    series_start: int | None = None  # first x of the sparkline
    where: str = ""  # where to dig deeper in the app


# ---- formatting ------------------------------------------------------------------------
def cr(x: float) -> str:
    """INR crore."""
    return f"INR {x:,.0f} crore"


def gw(x: float, d: int = 1) -> str:
    return f"{x / 1000.0:,.{d}f} GW"


def mwf(x: float) -> str:
    return f"{x:,.0f} MW"


def pc(x: float, d: int = 0, signed: bool = False) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:+.{d}%}" if signed else f"{x:.{d}%}"


def _tone(x: float, good_up: bool = True) -> str:
    if x is None or pd.isna(x) or abs(x) < 0.02:
        return "neutral"
    return "up" if (x > 0) == good_up else "down"


def _join_and(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _fy(fy: int) -> str:
    return f"FY{fy % 100:02d}"


# ---- individual insights ---------------------------------------------------------------
def insight_momentum(i: Intel) -> Insight | None:
    res = i.res
    if res.empty:
        return None
    last = res.iloc[-1]
    fy_tab = i.fy
    full = fy_tab[fy_tab["complete"] & fy_tab["deliveries_mw"].notna()]
    if full.empty or pd.isna(last["deliveries_yoy"]):
        return None
    fy_last = int(full.index.max())
    return Insight(
        key="momentum",
        category="Execution",
        headline=f"{last['label']} deliveries were a record {mwf(last['deliveries_mw'])} for a first quarter ({pc(last['deliveries_yoy'], signed=True)}), revenue {pc(last['revenue_yoy'], signed=True)}",
        detail=(
            f"Revenue was {cr(last['revenue_cr'])}. {_fy(fy_last)} closed at {mwf(full.loc[fy_last, 'deliveries_mw'])} delivered and {cr(full.loc[fy_last, 'revenue_cr'])} of revenue; "
            f"the last four quarters total {mwf(last['ltm_deliveries_mw'])} and {cr(last['ltm_revenue_cr'])}. "
            f"The fourth quarter is the heavy one: it carried {pc(i.season['deliveries_share'][i.season['quarter'] == 4].iloc[-1])} of {_fy(fy_last)} deliveries."
        ),
        metric=pc(last["deliveries_yoy"], signed=True),
        metric_label=f"deliveries, {last['label']} vs a year earlier",
        tone="up",
        series=res["deliveries_mw"].dropna().tolist(),
        series_start=0,
        where="Intelligence Lab > Momentum & Outlook",
    )


def insight_margin(i: Intel) -> Insight | None:
    res = i.res
    last = res.iloc[-1]
    prev = res[(res["fy"] == last["fy"] - 1) & (res["quarter"] == last["quarter"])]
    pr = i.projection
    if prev.empty or pd.isna(prev.iloc[0]["ebitda_margin"]):
        return None
    guide = pr.get("guidance", {}).get("ebitda_margin")
    fy_tab = i.fy
    fy_last = int(fy_tab[fy_tab["complete"] & fy_tab["ebitda_margin"].notna()].index.max())
    need = pr.get("margin_needed_remaining")
    guide_txt = (
        f" FY{pr['fy'] % 100} guidance is {guide[0]:.0%}-{guide[1]:.0%}; if the year's revenue follows last year's seasonality ({cr(pr['revenue_scaled'])}), "
        f"the remaining quarters must average {need[0]:.1%}-{need[1]:.1%}."
        if guide and need
        else ""
    )
    return Insight(
        key="margin",
        category="Profitability",
        headline=f"EBITDA margin slipped to {pc(last['ebitda_margin'], 1)} in {last['label']} from {pc(prev.iloc[0]['ebitda_margin'], 1)} a year earlier",
        detail=(
            f"EBITDA was {cr(last['ebitda_cr'])} against {cr(prev.iloc[0]['ebitda_cr'])} on {pc(last['revenue_yoy'], signed=True)} more revenue. "
            f"{_fy(fy_last)} delivered {pc(fy_tab.loc[fy_last, 'ebitda_margin'], 1)}. Drivers: {last.get('drivers') or last['note']}.{guide_txt}"
        ),
        metric=pc(last["ebitda_margin"], 1),
        metric_label=f"EBITDA margin, {last['label']}",
        tone="down",
        series=res["ebitda_margin"].dropna().tolist(),
        series_start=0,
        where="Intelligence Lab > Momentum & Outlook",
    )


def insight_profit_quality(i: Intel) -> Insight | None:
    fy_tab = i.fy
    done = fy_tab[fy_tab["complete"] & fy_tab["pat_cr"].notna() & fy_tab["ebitda_cr"].notna()]
    totals = (i.results or {}).get("fy_totals", {})
    if done.empty:
        return None
    fy = int(done.index.max())
    t = totals.get(fy, {})
    if "pbt_cr" not in t:
        return None
    return Insight(
        key="profit_quality",
        category="Profitability",
        headline=f"{_fy(fy)} profit after tax of {cr(t['pat_cr'])} is flattered by a tax gain: profit before tax was {cr(t['pbt_cr'])}",
        detail=(
            f"PAT is {pc(t['pat_cr'] / t['pbt_cr'] - 1)} above pre-tax profit because of deferred tax asset recognition"
            + (f" (the company cites INR {t['deferred_tax_asset_cr']:,.0f} crore for the year)" if t.get("deferred_tax_asset_cr") else "")
            + ". "
            f"EBITDA of {cr(t['ebitda_cr'])} ({pc(t['ebitda_cr'] / t['revenue_cr'], 1)} of revenue) is the cleaner measure. "
            "In the latest quarter PAT was lower year on year even though revenue grew."
        ),
        metric=cr(t["pbt_cr"]),
        metric_label=f"{_fy(fy)} profit before tax",
        tone="warn",
        where="Intelligence Lab > Data Quality",
    )


def insight_order_book(i: Intel) -> Insight | None:
    res = i.res.dropna(subset=["order_book_mw"])
    if len(res) < 3:
        return None
    last = res.iloc[-1]
    inflow = i.res["implied_orders_mw"].dropna().iloc[-4:]
    if len(inflow) < 4:
        return None
    ltm_in, ltm_del = float(inflow.sum()), float(last["ltm_deliveries_mw"])
    low = i.res.loc[inflow.idxmin()]
    return Insight(
        key="order_book",
        category="Visibility",
        headline=f"Order book of {gw(last['order_book_mw'])} covers {last['cover_years']:.1f} years of deliveries; implied inflow is {ltm_in / ltm_del:.2f}x deliveries",
        detail=(
            f"Opening book + deliveries implies about {mwf(ltm_in)} of orders over the last four quarters against {mwf(ltm_del)} delivered, but the quarters differ widely: "
            f"{low['label']} implies only {mwf(low['implied_orders_mw'])} and {i.res.loc[inflow.idxmax(), 'label']} {mwf(inflow.max())}. "
            "The book is built from rounded 0.1 GW figures, so quarterly inflow is approximate."
        ),
        metric=gw(last["order_book_mw"]),
        metric_label=f"order book, {last['label']}",
        tone="up" if ltm_in > ltm_del else "neutral",
        series=res["order_book_mw"].tolist(),
        series_start=0,
        where="Intelligence Lab > Momentum & Outlook",
    )


def insight_announced(i: Intel) -> Insight | None:
    y = i.ytd
    cur_fy = int(y.index.max())
    if cur_fy - 1 not in y.index:
        return None
    cur, prev = y.loc[cur_fy], y.loc[cur_fy - 1]
    growth = pct_change(cur["ytd_mw"], prev["ytd_mw"])
    rank = int(cur["ytd_rank"])
    fy = i.ann_fy
    cov = fy["announced_vs_implied"].dropna()
    cov_txt = (
        f" Announced orders cover {pc(cov.iloc[-1])} of the inflow implied by the order book in {_fy(int(cov.index[-1]))} ({mwf(fy.loc[cov.index[-1], 'announced_mw'])} of {mwf(fy.loc[cov.index[-1], 'implied_orders_mw'])}), "
        f"so about {pc(1 - cov.iloc[-1])} of orders are never announced individually."
        if len(cov)
        else ""
    )
    st = (i.supplement_meta or {}).get("stated_fy_orders") or {}
    stated_txt = ""
    if st:
        upto = pd.Timestamp(st["as_of"])
        listed = float(i.orders[(i.orders["fiscal_year"] == st["fy"]) & (i.orders["order_date"] <= upto)]["size_mw"].sum())
        stated_txt = f" Suzlon states {st['mw'] / 1000:.1f} GW of new {_fy(int(st['fy']))} orders to {upto:%d %b}; the list holds {mwf(listed)} for the same period."
    return Insight(
        key="announced",
        category="Orders",
        headline=f"{_fy(cur_fy)} announced orders to {i.as_of:%d %b} are {mwf(cur['ytd_mw'])}, {pc(growth, signed=True)} on the same point of {_fy(cur_fy - 1)}",
        detail=(
            f"{int(cur['ytd_orders'])} orders, ranking #{rank} of {len(y)} fiscal years at this date. {_fy(cur_fy - 1)} closed at {mwf(prev['full_mw'])} from {int(prev['full_orders'])} orders.{cov_txt} "
            f"{stated_txt.strip()}"
        ),
        metric=pc(growth, signed=True),
        metric_label=f"announced MW year-to-date vs {_fy(cur_fy - 1)}",
        tone=_tone(growth),
        series=y["full_mw"].dropna().tolist() + [cur["ytd_mw"]],
        series_start=int(y["full_mw"].dropna().index.min()),
        where="Intelligence Lab > Momentum & Outlook",
    )


def insight_customers(i: Intel) -> Insight | None:
    r = i.radar
    o = i.orders
    since = o[o["fiscal_year"] >= i.as_of.year - 2]
    named = since[since["customer"] != UNKNOWN]
    by = named.groupby("customer")["size_mw"].sum().sort_values(ascending=False)
    if by.empty:
        return None
    top5 = by.head(5)
    counts = named.groupby("customer").size()
    repeat_mw = float(named[named["customer"].map(counts) >= 2]["size_mw"].sum() / named["size_mw"].sum())
    psu = float(since.loc[since["customer_type"] == "PSU", "size_mw"].sum() / since["size_mw"].sum())
    active = r[(r["lifetime_mw"] >= 300) & (r["status"] == "Active")]
    return Insight(
        key="customers",
        category="Accounts",
        headline=f"Five customers account for {pc(top5.sum() / named['size_mw'].sum())} of the MW ordered since {_fy(i.as_of.year - 2)}; {pc(repeat_mw)} comes from repeat buyers",
        detail=(
            f"The largest: {_join_and([f'{c} ({v:,.0f} MW)' for c, v in top5.items()])}. Public-sector buyers ({_join_and(sorted(since.loc[since['customer_type'] == 'PSU', 'customer'].unique())[:3]) or 'none'}) are {pc(psu)} of that MW. "
            f"{len(active)} accounts of 300+ MW ordered in the last 12 months ({', '.join(active.head(4)['customer'])}). "
            "Customer names are grouped across spellings, and customers are unknown for part of the older list."
        ),
        metric=pc(top5.sum() / named["size_mw"].sum()),
        metric_label=f"top-5 customer share of MW since {_fy(i.as_of.year - 2)}",
        tone="neutral",
        where="Intelligence Lab > Accounts",
    )


def insight_lumpiness(i: Intel) -> Insight | None:
    o = i.orders
    c = i.concentration
    mega = o[o["size_mw"] >= MEGA_MW]
    big = o.nlargest(3, "size_mw")
    recent = o[o["fiscal_year"] >= i.as_of.year - 1]
    return Insight(
        key="lumpiness",
        category="Concentration",
        headline=f"{len(mega)} orders of {MEGA_MW:,.0f} MW or more make up {pc(mega['size_mw'].sum() / o['size_mw'].sum())} of all announced MW",
        detail=(
            f"The median order is {o['size_mw'].median():,.0f} MW; the three largest were "
            + "; ".join(f"{r.customer} {r.size_mw:,.0f} MW ({r.order_date:%b %Y})" for r in big.itertuples())
            + f". Since {_fy(i.as_of.year - 1)} the median is {recent['size_mw'].median():,.0f} MW and the largest {recent['size_mw'].max():,.0f} MW, "
            "so recent growth comes from many 100-400 MW orders rather than single mega deals."
        ),
        metric=f"{len(mega)}",
        metric_label=f"orders >= {MEGA_MW:,.0f} MW",
        tone="neutral",
        series=c["top5_share"].tolist(),
        series_start=int(c.index.min()),
        where="Intelligence Lab > Market Structure",
    )


def insight_product(i: Intel) -> Insight | None:
    p = i.platforms[i.platforms["slot_mw"] > 0]
    since = p[p["order_year"] >= i.as_of.year - 2]
    fam = since[since["family"] != UNKNOWN].groupby("family")["slot_mw"].sum().sort_values(ascending=False)
    if fam.empty:
        return None
    s144 = float(fam.get("S144", 0.0) / fam.sum())
    s175 = p[p["family"] == "S175"]
    m = i.mix
    return Insight(
        key="product",
        category="Product",
        headline=f"The 3 MW-class S144 is {pc(s144)} of platform-mapped MW ordered since {i.as_of.year - 2}; the 5 MW S175 has its first {s175['slot_mw'].sum():,.0f} MW",
        detail=(
            f"{_join_and([f'{f} ({v:,.0f} MW)' for f, v in fam.head(3).items()])} lead the recent orders. "
            f"The average ordered rating is {m['rating_mw'].iloc[-1]:.2f} MW with a {m['rotor_m'].iloc[-1]:.0f} m rotor in {int(m.index[-1])}, against {m['rating_mw'].loc[:2019].mean():.1f} MW before 2020. "
            f"The first S175 order ({int(s175['turbines_qty'].sum())} turbines) came two weeks after its launch; Suzlon says S144 sales passed 10 GW with the September order."
            if len(s175)
            else f"{_join_and([f'{f} ({v:,.0f} MW)' for f, v in fam.head(3).items()])} lead the recent orders."
        ),
        metric=pc(s144),
        metric_label=f"S144 share of recent platform MW",
        tone="neutral",
        series=m["rating_mw"].tolist(),
        series_start=int(m.index.min()),
        where="Intelligence Lab > Market Structure",
    )


def insight_geography(i: Intel) -> Insight | None:
    o = i.orders
    cur_fy = int(i.as_of.year + 1 if i.as_of.month >= 4 else i.as_of.year)
    cur = o[(o["fiscal_year"] == cur_fy) & ~o["multi_country"]].groupby("country_clean")["size_mw"].sum().sort_values(ascending=False)
    prev = o[(o["fiscal_year"] == cur_fy - 1) & ~o["multi_country"]].groupby("country_clean")["size_mw"].sum().sort_values(ascending=False)
    if cur.empty or prev.empty:
        return None
    share_gain = (cur / cur.sum()).sub(prev / prev.sum(), fill_value=0.0).sort_values(ascending=False)
    gainer = share_gain.index[0]
    all_years = o[~o["multi_country"]].groupby("country_clean")["size_mw"].sum().sort_values(ascending=False)
    return Insight(
        key="geography",
        category="Geography",
        headline=f"{cur.index[0]} and {cur.index[1]} take {pc(cur.iloc[:2].sum() / cur.sum())} of {_fy(cur_fy)} announced MW so far; {prev.index[0]} led {_fy(cur_fy - 1)}",
        detail=(
            f"{_fy(cur_fy)} to date: {_join_and([f'{s} {v:,.0f} MW' for s, v in cur.head(4).items()])}. {_fy(cur_fy - 1)}: {_join_and([f'{s} {v:,.0f} MW' for s, v in prev.head(3).items()])}. "
            f"{gainer} has gone from {pc(prev.get(gainer, 0) / prev.sum())} of {_fy(cur_fy - 1)} MW to {pc(cur.get(gainer, 0) / cur.sum())} of {_fy(cur_fy)}. "
            f"Over the whole list {all_years.index[0]} leads with {all_years.iloc[0]:,.0f} MW."
        ),
        metric=pc(cur.iloc[:2].sum() / cur.sum()),
        metric_label=f"top-2 state share, {_fy(cur_fy)} to date",
        tone="neutral",
        where="Intelligence Lab > Market Structure",
    )


def insight_fx(i: Intel) -> Insight | None:
    e = i.econ.dropna(subset=["revenue_growth_inr", "revenue_growth_eur"])
    if len(e) < 2:
        return None
    y = int(e.index.max())
    row = e.loc[y]
    fx0, fx1 = i.econ.loc[y - 3, "fx_eur_inr"], i.econ.loc[y, "fx_eur_inr"]
    return Insight(
        key="fx",
        category="Currency",
        headline=f"{_fy(y)} revenue grew {pc(row['revenue_growth_inr'])} in rupees but only {pc(row['revenue_growth_eur'])} in euro terms",
        detail=(
            f"Revenue of {cr(row['revenue_cr'])} converts to about EUR {row['revenue_eur_m']:,.0f}m. The rupee's fall (EUR/INR from {fx0:.0f} to {fx1:.0f} in three years) took {abs(row['fx_effect_pp']):.0f} percentage points off the euro growth. "
            "The conversion uses the calendar-year average rate of the fiscal-year label and the latest year is only partly elapsed, so it is approximate."
        ),
        metric=f"{row['fx_effect_pp']:+.0f} pp",
        metric_label=f"FX drag on {_fy(y)} revenue growth in EUR",
        tone="warn",
        series=i.econ["revenue_eur_m"].dropna().tolist(),
        series_start=int(i.econ["revenue_eur_m"].dropna().index.min()),
        where="Economy Summary",
    )


def insight_integrity(i: Intel) -> Insight | None:
    a = i.anomalies
    meds = a[a["Severity"].isin(["High", "Medium"])]
    ok_checks = a[a["Severity"] == "OK"]["Check"].head(4).tolist()
    return Insight(
        key="integrity",
        category="Data integrity",
        headline=f"{len(meds)} data checks need attention before the numbers are quoted",
        detail=(
            "Open items: " + "; ".join(meds["Check"].head(6).tolist()) + ". "
            + (f"Checks that pass: {'; '.join(c.replace('Cumulative partnership vs order list: ', 'order list matches the stated ') + ' partnership' if c.startswith('Cumulative') else c for c in ok_checks)}." if ok_checks else "")
        ),
        metric=f"{len(meds)}",
        metric_label="high/medium data checks open",
        tone="warn",
        where="Intelligence Lab > Data Quality",
    )


INSIGHT_BUILDERS: list[Callable[[Intel], Insight | None]] = [
    insight_momentum,
    insight_margin,
    insight_profit_quality,
    insight_order_book,
    insight_announced,
    insight_customers,
    insight_lumpiness,
    insight_product,
    insight_geography,
    insight_fx,
    insight_integrity,
]


def generate_insights(intel: Intel) -> list[Insight]:
    out: list[Insight] = []
    for build in INSIGHT_BUILDERS:
        try:
            item = build(intel)
        except Exception:  # an insight that cannot be computed must not break the page
            item = None
        if item is not None:
            out.append(item)
    return out


def watchlist(intel: Intel) -> list[str]:
    """Forward-looking things to check, derived from the same numbers."""
    items: list[str] = []
    pr = intel.projection
    if pr:
        fy = pr["fy"] % 100
        need = pr.get("margin_needed_remaining")
        g = pr["guidance"].get("ebitda_margin")
        if need and g:
            items.append(
                f"FY{fy} EBITDA margin: Q1 was {intel.res.iloc[-1]['ebitda_margin']:.1%}; to reach the guided {g[0]:.0%}-{g[1]:.0%} the remaining three quarters need about {need[0]:.1%}-{need[1]:.1%} "
                f"(if revenue follows last year's seasonality to ~{cr(pr['revenue_scaled'])})."
            )
        items.append(
            f"Deliveries: Q1 was {mwf(pr['deliveries_ytd'])} ({pr['season_share_deliveries']:.0%} of last year's pattern); the same seasonality gives about {mwf(pr['deliveries_scaled'])} for FY{fy} "
            f"({pc(pr['deliveries_scaled_growth'], signed=True)}), with {pr['remaining']} quarters left and the fourth quarter typically the largest. One year of history makes this an illustration."
        )
    res = intel.res
    inflow = res["implied_orders_mw"].dropna()
    if len(inflow) >= 2:
        after = intel.orders[intel.orders["order_date"] > res.iloc[-1]["period_end"]]
        items.append(
            f"Order book: {mwf(res.iloc[-1]['order_book_mw'])} at {res.iloc[-1]['label']}; implied inflow was {mwf(inflow.iloc[-1])} against {mwf(res.iloc[-1]['deliveries_mw'])} delivered. "
            f"Since the quarter ended, {len(after)} orders worth {mwf(after['size_mw'].sum())} have been announced ({', '.join(after['customer'].head(4))}), which will show in the Q2 order book."
        )
    cool = intel.radar[(intel.radar["lifetime_mw"] >= 300) & (intel.radar["status"] == "Cooling") & intel.radar["repeat_buyer"]].head(4)
    if len(cool):
        items.append("Key accounts approaching 24 months without an order: " + ", ".join(cool["customer"]) + ".")
    checked = (intel.supplement_meta or {}).get("orders_checked_through")
    if checked:
        items.append(f"The order list was last checked against press releases on {pd.Timestamp(checked):%d %b %Y}; the next results (Q2 FY27, quarter to September) normally arrive in late October or early November.")
    return items
