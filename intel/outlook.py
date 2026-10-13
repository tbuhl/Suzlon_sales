"""Momentum, order-book roll-forward, projection and order-timing analytics (pure pandas).

Two order measures are used:
  * announced MW - orders from the yearly sheets and press releases, dated by announcement;
  * implied order inflow - the quarterly order-book roll-forward: closing book - opening book + deliveries.
Suzlon reports deliveries (MW), revenue, EBITDA, PAT and the order book each quarter, but not order intake every quarter,
so the roll-forward is the consistent way to see how much of the inflow is announced order by order.
The fiscal year runs April-March (FY2027 = April 2026 - March 2027; Q1 = April-June).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import (
    GIGA_MW,
    QUARTER_END_WINDOW_DAYS,
    as_of_date,
    fiscal_start,
    pct_change,
)

MIN_RATIO_MW = 200.0  # below this implied inflow a coverage ratio is not meaningful


# --------------------------------------------------------------------------------------
# Quarterly results
# --------------------------------------------------------------------------------------
def results_table(results: dict[str, Any] | None) -> pd.DataFrame:
    """Reported quarterly results with margins, year-on-year changes, rolling sums and the order-book roll-forward."""
    if not results:
        return pd.DataFrame()
    q = results["quarterly"].copy()
    key = list(zip(q["fy"], q["quarter"]))
    pos = {k: i for i, k in enumerate(key)}
    q["ebitda_margin"] = q["ebitda_cr"] / q["revenue_cr"]
    q["pat_margin"] = q["pat_cr"] / q["revenue_cr"]

    def yoy(col: str) -> list[float]:
        out = []
        for fy, qq in key:
            prev = q.loc[pos[(fy - 1, qq)], col] if (fy - 1, qq) in pos else np.nan
            cur = q.loc[pos[(fy, qq)], col]
            out.append(pct_change(cur, prev))
        return out

    q["deliveries_yoy"] = yoy("deliveries_mw")
    q["revenue_yoy"] = yoy("revenue_cr")
    q["ebitda_yoy"] = yoy("ebitda_cr")
    q["pat_yoy"] = yoy("pat_cr")
    # trailing four *consecutive* quarters (NaN when a quarter is missing)
    for col in ("deliveries_mw", "revenue_cr", "ebitda_cr", "pat_cr"):
        vals = []
        for fy, qq in key:
            window = []
            y, k = fy, qq
            for _ in range(4):
                window.append(q.loc[pos[(y, k)], col] if (y, k) in pos else np.nan)
                k -= 1
                if k == 0:
                    y, k = y - 1, 4
            vals.append(float(np.sum(window)) if not np.isnan(window).any() else np.nan)
        q[f"ltm_{col}"] = vals
    q["ltm_ebitda_margin"] = q["ltm_ebitda_cr"] / q["ltm_revenue_cr"]
    q["cover_years"] = q["order_book_mw"] / q["ltm_deliveries_mw"]
    # roll-forward: orders booked = closing book - opening book + deliveries
    implied = []
    for fy, qq in key:
        prev = (fy, qq - 1) if qq > 1 else (fy - 1, 4)
        ob_prev = q.loc[pos[prev], "order_book_mw"] if prev in pos else np.nan
        if np.isnan(ob_prev) and prev[1] == 4:  # fall back to the stated year-end order book
            ob_prev = float(results.get("fy_totals", {}).get(prev[0], {}).get("order_book_mw", np.nan))
        row = q.loc[pos[(fy, qq)]]
        implied.append(row["order_book_mw"] - ob_prev + row["deliveries_mw"])
    q["implied_orders_mw"] = implied
    q["book_to_bill_mw"] = q["implied_orders_mw"] / q["deliveries_mw"]
    return q


def opening_book(results: dict[str, Any] | None, fy: int) -> float:
    """Order book at the start of a fiscal year (MW): the year-end figure stored with the previous year's totals."""
    if not results:
        return float("nan")
    tot = results.get("fy_totals", {}).get(fy - 1, {})
    return float(tot.get("order_book_mw", np.nan))


def fiscal_year_table(res: pd.DataFrame, results: dict[str, Any] | None) -> pd.DataFrame:
    """Fiscal-year deliveries, revenue, EBITDA, PAT (sum of quarters when all four are known, else the stated total)."""
    if res.empty:
        return pd.DataFrame()
    rows = []
    totals = (results or {}).get("fy_totals", {})
    for fy, g in res.groupby("fy"):
        row: dict[str, Any] = {"fy": int(fy), "quarters": int(len(g))}
        for col in ("deliveries_mw", "revenue_cr", "ebitda_cr", "pat_cr"):
            stated = totals.get(int(fy), {}).get(col, np.nan)  # the company's stated total wins over the sum of rounded quarters
            full = g[col].notna().sum() == 4
            row[col] = float(stated) if pd.notna(stated) else (float(g[col].sum()) if full else np.nan)
        ob = g.sort_values("quarter")["order_book_mw"].dropna()
        row["order_book_end"] = float(totals.get(int(fy), {}).get("order_book_mw", ob.iloc[-1] if len(ob) else np.nan)) if len(g) == 4 else float(ob.iloc[-1]) if len(ob) else np.nan
        rows.append(row)
    t = pd.DataFrame(rows).set_index("fy")
    t["ebitda_margin"] = t["ebitda_cr"] / t["revenue_cr"]
    t["pat_margin"] = t["pat_cr"] / t["revenue_cr"]
    t["complete"] = t["quarters"] == 4
    return t


# --------------------------------------------------------------------------------------
# Announced orders (fiscal years)
# --------------------------------------------------------------------------------------
def announced_by_fiscal_quarter(orders: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Announced MW per fiscal quarter next to the order-book roll-forward."""
    if res.empty:
        return pd.DataFrame()
    d = orders[orders["date_known"]]
    key = ["fiscal_year", "fiscal_quarter"]
    tot = d.groupby(key)["size_mw"].sum()
    cnt = d.groupby(key).size()
    out = res[["fy", "quarter", "label", "deliveries_mw", "order_book_mw", "implied_orders_mw", "new_orders_mw"]].copy()
    idx = list(zip(out["fy"], out["quarter"]))
    out["announced_mw"] = [float(tot.get(k, 0.0)) for k in idx]
    out["announced_orders"] = [int(cnt.get(k, 0)) for k in idx]
    out["announced_vs_implied"] = (out["announced_mw"] / out["implied_orders_mw"]).where(out["implied_orders_mw"] >= MIN_RATIO_MW)
    return out


def announced_by_fiscal_year(orders: pd.DataFrame, res: pd.DataFrame, results: dict[str, Any] | None = None) -> pd.DataFrame:
    d = orders[orders["date_known"]]
    t = d.groupby("fiscal_year").agg(announced_mw=("size_mw", "sum"), announced_orders=("size_mw", "size"))
    t["psu_mw"] = d[d["customer_type"] == "PSU"].groupby("fiscal_year")["size_mw"].sum().reindex(t.index).fillna(0.0)
    t.index = t.index.astype(int)
    t.index.name = "fy"
    # implied inflow from the year-end order books and the year's deliveries (complete years with both books known)
    fy_tab = fiscal_year_table(res, results)
    implied = {}
    totals = (results or {}).get("fy_totals", {})
    for fy in t.index:
        end = totals.get(fy, {}).get("order_book_mw", np.nan)
        start = totals.get(fy - 1, {}).get("order_book_mw", np.nan)
        deliv = fy_tab["deliveries_mw"].get(fy, np.nan) if not fy_tab.empty else np.nan
        implied[fy] = end - start + deliv if not (np.isnan(end) or np.isnan(start) or np.isnan(deliv)) else np.nan
    t["implied_orders_mw"] = pd.Series(implied)
    t["announced_vs_implied"] = t["announced_mw"] / t["implied_orders_mw"]
    return t


def ytd_table(orders: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """For each fiscal year: MW announced up to the same day of the fiscal year (YTD), plus the full year."""
    as_of = as_of or as_of_date(orders)
    cur_fy = int(as_of.year + 1 if as_of.month >= 4 else as_of.year)
    elapsed = (as_of - fiscal_start(cur_fy)).days
    rows = []
    for fy in range(int(orders["fiscal_year"].min()), cur_fy + 1):
        start = fiscal_start(fy)
        cut = start + pd.Timedelta(days=elapsed)
        y = orders[orders["fiscal_year"] == fy]
        ytd = y[y["order_date"] <= cut]
        rows.append(
            {
                "fy": fy,
                "ytd_mw": float(ytd["size_mw"].sum()),
                "ytd_orders": int(len(ytd)),
                "ytd_mw_ex_giga": float(ytd.loc[ytd["size_mw"] < GIGA_MW, "size_mw"].sum()),
                "ytd_giga_orders": int((ytd["size_mw"] >= GIGA_MW).sum()),
                "full_mw": float(y["size_mw"].sum()) if fy < cur_fy else np.nan,
                "full_orders": int(len(y)) if fy < cur_fy else np.nan,
            }
        )
    t = pd.DataFrame(rows).set_index("fy")
    t["ytd_share_of_full"] = t["ytd_mw"] / t["full_mw"]
    t["ytd_rank"] = t["ytd_mw"].rank(ascending=False, method="min")
    return t


def ltm_summary(orders: pd.DataFrame, res: pd.DataFrame | None = None, as_of: pd.Timestamp | None = None) -> dict[str, Any]:
    """Last twelve months versus the twelve before (announced), plus the latest four reported quarters versus the four before."""
    as_of = as_of or as_of_date(orders)
    start = as_of - pd.DateOffset(years=1)
    prior_start = as_of - pd.DateOffset(years=2)
    cur = orders[(orders["order_date"] > start) & (orders["order_date"] <= as_of)]
    prev = orders[(orders["order_date"] > prior_start) & (orders["order_date"] <= start)]

    def stats(frame: pd.DataFrame) -> dict[str, float]:
        return {
            "mw": float(frame["size_mw"].sum()),
            "orders": int(len(frame)),
            "avg_mw": float(frame["size_mw"].mean()) if len(frame) else np.nan,
            "median_mw": float(frame["size_mw"].median()) if len(frame) else np.nan,
            "mw_ex_giga": float(frame.loc[frame["size_mw"] < GIGA_MW, "size_mw"].sum()),
            "giga_orders": int((frame["size_mw"] >= GIGA_MW).sum()),
            "psu_mw": float(frame.loc[frame["customer_type"] == "PSU", "size_mw"].sum()),
            "states": int(frame.loc[~frame["multi_country"], "country_clean"].nunique()),
        }

    c, p = stats(cur), stats(prev)
    out: dict[str, Any] = {
        "as_of": as_of, "window": (start, as_of), "current": c, "prior": p,
        "mw_growth": pct_change(c["mw"], p["mw"]), "orders_growth": pct_change(c["orders"], p["orders"]), "reported": None,
    }
    if res is not None and len(res):
        last = res.iloc[-1]
        if pd.notna(last.get("ltm_deliveries_mw")) and len(res) >= 5:
            prev_row = res[(res["fy"] == last["fy"] - 1) & (res["quarter"] == last["quarter"])]
            pv = prev_row.iloc[0] if len(prev_row) else None
            out["reported"] = {
                "label": str(last["label"]),
                "deliveries": float(last["ltm_deliveries_mw"]),
                "prior_deliveries": float(pv["ltm_deliveries_mw"]) if pv is not None and pd.notna(pv["ltm_deliveries_mw"]) else np.nan,
                "revenue": float(last["ltm_revenue_cr"]),
                "ebitda": float(last["ltm_ebitda_cr"]),
                "ebitda_margin": float(last["ltm_ebitda_margin"]),
                "pat": float(last["ltm_pat_cr"]),
            }
    return out


def cumulative_curves(orders: pd.DataFrame, as_of: pd.Timestamp | None = None, first_fy: int = 2016) -> pd.DataFrame:
    """Daily cumulative announced MW per fiscal year on a common April-March axis (plotted on a 2024-25 calendar)."""
    as_of = as_of or as_of_date(orders)
    cur_fy = int(as_of.year + 1 if as_of.month >= 4 else as_of.year)
    frames = []
    base = pd.Timestamp("2024-04-01")
    for fy in range(first_fy, cur_fy + 1):
        start = fiscal_start(fy)
        end = as_of if fy == cur_fy else start + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        days = pd.date_range(start, end, freq="D")
        daily = orders[orders["fiscal_year"] == fy].groupby(orders["order_date"].dt.normalize())["size_mw"].sum().reindex(days, fill_value=0.0)
        frame = pd.DataFrame({"fy": fy, "date": days, "cum_mw": daily.cumsum().to_numpy()})
        offs = (frame["date"] - start).dt.days.clip(upper=364)
        frame["plot_date"] = base + pd.to_timedelta(offs, unit="D")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------------
# Illustrative fiscal-year arithmetic
# --------------------------------------------------------------------------------------
def project_fiscal_year(results: dict[str, Any] | None, res: pd.DataFrame) -> dict[str, Any]:
    """Seasonality arithmetic for the running fiscal year (not a forecast).

    Quarterly shares of the last complete fiscal year are used to scale the quarters reported so far to a full year - deliveries,
    revenue - and the guided EBITDA margin shows what the remaining quarters must deliver. Only one complete year of quarterly
    history exists, so the scale-up is a single-analogue illustration.
    """
    if res.empty:
        return {}
    last = res.iloc[-1]
    fy, n = int(last["fy"]), int(last["quarter"])
    cur = res[res["fy"] == fy]
    prev = res[(res["fy"] == fy - 1)].sort_values("quarter")
    if len(prev) < 4 or prev[["deliveries_mw", "revenue_cr"]].isna().any().any() or n >= 4:
        return {}
    share_d = float(prev[prev["quarter"] <= n]["deliveries_mw"].sum() / prev["deliveries_mw"].sum())
    share_r = float(prev[prev["quarter"] <= n]["revenue_cr"].sum() / prev["revenue_cr"].sum())
    d_ytd, r_ytd, e_ytd = float(cur["deliveries_mw"].sum()), float(cur["revenue_cr"].sum()), float(cur["ebitda_cr"].sum())
    full_d_prev, full_r_prev, full_e_prev = float(prev["deliveries_mw"].sum()), float(prev["revenue_cr"].sum()), float(prev["ebitda_cr"].sum())
    out: dict[str, Any] = {
        "fy": fy, "quarters_reported": n, "remaining": 4 - n, "label": str(last["label"]),
        "season_share_deliveries": share_d, "season_share_revenue": share_r,
        "deliveries_ytd": d_ytd, "deliveries_prev_full": full_d_prev, "deliveries_prev_ytd": float(prev[prev["quarter"] <= n]["deliveries_mw"].sum()),
        "revenue_ytd": r_ytd, "revenue_prev_full": full_r_prev, "revenue_prev_ytd": float(prev[prev["quarter"] <= n]["revenue_cr"].sum()),
        "ebitda_ytd": e_ytd, "ebitda_prev_full": full_e_prev,
        "deliveries_scaled": d_ytd / share_d, "revenue_scaled": r_ytd / share_r,
        "order_book_mw": float(last["order_book_mw"]), "ltm_deliveries": float(last["ltm_deliveries_mw"]),
        "guidance": (results or {}).get("guidance", {}),
    }
    out["deliveries_scaled_growth"] = pct_change(out["deliveries_scaled"], full_d_prev)
    out["revenue_scaled_growth"] = pct_change(out["revenue_scaled"], full_r_prev)
    g = out["guidance"].get("ebitda_margin")
    if g:
        rev = out["revenue_scaled"]
        out["ebitda_needed_full_year"] = (g[0] * rev, g[1] * rev)
        rem_rev = rev - r_ytd
        out["margin_needed_remaining"] = tuple((g[i] * rev - e_ytd) / rem_rev for i in (0, 1))
    return out


# --------------------------------------------------------------------------------------
# Timing / seasonality
# --------------------------------------------------------------------------------------
def delivery_seasonality(res: pd.DataFrame) -> pd.DataFrame:
    """Share of each complete fiscal year's deliveries and revenue by fiscal quarter."""
    rows = []
    for fy, g in res.groupby("fy"):
        if len(g) == 4 and g[["deliveries_mw", "revenue_cr"]].notna().all().all():
            for _, r in g.iterrows():
                rows.append({"fy": int(fy), "quarter": int(r["quarter"]), "deliveries_share": r["deliveries_mw"] / g["deliveries_mw"].sum(), "revenue_share": r["revenue_cr"] / g["revenue_cr"].sum()})
    return pd.DataFrame(rows)


def quarter_end_overall(orders: pd.DataFrame, first_year: int = 2015) -> dict[str, float]:
    o = orders[orders["date_known"] & (orders["order_year"] >= first_year)]
    expected = QUARTER_END_WINDOW_DAYS / 91.25
    q_start = o["order_date"].dt.to_period("Q").dt.start_time
    days_in = (o["order_date"].dt.normalize() - q_start).dt.days
    early = days_in < QUARTER_END_WINDOW_DAYS
    return {
        "mw_share": float(o.loc[o["in_quarter_end_window"], "size_mw"].sum() / o["size_mw"].sum()),
        "orders_share": float(o["in_quarter_end_window"].mean()),
        "early_mw_share": float(o.loc[early, "size_mw"].sum() / o["size_mw"].sum()),
        "expected_if_uniform": float(expected), "window_days": QUARTER_END_WINDOW_DAYS,
        "first_year": first_year, "years": int(o["order_year"].nunique()), "orders": int(len(o)),
    }


def quarter_end_share_by_year(orders: pd.DataFrame) -> pd.DataFrame:
    d = orders[orders["date_known"]]
    g = d.groupby("order_year")
    mw_total = g["size_mw"].sum()
    mw_qe = d[d["in_quarter_end_window"]].groupby("order_year")["size_mw"].sum().reindex(mw_total.index).fillna(0.0)
    n_total = g.size()
    n_qe = d[d["in_quarter_end_window"]].groupby("order_year").size().reindex(n_total.index).fillna(0)
    out = pd.DataFrame({"mw_share": mw_qe / mw_total, "orders_share": n_qe / n_total})
    out.index.name = "year"
    return out


def month_in_quarter_share(orders: pd.DataFrame, first_year: int = 2015) -> pd.Series:
    o = orders[orders["date_known"] & (orders["order_year"] >= first_year)]
    pos = ((o["order_date"].dt.month - 1) % 3) + 1
    mw = o.groupby(pos)["size_mw"].sum()
    return (mw / mw.sum()).rename("share")
