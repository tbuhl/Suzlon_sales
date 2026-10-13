"""Data coverage and integrity checks, so users know how far to trust each analysis."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import UNKNOWN, as_of_date

FIELD_LABELS = {
    "customer": "Customer named",
    "state": "State known",
    "platform": "Platform identified",
    "tower": "Turbine count stated",
}


def completeness_by_year(orders: pd.DataFrame) -> pd.DataFrame:
    """Share of each year's announced MW for which a field is disclosed (year x field)."""
    rows = []
    for year, g in orders.groupby("order_year"):
        total = g["size_mw"].sum()
        if total <= 0:
            continue

        def share(mask: pd.Series) -> float:
            return float(g.loc[mask, "size_mw"].sum() / total)

        rows.append(
            {
                "year": int(year),
                FIELD_LABELS["customer"]: share(g["customer"] != UNKNOWN),
                FIELD_LABELS["state"]: share(~g["multi_country"]),
                FIELD_LABELS["platform"]: share(g["primary_platform"] != UNKNOWN),
                FIELD_LABELS["tower"]: share(g["turbines_qty_sum"].notna()),
            }
        )
    return pd.DataFrame(rows).set_index("year")


def _platform_gap_groups(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rel = (orders["mw_gap"].abs() / orders["size_mw"]).where(orders["size_mw"] > 0)
    big = orders["mw_gap"].abs() > 1.0
    return orders[(rel > 0.05) & (rel <= 0.25) & big], orders[(rel > 0.25) & big]


def anomaly_summary(
    orders: pd.DataFrame,
    platforms: pd.DataFrame,
    res: pd.DataFrame,
    results: dict[str, Any] | None,
    economy: pd.DataFrame,
    fx_yearly: pd.DataFrame | None,
    supplement_meta: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """One row per check: severity, how many records/years are affected and what it means."""
    as_of = as_of_date(orders)
    rows: list[dict[str, Any]] = []

    def add(check: str, severity: str, affected: Any, detail: str) -> None:
        rows.append({"Check": check, "Severity": severity, "Affected": str(affected), "Detail": detail})

    # --- order list coverage ------------------------------------------------------------------
    per_fy = orders.groupby("fiscal_year").size()
    missing = [fy for fy in range(int(per_fy.index.min()), int(per_fy.index.max()) + 1) if fy not in per_fy.index]
    thin = per_fy[(per_fy <= 3) & (per_fy.index > per_fy.index.min())]
    if missing or len(thin):
        parts = []
        if missing:
            parts.append("no listed orders in FY" + ", FY".join(str(y) for y in missing))
        if len(thin):
            parts.append("three or fewer in FY" + ", FY".join(str(int(y)) for y in thin.index))
        add("Gaps in the order list", "Medium", f"{len(missing)} empty, {len(thin)} thin years",
            "; ".join(parts).capitalize() + ". Suzlon's order inflow was small while it restructured (FY20-FY23), but a gap this long is also where announcements may be missing; "
            "year-over-year comparisons across these years are weak.")

    # --- order book roll-forward ---------------------------------------------------------------
    if not res.empty:
        chk = res.dropna(subset=["implied_orders_mw", "new_orders_mw"])
        for r in chk.itertuples():
            gap = r.implied_orders_mw - r.new_orders_mw
            if abs(gap) > 0.15 * r.new_orders_mw:
                add(f"Order-book roll-forward does not match stated orders ({r.label})", "Medium", r.label,
                    f"Opening book + {r.deliveries_mw:,.0f} MW delivered would imply ~{r.implied_orders_mw:,.0f} MW of orders in the quarter against {r.new_orders_mw:,.0f} MW stated by the company "
                    f"({gap:+,.0f} MW). Order books are rounded to 0.1 GW and sources disagree on the figure, so treat implied inflow as approximate.")
            else:
                add(f"Order-book roll-forward matches stated orders ({r.label})", "OK", r.label,
                    f"Implied inflow ~{r.implied_orders_mw:,.0f} MW against {r.new_orders_mw:,.0f} MW stated.")
        # quarterly sums vs stated FY total
        totals = (results or {}).get("fy_totals", {})
        for fy, tot in totals.items():
            g = res[res["fy"] == fy]
            if len(g) == 4 and g["deliveries_mw"].notna().all() and "deliveries_mw" in tot:
                d = g["deliveries_mw"].sum()
                add(f"Quarterly deliveries vs FY{fy % 100} total", "OK" if abs(d - tot["deliveries_mw"]) <= 3 else "Medium", f"FY{fy % 100}",
                    f"Four quarters sum to {d:,.0f} MW against the stated {tot['deliveries_mw']:,.0f} MW (rounding in the releases).")
        gaps = res[res[["revenue_cr", "ebitda_cr", "pat_cr", "order_book_mw"]].isna().any(axis=1)]
        if len(gaps):
            add("Quarterly series incomplete", "Low", ", ".join(gaps["label"]), "Revenue, EBITDA, PAT or order book are missing for these quarters; rolling four-quarter figures start where four consecutive quarters exist.")
        if totals.get(2026, {}).get("pat_cr") and totals[2026].get("pbt_cr"):
            t = totals[2026]
            add("FY26 profit includes a non-cash tax gain", "Info", "FY26",
                f"PAT of INR {t['pat_cr']:,.0f} crore exceeds profit before tax of INR {t['pbt_cr']:,.0f} crore because of deferred tax asset recognition "
                "(about INR 718 crore in Q2 and INR 742 crore in the year, per the company). PAT growth overstates the operating improvement; EBITDA is the cleaner measure.")

    # --- economy table -------------------------------------------------------------------------
    if economy is not None and not economy.empty:
        e = economy.pivot_table(index="year", columns="metric", values="value")
        if "staff cost [M€]" in e and "Revenue (INR_cr)" in e and "Revenue (mEUR, converted)" in e:
            both = e[["staff cost [M€]", "Revenue (INR_cr)", "Revenue (mEUR, converted)"]].dropna()
            if len(both):
                y = both.index[-1]
                add("Staff cost label looks wrong", "Medium", f"{len(both)} years",
                    f"'staff cost [M€]' is {both.loc[y, 'staff cost [M€]']:,.0f} in FY{y % 100}: that is {both.loc[y, 'staff cost [M€]'] / both.loc[y, 'Revenue (INR_cr)']:.0%} of revenue in INR crore "
                    f"(plausible) but {both.loc[y, 'staff cost [M€]'] / both.loc[y, 'Revenue (mEUR, converted)']:.0%} of revenue in EUR m (implausible), so the row is almost certainly in INR crore. The dashboard treats it as INR crore.")
        for metric in ("employyes eoy", "order backlog [MW]"):
            if metric in e:
                yrs = e[metric].dropna().index
                add(f"Sparse economy row: {metric}", "Info", f"FY{int(yrs.min())}-FY{int(yrs.max())}", f"Values exist for only {len(yrs)} fiscal year(s).")

    if fx_yearly is not None and not fx_yearly.empty:
        part = fx_yearly[fx_yearly["days"] < 240]
        part = part[part["year"] >= as_of.year - 1]
        if len(part):
            add("Partial-year FX average", "Medium", ", ".join(map(str, part["year"])),
                "EUR conversion uses the calendar-year average EUR/INR of the fiscal-year label (FY26 -> 2026) and the latest year averages only the days elapsed "
                f"({int(part['days'].iloc[-1])} days). EUR figures are approximate and the rupee's fall (EUR/INR from {fx_yearly['avg_eur_inr'].iloc[-3]:.0f} to {fx_yearly['avg_eur_inr'].iloc[-1]:.0f}) "
                "pulls EUR growth well below INR growth.")

    # --- order list ------------------------------------------------------------------------------
    recent = orders[orders["order_year"] >= as_of.year - 2]
    old = orders[orders["order_year"] <= 2022]
    cust_old = float(old.loc[old["customer"] == UNKNOWN, "size_mw"].sum() / old["size_mw"].sum())
    cust_new = float(recent.loc[recent["customer"] == UNKNOWN, "size_mw"].sum() / recent["size_mw"].sum())
    add("Customer undisclosed", "Medium" if cust_old > 0.25 else "Low", f"{cust_old:.0%} of MW to 2022",
        f"Customer is unknown for {cust_old:.0%} of announced MW up to 2022 and {cust_new:.0%} since {as_of.year - 2}; account analytics are strongest for recent years. "
        "Customer names are grouped across spellings (for example five Tata Power and Jindal variants).")
    unk_state = orders[orders["multi_country"]]
    if len(unk_state):
        add("Orders without a state", "Low", len(unk_state), f"{len(unk_state)} orders ({unk_state['size_mw'].sum():,.0f} MW) have no state and are left out of the state analytics.")
    small, large = _platform_gap_groups(orders)
    if len(small):
        add("Platform MW differs somewhat from order size", "Info", len(small), f"{len(small)} orders ({small['size_mw'].sum():,.0f} MW) have platform MW 5-25% away from the order size.")
    if len(large):
        add("Platform MW differs a lot from order size", "Medium", len(large), f"{len(large)} orders ({large['size_mw'].sum():,.0f} MW) differ by more than 25%: an incomplete platform split or an inconsistent entry.")
    for cc in (supplement_meta or {}).get("cross_checks") or []:
        listed = float(orders.loc[orders["customer"] == cc["customer_group"], "size_mw"].sum())
        stated = float(cc["stated_cumulative_mw"])
        if cc.get("lower_bound"):
            ok = listed >= stated
            detail = f"Suzlon states the partnership is over {stated:,.0f} MW; the order list holds {listed:,.0f} MW."
        else:
            ok = abs(listed - stated) <= 0.02 * stated
            detail = f"Suzlon states a cumulative partnership of {stated:,.1f} MW; the order list holds {listed:,.1f} MW" + ("." if ok else f", {stated - listed:,.0f} MW less (earlier orders are missing from the list).")
        add(f"Cumulative partnership vs order list: {cc['customer_group']}", "OK" if ok else "Medium", f"{listed:,.0f} of {stated:,.0f} MW", detail)
    twins = orders[orders.duplicated(["order_date", "customer_raw", "size_mw"], keep=False)]
    if len(twins):
        add("Possible duplicate order rows", "Low", len(twins), f"{len(twins)} rows share date, customer and size - often tranches for different states, but worth a look.")
    add("Delivery and service fields are empty", "Info", "all orders", "The order sheets carry no delivery date or service terms for Suzlon, so lead-time and service analytics are not available.")

    meta = supplement_meta or {}
    sup = orders[orders["sheet_name"] == "press releases"]
    if len(sup):
        add("Orders taken from press releases", "Info", f"{len(sup)} orders",
            f"{len(sup)} orders ({sup['size_mw'].sum():,.0f} MW, {sup['order_date'].min():%b %Y} - {sup['order_date'].max():%b %Y}) were added from Suzlon press releases and trade press (data/suzlon_orders_supplement.json), "
            "with size = turbines x rated MW. " + (meta.get("orders_check_note") or ""))
    return pd.DataFrame(rows)


def anomaly_rows(orders: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Detail tables behind the anomaly checks."""
    cols = ["order_id", "order_date", "state", "customer_raw", "size_mw", "primary_platform"]
    out: dict[str, pd.DataFrame] = {}
    unk = orders[orders["multi_country"]][cols]
    if len(unk):
        out["Orders without a state"] = unk.reset_index(drop=True)
    small, large = _platform_gap_groups(orders)
    for name, frame in (("Platform MW differs a lot from order size", large), ("Platform MW differs somewhat from order size", small)):
        if len(frame):
            f = frame[cols + ["platform_mw_sum", "mw_gap"]].copy()
            f["platform / order"] = (f["platform_mw_sum"] / f["size_mw"]).round(2)
            out[name] = f.reset_index(drop=True)
    twins = orders[orders.duplicated(["order_date", "customer_raw", "size_mw"], keep=False)][cols]
    if len(twins):
        out["Possible duplicate order rows"] = twins.sort_values(["order_date"]).reset_index(drop=True)
    sup = orders[orders["sheet_name"] == "press releases"][cols]
    if len(sup):
        out["Orders taken from press releases"] = sup.reset_index(drop=True)
    return out
