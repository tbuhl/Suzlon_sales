"""Company economics by fiscal year: revenue in INR and EUR, FX effect, order book, staff cost, margins."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import eco_series, eco_wide


def economics_table(economy: pd.DataFrame, fy_tab: pd.DataFrame | None = None, fx_yearly: pd.DataFrame | None = None) -> pd.DataFrame:
    """Annual KPIs (index = fiscal year, FY2026 = April 2025 - March 2026).

    ``economy`` is the app's economy table (raw INR rows plus the converted EUR rows); ``fy_tab`` the fiscal-year table built from the
    quarterly results (adds deliveries, EBITDA and PAT for the years with complete quarters).
    The workbook row 'staff cost [M€]' holds values of the size of INR crore (e.g. 941 against revenue of INR 10,851 crore), so it is
    treated as INR crore here and flagged on the Data Quality tab.
    """
    wide = eco_wide(economy)
    if wide.empty:
        return pd.DataFrame()

    def s(*names: str) -> pd.Series:
        return eco_series(wide, *names)

    t = pd.DataFrame(index=wide.index)
    t["revenue_cr"] = s("Revenue (INR_cr)")
    t["revenue_eur_m"] = s("Revenue (mEUR, converted)")
    t["order_book_mw"] = s("order backlog [MW]")
    t["employees"] = s("employyes eoy", "employees eoy")
    t["staff_cost_cr"] = s("staff cost [M€]")
    if fx_yearly is not None and not fx_yearly.empty:
        t["fx_eur_inr"] = fx_yearly.set_index("year")["avg_eur_inr"].reindex(t.index)
    if fy_tab is not None and not fy_tab.empty:
        done = fy_tab[fy_tab["complete"]]
        for col in ("deliveries_mw", "ebitda_cr", "pat_cr", "ebitda_margin", "pat_margin"):
            t[col] = done[col].reindex(t.index)
        t["revenue_cr"] = t["revenue_cr"].fillna(done["revenue_cr"].reindex(t.index))
    t["revenue_growth_inr"] = t["revenue_cr"].pct_change(fill_method=None)
    t["revenue_growth_eur"] = t["revenue_eur_m"].pct_change(fill_method=None)
    t["fx_effect_pp"] = (t["revenue_growth_eur"] - t["revenue_growth_inr"]) * 100
    t["staff_cost_share"] = t["staff_cost_cr"] / t["revenue_cr"]
    t["revenue_per_employee_lakh"] = t["revenue_cr"] * 100.0 / t["employees"]  # INR crore x 100 = lakh per head
    t["revenue_per_mw_delivered_cr"] = t["revenue_cr"] / t["deliveries_mw"] if "deliveries_mw" in t else np.nan
    return t
