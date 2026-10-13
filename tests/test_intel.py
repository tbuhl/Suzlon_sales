"""Tests for the intelligence layer.

Each analytic is checked against an independent brute-force calculation on the cached dataset, so the tests keep
passing when the data is refreshed. Tests tagged "data sanity" assert properties of the data, not of the code.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intel import economics, insights, outlook, quality, structure
from intel.common import (
    GIGA_MW,
    MEGA_MW,
    UNKNOWN,
    as_of_date,
    customer_group,
    customer_type,
    fiscal_quarter,
    fiscal_quarter_end,
    fiscal_start,
    fiscal_year,
    platform_family,
    product_series,
    rating_bucket,
    same_day,
)

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- helpers
def test_platform_family_series_and_groups():
    assert platform_family("S144-3MW") == "S144" and platform_family("S175-5MW") == "S175" and platform_family(None) == UNKNOWN
    assert product_series("S175-5MW") == "S175 5 MW (new)" and product_series("S144-3MW") == product_series("S133-3MW") == "S133/S144 3 MW class"
    assert product_series("S120-2MW") == "S120 2.1 MW" and product_series("S97-2MW") == product_series("S111-2MW") == "S95-S111 2 MW (older)"
    assert customer_group("Tata Power Renewable Energy Ltd. (TPREL)") == customer_group("TPREL") == "Tata Power Renewable"
    assert customer_group("JSP Green Wind 1 Pvt. Ltd. (Jindal Renewables)") == customer_group("Jindal Green Wind 1 Pvt. Ltd.") == "Jindal Renewables"
    assert customer_group("CLP") == "Apraava Energy (ex-CLP India)" == customer_group("Apraava Energy")
    assert customer_group("Unknown") == UNKNOWN and customer_group(None) == UNKNOWN and customer_group("Yanara") == "Yanara"
    assert customer_type("NTPC Green Energy") == "PSU" and customer_type("GAIL") == "PSU" and customer_type("Sunsure Energy") == "Private / IPP / C&I" and customer_type(UNKNOWN) == UNKNOWN
    assert rating_bucket(2.1) == "<2.5 MW" and rating_bucket(3.15) == "2.5-3.9 MW" and rating_bucket(5.0) == "4.0-5.9 MW"


def test_fiscal_calendar():
    assert fiscal_year(pd.Timestamp("2025-03-31")) == 2025 and fiscal_year(pd.Timestamp("2025-04-01")) == 2026
    assert [fiscal_quarter(pd.Timestamp(f"2026-{m:02d}-15")) for m in (1, 3, 4, 6, 7, 9, 10, 12)] == [4, 4, 1, 1, 2, 2, 3, 3]
    assert fiscal_quarter_end(2027, 1) == pd.Timestamp("2026-06-30") and fiscal_quarter_end(2026, 4) == pd.Timestamp("2026-03-31")
    assert fiscal_start(2027) == pd.Timestamp("2026-04-01")


def test_same_day_handles_leap_day():
    assert same_day(2023, pd.Timestamp("2024-02-29")) == pd.Timestamp("2023-02-28")


def test_prepare_orders(orders, raw):
    for col in ["country_clean", "multi_country", "fiscal_year", "fiscal_quarter", "series", "customer_type", "customer_raw", "date_known"]:
        assert col in orders
    assert (orders["country_clean"] == orders["state"]).all()  # all orders are in India: the geography column holds the state
    brute = orders["order_date"].map(lambda d: d.year + 1 if d.month >= 4 else d.year)
    assert (orders["fiscal_year"] == brute).all()
    assert not orders["customer"].str.contains("TPREL|Jindal Green|JSP", regex=True).any()
    assert (orders["is_mega"] == (orders["size_mw"] >= MEGA_MW)).all()
    assert len(orders) == len(raw["orders"])


# ---------------------------------------------------------------- supplement orders
def test_supplement_orders_are_in_the_cache(orders, platforms):
    sup = json.loads((ROOT / "data" / "suzlon_orders_supplement.json").read_text(encoding="utf-8"))
    rows = sup["orders"]
    assert len(rows) >= 7
    for r in rows:
        assert r["size_mw"] == pytest.approx(r["turbines"] * r["mw_rating"], abs=0.01)
        hit = orders[(orders["order_date"] == pd.Timestamp(r["date"])) & (orders["size_mw"].round(2) == round(r["size_mw"], 2))]
        assert len(hit) == 1, r["customer"]
        assert hit.iloc[0]["state"] == r["state"] and hit.iloc[0]["sheet_name"] == "press releases"
        pr = platforms[platforms["order_id"] == hit.iloc[0]["order_id"]]
        assert pr["slot_mw"].sum() == pytest.approx(r["size_mw"]) and pr["turbines_qty"].sum() == r["turbines"]
    assert orders["order_id"].is_unique
    wb = orders[orders["sheet_name"] != "press releases"]
    pr = orders[orders["sheet_name"] == "press releases"]
    assert wb["order_date"].max() < pr["order_date"].min()  # the supplement starts after the workbook's last row
    assert len(wb) == 77  # data sanity: the workbook parse is unchanged by the supplement


# ---------------------------------------------------------------- quarterly results
def test_results_file_is_consistent(results):
    q = results["quarterly"]
    assert not q.duplicated(["fy", "quarter"]).any() and q["quarter"].between(1, 4).all()
    assert q["period_end"].is_monotonic_increasing
    full = q[q["fy"] == 2026]
    tot = results["fy_totals"][2026]
    assert full["deliveries_mw"].sum() == pytest.approx(tot["deliveries_mw"], abs=3)  # data sanity: rounded releases
    assert full["revenue_cr"].sum() == pytest.approx(tot["revenue_cr"], abs=2)
    assert full["ebitda_cr"].sum() == pytest.approx(tot["ebitda_cr"], abs=3)
    assert full["pat_cr"].sum() == pytest.approx(tot["pat_cr"], abs=3)


def test_results_table_definitions(results):
    r = outlook.results_table(results)
    assert np.allclose(r["ebitda_margin"].dropna(), (r["ebitda_cr"] / r["revenue_cr"]).dropna())
    i = r.index[r["label"] == "Q1 FY27"][0]
    j = r.index[r["label"] == "Q1 FY26"][0]
    assert r.loc[i, "deliveries_yoy"] == pytest.approx(r.loc[i, "deliveries_mw"] / r.loc[j, "deliveries_mw"] - 1)
    q = results["quarterly"].set_index("label")
    ltm = q.loc[["Q2 FY26", "Q3 FY26", "Q4 FY26", "Q1 FY27"], "deliveries_mw"].sum()
    assert r.loc[i, "ltm_deliveries_mw"] == pytest.approx(ltm)
    assert r.loc[i, "cover_years"] == pytest.approx(q.loc["Q1 FY27", "order_book_mw"] / ltm)
    assert r.loc[:2, "ltm_deliveries_mw"].isna().all()  # no four consecutive quarters before FY26 Q4
    # roll-forward: closing book - opening book + deliveries
    assert r.loc[i, "implied_orders_mw"] == pytest.approx(q.loc["Q1 FY27", "order_book_mw"] - q.loc["Q4 FY26", "order_book_mw"] + q.loc["Q1 FY27", "deliveries_mw"])
    first = r.index[r["label"] == "Q1 FY26"][0]
    assert r.loc[first, "implied_orders_mw"] == pytest.approx(5700 - results["fy_totals"][2025]["order_book_mw"] + 444)  # opening book from the FY25 total


def test_fiscal_year_table(results):
    r = outlook.results_table(results)
    fy = outlook.fiscal_year_table(r, results)
    assert fy.loc[2026, "deliveries_mw"] == results["fy_totals"][2026]["deliveries_mw"]
    assert fy.loc[2026, "ebitda_margin"] == pytest.approx(results["fy_totals"][2026]["ebitda_cr"] / results["fy_totals"][2026]["revenue_cr"])
    assert fy.loc[2025, "revenue_cr"] == results["fy_totals"][2025]["revenue_cr"]


def test_delivery_seasonality_sums_to_one(intel):
    s = intel.season
    assert set(s["fy"]) == {2026}
    assert s["deliveries_share"].sum() == pytest.approx(1.0) and s["revenue_share"].sum() == pytest.approx(1.0)
    assert s.loc[s["quarter"] == 4, "deliveries_share"].iloc[0] > 0.3  # data sanity: Q4 is the heavy quarter


# ---------------------------------------------------------------- announced orders
def test_announced_by_fiscal_year(orders, results):
    res = outlook.results_table(results)
    t = outlook.announced_by_fiscal_year(orders, res, results)
    sel = orders[(orders["order_date"] >= "2025-04-01") & (orders["order_date"] <= "2026-03-31")]
    assert t.loc[2026, "announced_mw"] == pytest.approx(sel["size_mw"].sum()) and t.loc[2026, "announced_orders"] == len(sel)
    assert t["announced_mw"].sum() == pytest.approx(orders["size_mw"].sum())
    assert t.loc[2026, "implied_orders_mw"] == pytest.approx(5892 - 5025 + 2456)
    assert t.loc[2026, "announced_vs_implied"] == pytest.approx(t.loc[2026, "announced_mw"] / (5892 - 5025 + 2456))
    assert t.loc[2026, "psu_mw"] == pytest.approx(sel.loc[sel["customer_type"] == "PSU", "size_mw"].sum())


def test_announced_by_fiscal_quarter(orders, results):
    res = outlook.results_table(results)
    t = outlook.announced_by_fiscal_quarter(orders, res)
    row = t[(t["fy"] == 2027) & (t["quarter"] == 1)].iloc[0]  # April-June 2026
    d = orders[(orders["order_date"] >= "2026-04-01") & (orders["order_date"] <= "2026-06-30")]
    assert row["announced_mw"] == pytest.approx(d["size_mw"].sum()) and row["announced_orders"] == len(d)


def test_ytd_matches_bruteforce(orders):
    as_of = as_of_date(orders)
    t = outlook.ytd_table(orders, as_of)
    cur = int(as_of.year + 1 if as_of.month >= 4 else as_of.year)
    elapsed = (as_of - fiscal_start(cur)).days
    for fy in (cur, cur - 1, cur - 3):
        cut = fiscal_start(fy) + pd.Timedelta(days=elapsed)
        sel = orders[(orders["fiscal_year"] == fy) & (orders["order_date"] <= cut)]
        assert t.loc[fy, "ytd_mw"] == pytest.approx(sel["size_mw"].sum()) and t.loc[fy, "ytd_orders"] == len(sel)
        assert t.loc[fy, "ytd_mw_ex_giga"] == pytest.approx(sel.loc[sel["size_mw"] < GIGA_MW, "size_mw"].sum())
    assert t.loc[cur, "ytd_rank"] >= 1


def test_ltm_summary(orders, results):
    as_of = as_of_date(orders)
    res = outlook.results_table(results)
    s = outlook.ltm_summary(orders, res, as_of)
    start = as_of - pd.DateOffset(years=1)
    cur = orders[(orders["order_date"] > start) & (orders["order_date"] <= as_of)]
    assert s["current"]["mw"] == pytest.approx(cur["size_mw"].sum()) and s["current"]["psu_mw"] == pytest.approx(cur.loc[cur["customer_type"] == "PSU", "size_mw"].sum())
    assert s["reported"]["deliveries"] == pytest.approx(res.iloc[-1]["ltm_deliveries_mw"]) and s["reported"]["label"] == "Q1 FY27"


def test_cumulative_curves_end_at_fiscal_totals(orders):
    as_of = as_of_date(orders)
    c = outlook.cumulative_curves(orders, as_of)
    cur = int(as_of.year + 1 if as_of.month >= 4 else as_of.year)
    for fy in (2017, 2025, cur):
        final = c[c["fy"] == fy]["cum_mw"].iloc[-1]
        cut = as_of if fy == cur else fiscal_start(fy + 1) - pd.Timedelta(days=1)
        assert final == pytest.approx(orders[(orders["fiscal_year"] == fy) & (orders["order_date"] <= cut)]["size_mw"].sum())
    assert c.groupby("fy")["cum_mw"].apply(lambda s: s.is_monotonic_increasing).all()
    assert c["plot_date"].min() == pd.Timestamp("2024-04-01") and c["plot_date"].max() <= pd.Timestamp("2025-03-31")


# ---------------------------------------------------------------- projection
def test_projection_arithmetic(results):
    res = outlook.results_table(results)
    pr = outlook.project_fiscal_year(results, res)
    q = results["quarterly"].set_index("label")
    share = q.loc["Q1 FY26", "deliveries_mw"] / sum(q.loc[f"Q{k} FY26", "deliveries_mw"] for k in range(1, 5))
    assert pr["season_share_deliveries"] == pytest.approx(share)
    assert pr["deliveries_scaled"] == pytest.approx(q.loc["Q1 FY27", "deliveries_mw"] / share)
    rev_share = q.loc["Q1 FY26", "revenue_cr"] / sum(q.loc[f"Q{k} FY26", "revenue_cr"] for k in range(1, 5))
    assert pr["revenue_scaled"] == pytest.approx(q.loc["Q1 FY27", "revenue_cr"] / rev_share)
    g = results["guidance"]["ebitda_margin"]
    assert pr["ebitda_needed_full_year"][0] == pytest.approx(g[0] * pr["revenue_scaled"])
    need_lo = (g[0] * pr["revenue_scaled"] - q.loc["Q1 FY27", "ebitda_cr"]) / (pr["revenue_scaled"] - q.loc["Q1 FY27", "revenue_cr"])
    assert pr["margin_needed_remaining"][0] == pytest.approx(need_lo)
    assert pr["remaining"] == 3 and pr["quarters_reported"] == 1


# ---------------------------------------------------------------- timing
def test_timing_shares(orders):
    by = outlook.quarter_end_share_by_year(orders)
    assert by["mw_share"].between(0, 1).all() and by["orders_share"].between(0, 1).all()
    o = outlook.quarter_end_overall(orders)
    recent = orders[orders["order_year"] >= 2015]
    assert o["mw_share"] == pytest.approx(recent.loc[recent["days_to_quarter_end"] < 14, "size_mw"].sum() / recent["size_mw"].sum())
    assert outlook.month_in_quarter_share(orders).sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- structure
def test_concentration_invariants(orders):
    c = structure.concentration_by_year(orders)
    assert ((c["top1_share"] <= c["top5_share"] + 1e-12) & (c["top5_share"] <= c["top10_share"] + 1e-12) & (c["top10_share"] <= 1 + 1e-12)).all()
    year = int(c.index[-1])
    assert c.loc[year, "orders"] == (orders["order_year"] == year).sum()
    assert c.loc[year, "top_country"] in set(orders["state"])  # 'country' columns hold the state


def test_period_compare_is_consistent(orders):
    as_of = as_of_date(orders)
    cur = (as_of - pd.DateOffset(years=1), as_of)
    prior = (as_of - pd.DateOffset(years=2), as_of - pd.DateOffset(years=1))
    p = structure.period_compare(orders, cur, prior)
    assert np.allclose(p["delta_mw"], p["mw_current"] - p["mw_prior"])
    assert "Unknown" not in set(p.index)
    brute = orders[(orders["order_date"] > cur[0]) & (orders["order_date"] <= cur[1]) & ~orders["multi_country"]]["size_mw"].sum()
    assert p["mw_current"].sum() == pytest.approx(brute)


def test_account_radar_rules(orders):
    as_of = as_of_date(orders)
    r = structure.account_radar(orders, as_of)
    named = orders[orders["customer"] != UNKNOWN]
    assert r["lifetime_mw"].sum() == pytest.approx(named["size_mw"].sum())
    assert (r.loc[r["days_since_last"] <= 365, "status"] == "Active").all()
    assert (r.loc[r["days_since_last"] > 730, "status"] == "Dormant").all()
    tata = r[r["customer"] == "Tata Power Renewable"].iloc[0]
    assert tata["orders"] == 4 and tata["lifetime_mw"] == pytest.approx(orders[orders["customer"] == "Tata Power Renewable"]["size_mw"].sum())


def test_market_status_and_state_mix(orders):
    m = structure.market_status(orders)
    assert set(m["status"]) <= {"Active", "Cooling", "Dormant", "Emerging"}
    assert m["lifetime_mw"].sum() == pytest.approx(orders[~orders["multi_country"]]["size_mw"].sum())
    sm = structure.state_mix(orders)
    assert np.allclose(sm.sum(axis=1), 1.0)


def test_mix_and_series_shares(platforms):
    mix = structure.mix_by_year(platforms)
    assert mix["three_mw_plus_share"].dropna().between(0, 1).all()
    assert np.allclose(structure.rating_bucket_mix(platforms).sum(axis=1), 1.0)
    sm = structure.series_mix(platforms)
    assert np.allclose(sm.sum(axis=1), 1.0)
    year = int(mix.index[-1])
    known = platforms[(platforms["order_year"] == year) & (platforms["slot_mw"] > 0) & (platforms["family"] != UNKNOWN)]
    assert mix.loc[year, "three_mw_plus_mw"] == pytest.approx(known.loc[known["mw_rating"] >= 3.0, "slot_mw"].sum())


def test_entity_profile_matches_direct_sums(orders, platforms):
    prof = structure.entity_profile(orders, platforms, "State", "Gujarat")
    sub = orders[orders["state"] == "Gujarat"]
    assert prof["mw"] == pytest.approx(sub["size_mw"].sum()) and prof["orders"] == len(sub)
    fam = structure.entity_profile(orders, platforms, "Platform family", "S144")
    assert fam["mw"] == pytest.approx(platforms.loc[platforms["family"] == "S144", "slot_mw"].sum())
    psu = structure.entity_profile(orders, platforms, "Customer type", "PSU")
    assert psu["mw"] == pytest.approx(orders.loc[orders["customer_type"] == "PSU", "size_mw"].sum())
    assert structure.entity_yearly(orders, platforms, "State", "Gujarat").sum() == pytest.approx(prof["mw"])
    assert structure.entity_breakdown(orders, platforms, "State", "Gujarat", "Customer").sum() <= prof["mw"] + 1e-6


# ---------------------------------------------------------------- economics
def test_economics_table_definitions(raw, results):
    res = outlook.results_table(results)
    fy = outlook.fiscal_year_table(res, results)
    t = economics.economics_table(raw["economy"], fy, raw["fx_yearly"])
    assert t.loc[2026, "revenue_cr"] == 16679 and t.loc[2026, "deliveries_mw"] == 2456 and t.loc[2026, "ebitda_margin"] == pytest.approx(3022 / 16679)
    assert t.loc[2026, "revenue_growth_inr"] == pytest.approx(16679 / 10851 - 1)
    assert t.loc[2026, "fx_effect_pp"] == pytest.approx((t.loc[2026, "revenue_growth_eur"] - t.loc[2026, "revenue_growth_inr"]) * 100)
    assert t.loc[2025, "staff_cost_share"] == pytest.approx(941 / 10851)
    assert t.loc[2025, "revenue_eur_m"] == pytest.approx(10851 * 10 / t.loc[2025, "fx_eur_inr"])  # data sanity: EUR m = INR cr x 10 / EURINR


# ---------------------------------------------------------------- quality + insights
def test_quality_flags_known_issues(intel):
    checks = " | ".join(intel.anomalies["Check"])
    assert "Gaps in the order list" in checks and "Staff cost label looks wrong" in checks and "Partial-year FX average" in checks
    by = intel.anomalies.set_index("Check")
    assert by.loc["Order-book roll-forward matches stated orders (Q1 FY26)", "Severity"] == "OK"
    assert by.loc["Order-book roll-forward does not match stated orders (Q1 FY27)", "Severity"] == "Medium"
    assert by.loc["Cumulative partnership vs order list: Sunsure Energy", "Severity"] == "OK"
    assert by.loc["Cumulative partnership vs order list: Torrent Power / Green Energy", "Severity"] == "Medium"  # data sanity: ~270 MW of Torrent orders are missing
    assert set(intel.anomalies["Severity"]) <= {"High", "Medium", "Low", "OK", "Info"}
    assert intel.anomalies["Affected"].map(type).eq(str).all()  # Arrow-safe column


def test_completeness_is_bounded(intel):
    assert intel.completeness.stack().between(0, 1).all()


def test_anomaly_rows_are_subsets_of_orders(orders):
    for name, frame in quality.anomaly_rows(orders).items():
        assert set(frame["order_id"]) <= set(orders["order_id"]), name


def test_insights_generate_and_are_clean(intel):
    items = insights.generate_insights(intel)
    assert len(items) >= 10
    keys = [i.key for i in items]
    assert len(keys) == len(set(keys))
    for i in items:
        text = f"{i.headline} {i.detail} {i.metric} {i.metric_label}"
        assert i.headline and i.detail and i.metric and i.where
        assert not re.search(r"(\bnan\b|\bNaN\b|\bNone\b|\binf\b|n/a)", text), (i.key, text)
        assert i.tone in {"up", "down", "warn", "neutral"}
    assert insights.watchlist(intel)


def test_each_insight_builder_runs_without_swallowed_errors(intel):
    """generate_insights() hides exceptions; call each builder directly so a regression cannot hide."""
    for build in insights.INSIGHT_BUILDERS:
        assert build(intel) is not None, build.__name__


def test_money_formatters():
    assert insights.cr(16679) == "INR 16,679 crore" and insights.gw(6100) == "6.1 GW"
