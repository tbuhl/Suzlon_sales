"""Shared constants and helpers for the intelligence layer (pure pandas, no Streamlit)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MEGA_MW = 500.0  # orders at/above this size are "mega" orders (Suzlon's median order is ~100-200 MW)
GIGA_MW = 1000.0  # orders at/above this size are "jumbo" orders (kept under the shared name GIGA_MW)
QUARTER_END_WINDOW_DAYS = 14  # window used for the quarter-end clustering metric
UNKNOWN = "Unknown"
FISCAL_YEAR_START_MONTH = 4  # Indian fiscal year: April-March; FY2026 = April 2025 - March 2026

# Labels that are not a single state (kept visible, but excluded from state-level analysis).
MULTI_COUNTRY_LABELS = {"Unknown"}
RATING_BUCKET_ORDER = ["<2.5 MW", "2.5-3.9 MW", "4.0-5.9 MW", "6.0-9.9 MW", "10+ MW"]

# Product series, classified from the platform name (S95 ... S175).
SERIES_ORDER = ["S175 5 MW (new)", "S133/S144 3 MW class", "S120 2.1 MW", "S95-S111 2 MW (older)"]

# Customers appear under several spellings; (regex, group) pairs, first match wins.
CUSTOMER_GROUPS: list[tuple[str, str]] = [
    (r"tpre|tata power", "Tata Power Renewable"),
    (r"ntpc", "NTPC Green Energy"),
    (r"aditya birla", "Aditya Birla Group"),
    (r"abc cleantech|evren", "Evren (ABC Cleantech)"),
    (r"adani", "Adani Green Energy"),
    (r"juniper", "Juniper Green Energy"),
    (r"torrent", "Torrent Power / Green Energy"),
    (r"renew power", "ReNew Power"),
    (r"sunsure", "Sunsure Energy"),
    (r"jsp green|jindal", "Jindal Renewables"),
    (r"zelestra", "Zelestra"),
    (r"apraava|^clp$", "Apraava Energy (ex-CLP India)"),
    (r"ampin", "AMPIN Energy Transition"),
    (r"oyster", "Oyster Renewable"),
    (r"everrenew", "Everrenew Energy"),
    (r"kp group", "KP Group"),
    (r"mahindra", "Mahindra Susten"),
    (r"gujarat ind", "Gujarat Industries Power"),
    (r"gail", "GAIL"),
]
# Public-sector buyers (Suzlon reports that most of its order book comes from PSU and C&I customers).
PSU_PATTERN = r"ntpc|gail|oil india|iocl|hindustan petroleum|national alumin|tehri|gujarat ind"


def reported_results_path() -> Path:
    return Path("data") / "suzlon_quarterly_results.json"


def supplement_path() -> Path:
    return Path("data") / "suzlon_orders_supplement.json"


def same_day(year: int, ref: pd.Timestamp) -> pd.Timestamp:
    """The ref month/day in another year (Feb-29 falls back to Feb-28)."""
    try:
        return pd.Timestamp(year=year, month=ref.month, day=ref.day)
    except ValueError:
        return pd.Timestamp(year=year, month=ref.month, day=28)


def fiscal_year(ts: Any) -> float:
    """Fiscal year (ending 31 March) of a date: 1 Apr 2025 -> FY2026."""
    if ts is None or pd.isna(ts):
        return float("nan")
    ts = pd.Timestamp(ts)
    return float(ts.year + 1 if ts.month >= FISCAL_YEAR_START_MONTH else ts.year)


def fiscal_quarter(ts: Any) -> float:
    if ts is None or pd.isna(ts):
        return float("nan")
    return float(((pd.Timestamp(ts).month - FISCAL_YEAR_START_MONTH) % 12) // 3 + 1)


def fiscal_start(fy: int) -> pd.Timestamp:
    return pd.Timestamp(year=fy - 1, month=FISCAL_YEAR_START_MONTH, day=1)


def fiscal_quarter_end(fy: int, q: int) -> pd.Timestamp:
    """Calendar end date of a fiscal quarter (Q1 FY2027 ends 30 Jun 2026)."""
    return fiscal_start(fy) + pd.DateOffset(months=3 * q) - pd.Timedelta(days=1)


def rating_bucket(value: Any) -> str:
    if value is None or pd.isna(value):
        return UNKNOWN
    v = float(value)
    if v < 2.5:
        return RATING_BUCKET_ORDER[0]
    if v < 4.0:
        return RATING_BUCKET_ORDER[1]
    if v < 6.0:
        return RATING_BUCKET_ORDER[2]
    if v < 10.0:
        return RATING_BUCKET_ORDER[3]
    return RATING_BUCKET_ORDER[4]


def platform_family(name: Any) -> str:
    """'S144-3MW' -> 'S144'; labels without a model -> 'Unknown'."""
    if name is None or pd.isna(name):
        return UNKNOWN
    m = re.match(r"^(S\d{2,3})", str(name).upper().replace(" ", ""))
    return m.group(1) if m else UNKNOWN


def product_series(platform: Any) -> str:
    fam = platform_family(platform)
    if fam == UNKNOWN:
        return UNKNOWN
    n = int(fam[1:])
    if n >= 170:
        return SERIES_ORDER[0]
    if n >= 130:
        return SERIES_ORDER[1]
    if n >= 120:
        return SERIES_ORDER[2]
    return SERIES_ORDER[3]


def customer_group(name: Any) -> str:
    if name is None or pd.isna(name):
        return UNKNOWN
    text = str(name).strip()
    if text.lower() in {"", "unknown", "nan", "none"}:
        return UNKNOWN
    low = text.lower()
    for pattern, group in CUSTOMER_GROUPS:
        if re.search(pattern, low):
            return group
    return text


def customer_type(group: Any) -> str:
    if group is None or group == UNKNOWN:
        return UNKNOWN
    return "PSU" if re.search(PSU_PATTERN, str(group).lower()) else "Private / IPP / C&I"


def prepare_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns the analytics need (does not modify the input).

    Suzlon sells in India only, so the 'country_clean' column used by the shared structure analytics holds the Indian state.
    """
    o = orders.copy()
    o["customer_raw"] = o["customer"]
    o["customer"] = o["customer_raw"].map(customer_group)
    o["customer_type"] = o["customer"].map(customer_type)
    o["country_clean"] = np.where(o["country"].eq("India"), o["state"], o["country"])
    o["multi_country"] = o["country_clean"].isin(MULTI_COUNTRY_LABELS)
    o["date_known"] = o["order_date"].notna()
    mid_year = pd.to_datetime(o["order_year"].astype(int).astype(str) + "-07-01")
    o["date_eff"] = o["order_date"].where(o["date_known"], mid_year)
    quarter_end = o["order_date"] + pd.offsets.QuarterEnd(0)
    o["days_to_quarter_end"] = (quarter_end - o["order_date"]).dt.days
    o["in_quarter_end_window"] = (o["days_to_quarter_end"] < QUARTER_END_WINDOW_DAYS) & o["date_known"]
    o["order_quarter_label"] = o["order_year"].astype(str) + "-Q" + o["order_quarter"].astype("Int64").astype(str)
    o["fiscal_year"] = o["order_date"].map(fiscal_year)
    o["fiscal_quarter"] = o["order_date"].map(fiscal_quarter)
    o["series"] = o["primary_platform"].map(product_series)
    o["is_mega"] = o["size_mw"] >= MEGA_MW
    o["is_giga"] = o["size_mw"] >= GIGA_MW
    return o


def prepare_platforms(platforms: pd.DataFrame) -> pd.DataFrame:
    p = platforms.copy()
    p["family"] = p["platform"].map(platform_family)
    p["series"] = p["platform"].map(product_series)
    p["rating_bucket"] = p["mw_rating"].map(rating_bucket)
    return p


def as_of_date(orders: pd.DataFrame) -> pd.Timestamp:
    return pd.Timestamp(orders["order_date"].max()).normalize()


def _norm_metric(name: Any) -> str:
    text = str(name).replace("–", "-").replace("—", "-").replace("�", "-")
    return re.sub(r"\s+", " ", text.strip().lower())


def eco_wide(economy: pd.DataFrame) -> pd.DataFrame:
    """Economy as year x metric with normalised (lower-case) metric names."""
    if economy is None or economy.empty:
        return pd.DataFrame()
    e = economy.copy()
    e["key"] = e["metric"].map(_norm_metric)
    return e.pivot_table(index="year", columns="key", values="value", aggfunc="first").sort_index()


def eco_series(wide: pd.DataFrame, *candidates: str) -> pd.Series:
    for cand in candidates:
        key = _norm_metric(cand)
        if key in wide.columns:
            return wide[key].dropna()
    return pd.Series(dtype=float)


def load_quarterly_results(path: Path | None = None) -> dict[str, Any] | None:
    """Suzlon's quarterly results (deliveries, revenue, EBITDA, PAT, order book) by fiscal quarter."""
    path = path or reported_results_path()
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    q = pd.DataFrame(raw.get("quarterly", []))
    if q.empty:
        return None
    q = q.sort_values(["fy", "quarter"]).reset_index(drop=True)
    q["period_end"] = [fiscal_quarter_end(int(a), int(b)) for a, b in zip(q["fy"], q["quarter"])]
    q["label"] = "Q" + q["quarter"].astype(int).astype(str) + " FY" + (q["fy"].astype(int) % 100).astype(str).str.zfill(2)
    return {
        "quarterly": q,
        "fy_totals": {int(k): v for k, v in raw.get("fy_totals", {}).items()},
        "guidance": raw.get("guidance", {}),
        "source": raw.get("source", ""),
        "retrieved": raw.get("retrieved", ""),
        "notes": raw.get("notes", ""),
    }


def load_supplement_meta(path: Path | None = None) -> dict[str, Any]:
    path = path or supplement_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: raw.get(k) for k in ("orders_checked_through", "orders_check_note", "description", "cross_checks", "stated_fy_orders")}


def safe_div(a: float, b: float) -> float:
    if b is None or a is None or pd.isna(a) or pd.isna(b) or b == 0:
        return float("nan")
    return float(a) / float(b)


def pct_change(new: float, old: float) -> float:
    """(new/old - 1) as a fraction; NaN when the base is missing or zero."""
    if old is None or pd.isna(old) or old == 0 or new is None or pd.isna(new):
        return float("nan")
    return float(new) / float(old) - 1.0


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(values[mask], weights=weights[mask]))
