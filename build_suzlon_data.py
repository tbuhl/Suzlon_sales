from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from pypdf import PdfReader

APP_DIR = Path(__file__).resolve().parent
WORKBOOK = APP_DIR / "Suzlon_data_2026.xls"
REPORTS_DIR = Path(r"C:\Users\forsk\Documents\data\windturbinedata\Suzlon\reports")
DATA_DIR = APP_DIR / "data"
CACHE_DIR = APP_DIR / "data_cache"
CACHE_FILE = CACHE_DIR / "suzlon_parsed_data.pkl"
REVIEW_XLSX = DATA_DIR / "suzlon_economy_review.xlsx"
FX_JSON = DATA_DIR / "inr_eur_yearly_avg.json"
SUPPLEMENT_JSON = DATA_DIR / "suzlon_orders_supplement.json"
QUARTERLY_JSON = DATA_DIR / "suzlon_quarterly_results.json"


def clean_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).replace("\xa0", " ").replace("\u202f", " ").strip()
    if not text:
        return None
    if text.lower() in {"nan", "none", "nat", "na", "n/a"}:
        return None
    return text


def to_float(value: Any) -> float:
    if isinstance(value, (int, np.integer)):
        return float(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if not math.isnan(float(value)) else np.nan

    text = clean_text(value)
    if text is None:
        return np.nan

    compact = text.replace(" ", "").replace("%", "")
    compact = compact.replace(",", "")
    compact = compact.replace("(", "-").replace(")", "")
    if compact in {"", "-", "--", "?"}:
        return np.nan
    try:
        return float(compact)
    except ValueError:
        return np.nan


def parse_date(value: Any) -> pd.Timestamp | pd.NaT:
    if isinstance(value, pd.Timestamp):
        return value.normalize()
    text = clean_text(value)
    if text is None:
        return pd.NaT
    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if pd.isna(ts):
        return pd.NaT
    return pd.Timestamp(ts).normalize()


def normalize_col(col: Any) -> str:
    return re.sub(r"\s+", " ", str(col).strip().lower())


def normalize_country(value: Any) -> str:
    text = clean_text(value)
    if text is None:
        return "Unknown"
    norm = text.strip().title()
    aliases = {
        "Usa": "United States",
        "Uae": "United Arab Emirates",
    }
    return aliases.get(norm, norm)


def is_inr_cr_metric(metric: Any) -> bool:
    text = clean_text(metric)
    if text is None:
        return False
    low = text.lower()
    compact = re.sub(r"\s+", "", low)
    if "inr" in compact and "cr" in compact:
        return True
    if "crore" in low and ("revenue" in low or "income" in low or "ebit" in low or "profit" in low):
        return True
    return False


INDIA_STATE_CANONICAL = [
    "Andhra Pradesh",
    "Gujarat",
    "Karnataka",
    "Madhya Pradesh",
    "Maharashtra",
    "Rajasthan",
    "Tamil Nadu",
    "Telangana",
]

INDIA_STATE_ALIASES = {
    "andhra pradesh++": "Andhra Pradesh",
    "barmer, rajasthan": "Rajasthan",
    "sidhpur": "Gujarat",
    "95/97": None,
}


def normalize_india_state(value: Any) -> str:
    text = clean_text(value)
    if text is None:
        return "Unknown"
    low = re.sub(r"\s+", " ", text.lower()).strip()
    if low in INDIA_STATE_ALIASES:
        alias = INDIA_STATE_ALIASES[low]
        return alias if alias is not None else "Unknown"

    hits: list[tuple[int, str]] = []
    for state in INDIA_STATE_CANONICAL:
        idx = low.find(state.lower())
        if idx >= 0:
            hits.append((idx, state))
    if hits:
        hits.sort(key=lambda x: x[0])
        return hits[0][1]

    parts = re.split(r"[,&;/]|\band\b|\+", low)
    for part in parts:
        token = part.strip()
        if not token:
            continue
        for state in INDIA_STATE_CANONICAL:
            if state.lower() in token:
                return state

    return "Unknown"


def country_region_continent(country: str) -> tuple[str, str]:
    if country == "India":
        return "South Asia", "Asia"
    if country in {"United States", "Canada", "Mexico"}:
        return "North America", "Americas"
    if country in {"Brazil", "Argentina", "Chile"}:
        return "South America", "Americas"
    if country in {"Germany", "France", "Spain", "Italy", "United Kingdom", "Sweden", "Denmark", "Poland", "Turkey"}:
        return "Europe", "Europe"
    if country in {"Australia", "New Zealand"}:
        return "Oceania", "Oceania"
    if country == "Unknown":
        return "Unknown", "Unknown"
    return "Other", "Other"


def infer_fiscal_year_end(file_name: str) -> int | None:
    lower = file_name.lower()

    m = re.search(r"(20\d{2})\D+(20\d{2})", lower)
    if m:
        return max(int(m.group(1)), int(m.group(2)))

    m = re.search(r"(20\d{2})\D+([0-9]{2})", lower)
    if m:
        y1 = int(m.group(1))
        y2 = int(str(y1)[:2] + m.group(2))
        if y2 < y1:
            y2 += 100
        return y2

    m = re.search(r"fy\s*([0-9]{2})", lower)
    if m:
        yy = int(m.group(1))
        return 2000 + yy

    years = [int(y) for y in re.findall(r"20\d{2}", lower)]
    if years:
        return max(years)

    return None


def parse_economy_sheet(workbook: Path) -> pd.DataFrame:
    raw = pd.read_excel(workbook, sheet_name="economy", header=None, dtype=object)
    if raw.empty:
        return pd.DataFrame(columns=["metric", "year", "value"])

    year_row_idx = None
    year_cols: dict[int, int] = {}

    for i in range(min(8, len(raw))):
        row = raw.iloc[i]
        local = {}
        for j, val in row.items():
            y = to_float(val)
            if not math.isnan(y) and 2000 <= y <= 2035:
                local[j] = int(y)
        if len(local) >= 4:
            year_row_idx = i
            year_cols = local
            break

    if year_row_idx is None or not year_cols:
        return pd.DataFrame(columns=["metric", "year", "value"])

    records: list[dict[str, Any]] = []
    for i in range(year_row_idx + 1, len(raw)):
        metric = clean_text(raw.iat[i, 0])
        if metric is None:
            continue
        for col_idx, year in year_cols.items():
            val = to_float(raw.iat[i, col_idx])
            if math.isnan(val):
                continue
            records.append(
                {
                    "metric": metric,
                    "year": int(year),
                    "value": float(val),
                }
            )

    out = pd.DataFrame(records)
    if out.empty:
        return pd.DataFrame(columns=["metric", "year", "value"])

    out = out.groupby(["metric", "year"], as_index=False)["value"].mean()
    return out.sort_values(["metric", "year"])


def fetch_yearly_fx_rates(years: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for year in sorted(set(years)):
        url = f"https://api.frankfurter.app/{year}-01-01..{year}-12-31"
        params = {"from": "EUR", "to": "INR"}
        avg_eur_inr = np.nan
        day_count = 0
        try:
            resp = requests.get(url, params=params, timeout=25)
            resp.raise_for_status()
            payload = resp.json()
            rates = payload.get("rates", {})
            vals = []
            for d in rates.values():
                if isinstance(d, dict) and "INR" in d:
                    vals.append(float(d["INR"]))
            if vals:
                avg_eur_inr = float(np.mean(vals))
                day_count = len(vals)
        except Exception:
            pass

        rows.append(
            {
                "year": int(year),
                "avg_eur_inr": avg_eur_inr,
                "days": int(day_count),
                "source": "Frankfurter API (ECB reference rates)",
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["year", "avg_eur_inr", "days", "source"])
    return out.sort_values("year")


def convert_inr_cr_to_eur_million(economy_inr: pd.DataFrame, fx_yearly: pd.DataFrame) -> pd.DataFrame:
    if economy_inr.empty:
        return pd.DataFrame(columns=["metric", "year", "value_eur_million", "fx_eur_inr"])

    fx = fx_yearly[["year", "avg_eur_inr"]].copy()
    merged = economy_inr.merge(fx, on="year", how="left")
    merged["value_eur_million"] = (merged["value_inr_cr"] * 10.0) / merged["avg_eur_inr"]

    def metric_to_eur(metric: str) -> str:
        text = str(metric)
        text = re.sub(r"\(\s*inr\s*[_ ]?cr\s*\)", "", text, flags=re.IGNORECASE).strip()
        return f"{text} (mEUR, converted)"

    merged["metric_eur"] = merged["metric"].apply(metric_to_eur)
    out = pd.DataFrame(
        {
            "metric": merged["metric_eur"],
            "year": merged["year"],
            "value_eur_million": merged["value_eur_million"],
            "fx_eur_inr": merged["avg_eur_inr"],
        }
    )
    return out


def build_report_highlights(report_candidates: pd.DataFrame) -> pd.DataFrame:
    if report_candidates is None or report_candidates.empty:
        return pd.DataFrame(
            columns=["fiscal_year_end", "keyword", "value_candidate", "unit", "report", "page", "score", "line"]
        )

    df = report_candidates.copy()
    df["fiscal_year_end"] = pd.to_numeric(df["fiscal_year_end"], errors="coerce")
    df = df.dropna(subset=["fiscal_year_end"])
    if df.empty:
        return pd.DataFrame(
            columns=["fiscal_year_end", "keyword", "value_candidate", "unit", "report", "page", "score", "line"]
        )
    df["fiscal_year_end"] = df["fiscal_year_end"].astype(int)

    number_re = re.compile(r"-?\d[\d,]*\.?\d*")

    def parse_primary_number(text: Any) -> float:
        raw = clean_text(text)
        if raw is None:
            return np.nan
        nums = number_re.findall(raw)
        if not nums:
            return np.nan
        try:
            return float(nums[0].replace(",", ""))
        except ValueError:
            return np.nan

    def score_row(row: pd.Series) -> int:
        line = str(row.get("line", "")).lower()
        keyword = str(row.get("keyword", "")).lower()
        score = 0
        if "consolidated" in line:
            score += 3
        if "from operations" in line:
            score += 2
        if "crore" in line or " rs " in f" {line} " or "inr" in line or "₹" in line:
            score += 2
        if keyword and keyword in line:
            score += 1
        if "as against" in line or "previous year" in line:
            score -= 1
        if "share" in line or "option" in line:
            score -= 1
        return score

    df["value_candidate"] = df["numbers"].apply(parse_primary_number)
    df["score"] = df.apply(score_row, axis=1)
    df["page"] = pd.to_numeric(df["page"], errors="coerce")
    df["unit"] = "INR Cr (candidate)"

    best = (
        df.sort_values(["fiscal_year_end", "keyword", "score", "page"], ascending=[True, True, False, True])
        .groupby(["fiscal_year_end", "keyword"], as_index=False)
        .first()
    )

    cols = ["fiscal_year_end", "keyword", "value_candidate", "unit", "report", "page", "score", "line"]
    return best[cols].sort_values(["fiscal_year_end", "keyword"])


def first_value(row: pd.Series, candidates: list[str]) -> Any:
    for col in candidates:
        if col in row.index:
            value = row[col]
            if clean_text(value) is not None:
                return value
    return None


def parse_orders_workbook(workbook: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    xl = pd.ExcelFile(workbook)
    year_sheets = []
    for name in xl.sheet_names:
        m = re.fullmatch(r"\s*(20\d{2})\s*", str(name))
        if m:
            year_sheets.append((name, int(m.group(1))))
    year_sheets = sorted(year_sheets, key=lambda x: x[1])

    order_rows: list[dict[str, Any]] = []
    platform_rows: list[dict[str, Any]] = []

    slot_specs = [
        {
            "slot": 1,
            "qty": ["#", "no1", "numberofturbines"],
            "platform": ["platform", "platform1", "turbinetype"],
            "rotor": ["rotor", "rotor1"],
            "mw": ["mw", "mw1"],
        },
        {
            "slot": 2,
            "qty": ["#.1", "no2"],
            "platform": ["multi platform", "platform2"],
            "rotor": ["rotor.1", "rotor2"],
            "mw": ["mw.1", "mw2"],
        },
        {
            "slot": 3,
            "qty": ["#.2", "no3"],
            "platform": ["multi platform.1", "platform3"],
            "rotor": ["rotor.2", "rotor3"],
            "mw": ["mw.2", "mw3"],
        },
    ]

    for sheet_name, sheet_year in year_sheets:
        raw = pd.read_excel(workbook, sheet_name=sheet_name, dtype=object)
        raw.columns = [str(c).strip() for c in raw.columns]
        norm_map = {normalize_col(c): c for c in raw.columns}

        for idx, row in raw.iterrows():
            order_date = parse_date(first_value(row, [norm_map.get("date", "date")]))
            size_mw = to_float(first_value(row, [norm_map.get("size [mw]", "size [MW]"), norm_map.get("mwsize", "MWsize")]))
            if math.isnan(size_mw):
                continue

            country = normalize_country(first_value(row, [norm_map.get("country", "country")]))
            region, continent = country_region_continent(country)
            customer = clean_text(first_value(row, [norm_map.get("customer", "customer")])) or "Unknown"
            wind_farm = clean_text(
                first_value(
                    row,
                    [
                        norm_map.get("wind farm", "wind farm "),
                        norm_map.get("wind farm ", "wind farm "),
                        norm_map.get("windfarm", "windfarm"),
                    ],
                )
            ) or "Unknown"
            state_raw = clean_text(
                first_value(
                    row,
                    [
                        norm_map.get("state", "state"),
                        norm_map.get("wind farm", "wind farm "),
                        norm_map.get("wind farm ", "wind farm "),
                        norm_map.get("windfarm", "windfarm"),
                    ],
                )
            ) or "Unknown"
            state = normalize_india_state(state_raw)

            order_id = f"{sheet_year}_{idx:04d}"
            order_year = int(order_date.year) if pd.notna(order_date) else sheet_year
            order_quarter = int(order_date.quarter) if pd.notna(order_date) else np.nan

            order_data = {
                "order_id": order_id,
                "sheet_name": sheet_name,
                "sheet_year": sheet_year,
                "order_date": order_date,
                "order_year": order_year,
                "order_quarter": order_quarter,
                "country": country,
                "region": region,
                "continent": continent,
                "service_scheme": "Unknown",
                "service_time_years": np.nan,
                "customer": customer,
                "wind_farm": wind_farm,
                "state_raw": state_raw,
                "state": state,
                "size_mw": size_mw,
                "delivery_q": np.nan,
                "delivery_year": np.nan,
                "delivery_days": np.nan,
            }

            slots_added = []
            for spec in slot_specs:
                qty = np.nan
                platform = None
                rotor = np.nan
                mw_rating = np.nan

                for key in spec["qty"]:
                    if key in norm_map:
                        qty = to_float(row[norm_map[key]])
                        if not math.isnan(qty):
                            break

                for key in spec["platform"]:
                    if key in norm_map:
                        platform = clean_text(row[norm_map[key]])
                        if platform is not None:
                            break

                for key in spec["rotor"]:
                    if key in norm_map:
                        rotor = to_float(row[norm_map[key]])
                        if not math.isnan(rotor):
                            break

                for key in spec["mw"]:
                    if key in norm_map:
                        mw_rating = to_float(row[norm_map[key]])
                        if not math.isnan(mw_rating):
                            break

                if platform is None and math.isnan(qty) and math.isnan(rotor) and math.isnan(mw_rating):
                    continue

                slot_mw = qty * mw_rating if (not math.isnan(qty) and not math.isnan(mw_rating)) else np.nan
                platform_rows.append(
                    {
                        "order_id": order_id,
                        "sheet_year": sheet_year,
                        "order_year": order_year,
                        "order_date": order_date,
                        "country": country,
                        "region": region,
                        "continent": continent,
                        "service_scheme": "Unknown",
                        "service_time_years": np.nan,
                        "customer": customer,
                        "wind_farm": wind_farm,
                        "state_raw": state_raw,
                        "state": state,
                        "delivery_q": np.nan,
                        "delivery_year": np.nan,
                        "delivery_days": np.nan,
                        "order_size_mw": size_mw,
                        "slot": spec["slot"],
                        "platform": platform or "Unknown",
                        "turbines_qty": qty,
                        "rotor_m": rotor,
                        "mw_rating": mw_rating,
                        "slot_mw": slot_mw,
                    }
                )
                slots_added.append(len(platform_rows) - 1)

            if slots_added:
                first_idx = slots_added[0]
                order_data["primary_platform"] = platform_rows[first_idx]["platform"]
                if len(slots_added) == 1 and not math.isnan(size_mw):
                    if math.isnan(platform_rows[first_idx]["slot_mw"]):
                        platform_rows[first_idx]["slot_mw"] = size_mw
            else:
                fallback_platform = clean_text(first_value(row, [norm_map.get("platform", "platform"), norm_map.get("platform1", "platform1"), norm_map.get("turbinetype", "TurbineType")])) or "Unknown"
                order_data["primary_platform"] = fallback_platform
                platform_rows.append(
                    {
                        "order_id": order_id,
                        "sheet_year": sheet_year,
                        "order_year": order_year,
                        "order_date": order_date,
                        "country": country,
                        "region": region,
                        "continent": continent,
                        "service_scheme": "Unknown",
                        "service_time_years": np.nan,
                        "customer": customer,
                        "wind_farm": wind_farm,
                        "state_raw": state_raw,
                        "state": state,
                        "delivery_q": np.nan,
                        "delivery_year": np.nan,
                        "delivery_days": np.nan,
                        "order_size_mw": size_mw,
                        "slot": 0,
                        "platform": fallback_platform,
                        "turbines_qty": np.nan,
                        "rotor_m": np.nan,
                        "mw_rating": np.nan,
                        "slot_mw": size_mw,
                    }
                )

            order_rows.append(order_data)

    orders = pd.DataFrame(order_rows)
    platforms = pd.DataFrame(platform_rows)

    if orders.empty:
        return orders, platforms

    for col in ["size_mw", "service_time_years", "delivery_days"]:
        orders[col] = pd.to_numeric(orders[col], errors="coerce")

    for col in ["turbines_qty", "rotor_m", "mw_rating", "slot_mw", "order_size_mw"]:
        if col in platforms.columns:
            platforms[col] = pd.to_numeric(platforms[col], errors="coerce")

    order_platform_mw = platforms.groupby("order_id")["slot_mw"].sum(min_count=1)
    order_turbines = platforms.groupby("order_id")["turbines_qty"].sum(min_count=1)
    orders["platform_mw_sum"] = orders["order_id"].map(order_platform_mw)
    orders["turbines_qty_sum"] = orders["order_id"].map(order_turbines)
    orders["mw_gap"] = orders["size_mw"] - orders["platform_mw_sum"]

    return orders, platforms


def load_supplement() -> dict[str, Any]:
    """Orders and economy rows announced after the last row of the workbook (data/suzlon_orders_supplement.json)."""
    if not SUPPLEMENT_JSON.exists():
        return {}
    try:
        return json.loads(SUPPLEMENT_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def merge_supplement_orders(orders: pd.DataFrame, platforms: pd.DataFrame, supplement: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append the supplement orders (same columns as the workbook parse); rows already in the workbook are skipped."""
    rows = supplement.get("orders", [])
    if not rows:
        return orders, platforms
    existing = {(pd.Timestamp(d).normalize(), round(float(m), 1)) for d, m in zip(orders["order_date"], orders["size_mw"]) if pd.notna(d)}
    counters: dict[int, int] = {}
    for oid in orders["order_id"]:
        year, n = str(oid).split("_")
        counters[int(year)] = max(counters.get(int(year), -1), int(n))
    new_orders, new_platforms = [], []
    for r in sorted(rows, key=lambda x: x["date"]):
        date = pd.Timestamp(r["date"]).normalize()
        size = float(r["size_mw"])
        if (date, round(size, 1)) in existing:
            continue
        year = int(date.year)
        counters[year] = counters.get(year, -1) + 1
        order_id = f"{year}_{counters[year]:04d}"
        state_raw = clean_text(r.get("state")) or "Unknown"
        state = normalize_india_state(state_raw)
        country = normalize_country(r.get("country", "India"))
        region, continent = country_region_continent(country)
        customer = clean_text(r.get("customer")) or "Unknown"
        common = {
            "country": country, "region": region, "continent": continent, "service_scheme": "Unknown", "service_time_years": np.nan,
            "customer": customer, "wind_farm": clean_text(r.get("wind_farm")) or "Unknown", "state_raw": state_raw, "state": state,
            "delivery_q": np.nan, "delivery_year": np.nan, "delivery_days": np.nan,
        }
        qty, mw_rating = float(r["turbines"]), float(r["mw_rating"])
        platform = clean_text(r.get("platform")) or "Unknown"
        new_orders.append(
            {
                "order_id": order_id, "sheet_name": "press releases", "sheet_year": year, "order_date": date, "order_year": year,
                "order_quarter": int(date.quarter), **common, "size_mw": size, "primary_platform": platform,
            }
        )
        new_platforms.append(
            {
                "order_id": order_id, "sheet_year": year, "order_year": year, "order_date": date, **common,
                "order_size_mw": size, "slot": 1, "platform": platform, "turbines_qty": qty,
                "rotor_m": float(r["rotor_m"]), "mw_rating": mw_rating, "slot_mw": qty * mw_rating,
            }
        )
    if not new_orders:
        return orders, platforms
    orders = pd.concat([orders, pd.DataFrame(new_orders)], ignore_index=True)
    platforms = pd.concat([platforms, pd.DataFrame(new_platforms)], ignore_index=True)
    mw = platforms.groupby("order_id")["slot_mw"].sum(min_count=1)
    qty = platforms.groupby("order_id")["turbines_qty"].sum(min_count=1)
    orders["platform_mw_sum"] = orders["order_id"].map(mw)
    orders["turbines_qty_sum"] = orders["order_id"].map(qty)
    orders["mw_gap"] = orders["size_mw"] - orders["platform_mw_sum"]
    return orders, platforms


def merge_supplement_economy(economy_raw: pd.DataFrame, supplement: dict[str, Any]) -> pd.DataFrame:
    rows = supplement.get("economy", [])
    if not rows:
        return economy_raw
    add = pd.DataFrame([{"metric": r["metric"], "year": int(r["year"]), "value": float(r["value"])} for r in rows])
    out = pd.concat([economy_raw[["metric", "year", "value"]], add], ignore_index=True)
    return out.drop_duplicates(["metric", "year"], keep="first").sort_values(["metric", "year"]).reset_index(drop=True)


def extract_report_candidates(reports_dir: Path) -> pd.DataFrame:
    if not reports_dir.exists():
        return pd.DataFrame(columns=["report", "fiscal_year_end", "page", "keyword", "line", "numbers"])

    keywords = {
        "revenue": re.compile(r"\b(revenue|income from operations|total income)\b", re.IGNORECASE),
        "ebitda": re.compile(r"\bebitda\b", re.IGNORECASE),
        "ebit": re.compile(r"\bebit\b", re.IGNORECASE),
        "profit_after_tax": re.compile(r"\b(profit after tax|pat|net profit|loss after tax)\b", re.IGNORECASE),
        "order_book": re.compile(r"\b(order book|orderbook)\b", re.IGNORECASE),
        "net_worth": re.compile(r"\bnet worth\b", re.IGNORECASE),
        "debt": re.compile(r"\b(net debt|debt)\b", re.IGNORECASE),
        "cash": re.compile(r"\bcash\b", re.IGNORECASE),
    }
    number_re = re.compile(r"\(?-?\d[\d,]*\.?\d*\)?")

    rows: list[dict[str, Any]] = []
    pdfs = sorted([p for p in reports_dir.glob("*.pdf") if p.is_file()])

    for pdf in pdfs:
        fy = infer_fiscal_year_end(pdf.name)
        try:
            reader = PdfReader(str(pdf))
        except Exception:
            continue

        for page_no, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                continue
            if not text:
                continue

            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            for line in lines:
                low = line.lower()
                if "suzlon" in low and len(line) < 20:
                    continue

                matched_keys = [k for k, rx in keywords.items() if rx.search(line)]
                if not matched_keys:
                    continue

                nums = [n for n in number_re.findall(line) if re.search(r"\d", n)]
                if not nums:
                    continue

                # Prefer lines likely to be financial values in INR Cr context.
                line_low = line.lower()
                if not ("cr" in line_low or "rs" in line_low or "inr" in line_low or "₹" in line_low or "order" in line_low):
                    continue

                for key in matched_keys:
                    rows.append(
                        {
                            "report": pdf.name,
                            "fiscal_year_end": fy,
                            "page": page_no,
                            "keyword": key,
                            "line": line[:500],
                            "numbers": "; ".join(nums[:8]),
                        }
                    )

    if not rows:
        return pd.DataFrame(columns=["report", "fiscal_year_end", "page", "keyword", "line", "numbers"])

    out = pd.DataFrame(rows)
    out = out.drop_duplicates(subset=["report", "page", "keyword", "line"])
    return out.sort_values(["fiscal_year_end", "report", "page", "keyword"], na_position="last")


def build_review_excel(
    economy_raw: pd.DataFrame,
    economy_inr: pd.DataFrame,
    economy_eur: pd.DataFrame,
    fx_yearly: pd.DataFrame,
    report_candidates: pd.DataFrame,
    report_highlights: pd.DataFrame,
    review_path: Path,
) -> None:
    review_path.parent.mkdir(parents=True, exist_ok=True)

    raw_wide = economy_raw.pivot(index="metric", columns="year", values="value") if not economy_raw.empty else pd.DataFrame()
    inr_wide = economy_inr.pivot(index="metric", columns="year", values="value_inr_cr") if not economy_inr.empty else pd.DataFrame()
    eur_wide = economy_eur.pivot(index="metric", columns="year", values="value_eur_million") if not economy_eur.empty else pd.DataFrame()

    note_rows = [
        ["Unit conversion", "INR Cr -> EUR million"],
        ["Formula", "EUR million = INR Cr * 10 / (average EURINR for year)"],
        ["FX source", "Frankfurter API (ECB reference rates)"] ,
        ["Assumption", "Yearly arithmetic average of available daily EURINR rates"],
        ["Caution", "Converted values are approximate and sensitive to FX averaging method."],
    ]
    notes = pd.DataFrame(note_rows, columns=["Item", "Value"])

    with pd.ExcelWriter(review_path, engine="openpyxl") as writer:
        economy_raw.to_excel(writer, sheet_name="economy_raw_long", index=False)
        raw_wide.to_excel(writer, sheet_name="economy_raw_wide")
        economy_inr.to_excel(writer, sheet_name="economy_inr_cr_long", index=False)
        inr_wide.to_excel(writer, sheet_name="economy_inr_cr_wide")
        economy_eur.to_excel(writer, sheet_name="economy_eur_million_long", index=False)
        eur_wide.to_excel(writer, sheet_name="economy_eur_million_wide")
        fx_yearly.to_excel(writer, sheet_name="fx_rates", index=False)
        report_highlights.to_excel(writer, sheet_name="report_highlights", index=False)
        report_candidates.to_excel(writer, sheet_name="report_candidates", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)


def build_dataset(reuse_reports: bool = False) -> None:
    """Build the cache. ``reuse_reports`` keeps the annual-report extraction from the existing cache (it is slow)."""
    if not WORKBOOK.exists():
        raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    supplement = load_supplement()
    economy_raw = merge_supplement_economy(parse_economy_sheet(WORKBOOK), supplement)
    economy_inr = (
        economy_raw[economy_raw["metric"].apply(is_inr_cr_metric)]
        .rename(columns={"value": "value_inr_cr"})
        .copy()
    )
    years = sorted(economy_inr["year"].dropna().astype(int).unique().tolist()) if not economy_inr.empty else []
    fx_yearly = fetch_yearly_fx_rates(years)
    economy_eur = convert_inr_cr_to_eur_million(economy_inr, fx_yearly)

    old = pd.read_pickle(CACHE_FILE) if (reuse_reports and CACHE_FILE.exists()) else {}
    if old.get("report_candidates") is not None and len(old.get("report_candidates")):
        report_candidates = old["report_candidates"]
        report_highlights = old.get("report_highlights", build_report_highlights(report_candidates))
    else:
        report_candidates = extract_report_candidates(REPORTS_DIR)
        report_highlights = build_report_highlights(report_candidates)

    orders, platforms = parse_orders_workbook(WORKBOOK)
    orders, platforms = merge_supplement_orders(orders, platforms, supplement)
    unannounced = pd.DataFrame(columns=["sheet_name", "sheet_year", "quarter", "unannounced_mw"])

    app_frames: list[pd.DataFrame] = []
    if not economy_raw.empty:
        raw_app = economy_raw[["metric", "year", "value"]].copy()
        raw_app["metric"] = raw_app["metric"].astype(str)
        app_frames.append(raw_app)

    if not economy_eur.empty:
        eur_app = economy_eur.rename(columns={"value_eur_million": "value"}).copy()
        app_frames.append(eur_app[["metric", "year", "value"]].copy())

    if not orders.empty:
        yearly_orders = (
            orders.groupby("order_year", as_index=False)
            .agg(
                ordered_mw=("size_mw", "sum"),
                orders=("order_id", "nunique"),
                avg_order_mw=("size_mw", "mean"),
            )
            .sort_values("order_year")
        )
        derived_rows = []
        for _, r in yearly_orders.iterrows():
            y = int(r["order_year"])
            derived_rows.extend(
                [
                    {"metric": "Order intake (MW)", "year": y, "value": float(r["ordered_mw"])},
                    {"metric": "Orders (#)", "year": y, "value": float(r["orders"])},
                    {"metric": "Average order size (MW)", "year": y, "value": float(r["avg_order_mw"])},
                ]
            )
        if derived_rows:
            app_frames.append(pd.DataFrame(derived_rows))

    economy_app = pd.concat(app_frames, ignore_index=True) if app_frames else pd.DataFrame(columns=["metric", "year", "value"])

    payload = {
        "cache_key": f"{WORKBOOK.resolve()}::{WORKBOOK.stat().st_mtime_ns}::{WORKBOOK.stat().st_size}",
        "workbook_path": str(WORKBOOK.resolve()),
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "economy": economy_app,
        "orders": orders,
        "platforms": platforms,
        "unannounced": unannounced,
        "economy_inr_cr": economy_inr,
        "economy_raw": economy_raw,
        "economy_eur_million": economy_eur,
        "fx_yearly": fx_yearly,
        "report_candidates": report_candidates,
        "report_highlights": report_highlights,
    }
    pd.to_pickle(payload, CACHE_FILE)

    build_review_excel(
        economy_raw=economy_raw,
        economy_inr=economy_inr,
        economy_eur=economy_eur,
        fx_yearly=fx_yearly,
        report_candidates=report_candidates,
        report_highlights=report_highlights,
        review_path=REVIEW_XLSX,
    )
    FX_JSON.write_text(fx_yearly.to_json(orient="records", indent=2), encoding="utf-8")

    print("Built Suzlon dataset")
    print("economy rows:", len(economy_app), "orders:", len(orders), "platforms:", len(platforms))
    print("review excel:", REVIEW_XLSX)
    print("cache:", CACHE_FILE)


if __name__ == "__main__":
    import sys

    build_dataset(reuse_reports="--reuse-reports" in sys.argv)
