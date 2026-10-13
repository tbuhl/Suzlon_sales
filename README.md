# Suzlon Sales Dashboard

Streamlit dashboard for Suzlon order-intake, delivery and economy data.

## What it includes
- **Executive Briefing**: deliveries, revenue, EBITDA margin, order book and announced orders, with eleven auto-generated, number-backed findings and a watch list.
- **Intelligence Lab** (choose a section at the top):
  - `Momentum & Outlook`: quarterly results, order book and implied order inflow, fiscal-year seasonality arithmetic against the margin guidance, announced orders by fiscal year, INR/EUR economics.
  - `Market Structure` (respects the sidebar filters): order-size lumpiness, product series (S95-S111, S120, S133/S144, S175), Indian states.
  - `Accounts`: account radar and re-engagement watchlist, customer type (PSU vs private).
  - `Compare Lab`: head-to-head profile of two states, customer types, customers or platform families.
  - `Data Quality`: checks with severity, field completeness, record-level detail, definitions.
- The original tabs: economy summary, year-by-year, across years, platform analytics, India state map, correlations, information.

## Data inputs
- `Suzlon_data_2026.xls` (orders + economy sheet; not committed)
- Annual reports folder: `C:\Users\forsk\Documents\data\windturbinedata\Suzlon\reports`
- `data/suzlon_orders_supplement.json` - orders announced after the last workbook row (17 Dec 2025), from Suzlon press releases and trade press
  (size = turbines x rated MW), FY26 economy rows, cumulative-partnership statements used as cross-checks, and the date the order list was last checked.
- `data/suzlon_quarterly_results.json` - quarterly deliveries (MW), revenue, EBITDA, PAT (INR crore) and order book (MW) by fiscal quarter, FY totals and the FY27 EBITDA guidance.

## Build parsed dataset
```powershell
python -m pip install -r requirements.txt
python build_suzlon_data.py                  # parses the workbook, merges the supplement, re-reads the annual reports (slow)
python build_suzlon_data.py --reuse-reports  # same, but keeps the annual-report extraction from the existing cache
```
This generates `data_cache/suzlon_parsed_data.pkl` (committed, the app runs from it), `data/suzlon_economy_review.xlsx` and `data/inr_eur_yearly_avg.json`.

## Run dashboard
```powershell
python -m streamlit run app.py
```

## Method notes
- **Fiscal year** ends 31 March (FY27 = April 2026 - March 2027; Q1 = April-June). Order sheets are by calendar year; the Intelligence Lab regroups announced orders by fiscal year.
- **Implied order inflow** = closing order book - opening order book + deliveries (Suzlon does not report quarterly order intake). Order books are rounded to 0.1 GW, so a quarter is good to about 100 MW. Announced orders cover about two thirds of the inflow implied for FY26.
- **Seasonality arithmetic**: the quarters reported so far are scaled with the quarterly shares of the last complete fiscal year (FY26). With one complete year of history it is an illustration, not a forecast.
- **Customers** appear under several spellings; the intelligence layer groups them (for example TPREL and Tata Power Renewable; JSP Green Wind and Jindal Renewables).
- **State analytics**: every order is in India, so the shared geography code runs on states.
- **PAT** in FY26 includes a non-cash deferred tax gain; EBITDA is the cleaner measure. The workbook's `staff cost [M€]` row holds values of INR-crore size and is treated as INR crore.

## INR to EUR conversion
Financial values labeled as INR Cr are converted using:

- `EUR million = INR Cr * 10 / yearly average EURINR`
- FX source: Frankfurter API (ECB reference rates), using the calendar year of the fiscal-year label (FY26 -> 2026; the current year averages only the days elapsed)

Converted values are approximate and intended for comparability.

## Updating
1. Add new orders to the workbook (or to `orders` in `data/suzlon_orders_supplement.json` until the workbook is updated) and the new quarter to `data/suzlon_quarterly_results.json`.
2. `python build_suzlon_data.py --reuse-reports`, then `python -m pytest tests`.
3. Commit the JSON files and the rebuilt cache.

## Tests
```powershell
python -m pip install pytest
python -m pytest tests
```
The tests check each analytic against an independent brute-force calculation, the supplement orders against the cache, and the quarterly results against the stated fiscal-year totals.
