# Suzlon Sales Dashboard

Streamlit dashboard for Suzlon order-intake and economy data.

## Data inputs

- `Suzlon_data_2026.xls` (orders + economy sheet)
- Annual reports folder:
  - `C:\Users\forsk\Documents\data\windturbinedata\Suzlon\reports`

## Build parsed dataset

```powershell
python -m pip install -r requirements.txt
python build_suzlon_data.py
```

This generates:

- `data_cache/suzlon_parsed_data.pkl`
- `data/suzlon_economy_review.xlsx`
- `data/inr_eur_yearly_avg.json`

## Run dashboard

```powershell
python -m streamlit run app.py
```

## INR to EUR conversion

Financial values labeled as INR Cr are converted using:

- `EUR million = INR Cr * 10 / yearly average EURINR`
- FX source: Frankfurter API (ECB reference rates)

Converted values are approximate and intended for comparability.
