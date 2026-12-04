# QRPA Group Project – Expedia hotel ranking

Rank the hotels of each Expedia search by **expected gross booking revenue**:

```
Score = P(click) × P(book | click) × price × nights × rooms × 1.137
```

The whole analysis (Phases 1–4 of the brief) runs in one notebook, `notebooks/QRPA_Group_Project_Final.ipynb`. Reusable code lives in `functions/`.

## Folder layout

```
Group Project/
├── README.md
├── docs/                      brief (QRPA group project.pdf) and data description (.xlsx)
├── data/
│   ├── raw/                   QPRA group project data.csv (never edited)
│   └── processed/             outputs written by the notebook (ips_per_search.csv)
├── functions/
│   ├── cleaning.py            Phase 1: load, search-level price filter, cleaning, features, folds
│   ├── modeling.py            Phases 2–3: conditional-logit click model, booking logit
│   ├── evaluation.py          Phase 4: IPS revenue per search, paired bootstrap
│   └── style.py               chart style
├── notebooks/
│   └── QRPA_Group_Project_Final.ipynb   technical appendix (run from this folder)
├── figures/                   final_position.png, final_drivers.png, final_uplift.png
└── report/                    QRPA_Project_Proposal.tex/.pdf, notebook exported to HTML
```

## How to run

Python with pandas, numpy, scipy, statsmodels, scikit-learn and matplotlib (Anaconda has all of them).

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace QRPA_Group_Project_Final.ipynb   # about 10 seconds
```

Seed 42 throughout; every number in `report/QRPA_Project_Proposal.pdf` comes from this run.

## Preprocessing decisions

- **Page-wide price errors:** drop the whole search if the median of displayed price ÷ historical price (`exp(prop_log_historical_price)`) is below 0.2 or above 5; if no historical price is available, drop it if the median price is outside $10–$5,000. Removes 14 searches (mostly site 5, e.g. a currency-conversion error). Rule adapted from Kaspar's preprocessing.
- **Remaining single prices:** flag and clip to [$10, $3,500] (52 rows).
- **Revenue if booked:** `R = 1.137 × price × nights × rooms` (1.137 = median of gross bookings ÷ price × nights × rooms).
- **Missing values:** impute and add a 0/1 flag for each field (location score 2 → 25th percentile of the destination; distance → destination median; review score null vs 0 = no reviews; star rating 0 and historical price 0 flagged). Imputation uses features only, never outcomes.
- **Competitors:** counts across the 8 competitors (Expedia cheaper / pricier / competitor sold out).
- **Outcome columns:** `gross_bookings_usd` is never a feature but is kept to validate revenue in Phase 4.
- **Train/test:** 5-fold cross-fitting by `srch_id`, stratified by (random_bool, has a booking); each search is scored by models that never saw it.

## Rules

- Never use `position`, `click_bool`, `booking_bool` or `gross_bookings_usd` as scoring features (`position` is used only to estimate the position effect).
- Change shared code in `functions/`, then re-run the notebook so the report and figures stay in sync.
- Keep the AI prompt log; it is submitted with the technical appendix.
