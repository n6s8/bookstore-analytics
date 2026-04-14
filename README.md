# Bookstore Analytics

Data analysis pipeline for bookstore sales with multi-dataset comparison, user reconciliation, and interactive dashboard.

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run analysis:
```bash
python analyze.py
```

This generates:
- `results.json` - Analysis results
- `chart_*.png` - Daily revenue charts for each dataset

3. View dashboard:
Open `dashboard.html` in a web browser.

## What You Get

- Top 5 revenue days per dataset
- Unique user count (after identity reconciliation)
- Unique author sets
- Most popular author by sales
- Top customer identification
- Daily revenue time series charts
- Interactive dashboard with 3 dataset tabs

## Data Processing

- Price normalization: EUR converted to USD (1:1.2 rate)
- User reconciliation: Matching by email or phone
- Timestamp parsing: Handles multiple datetime formats
- Data cleaning: Removes duplicates and malformed entries

## Requirements

Python 3.8+, pandas, numpy, matplotlib, pyyaml, pyarrow
