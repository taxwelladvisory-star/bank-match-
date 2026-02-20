# Bank Match (Accountrix AI)

Streamlit SPA for privacy-first bank reconciliation with batch matching.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Highlights

- Smart paste ingestion for books and bank tables (Excel/Tally style tab-delimited data).
- Automatic normalization of dates/amounts and running balance calculations.
- Multi-pass batch matching engine:
  - Pass 1 exact date/amount/side.
  - Pass 2 ±2 day tolerance.
  - Pass 3 cheque-aware ±5 business-day tolerance (skips Sundays and second Saturdays).
  - Pass 4 unresolved equal-amount conflicts marked for manual verification.
- Disclosure Summary report for audit dossier workflows.
- Zero-storage behavior with `st.session_state.clear()` control.
