import io
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Bank Match (Accountrix AI)", layout="wide")


EXPECTED_COLUMNS = ["Date", "Particulars", "Debit", "Credit"]


@dataclass
class MatchPair:
    bank_index: int
    book_index: int
    pass_name: str


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .glass-card {
            background: rgba(255, 255, 255, 0.16);
            border-radius: 16px;
            padding: 1rem;
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255,255,255,0.25);
        }
        .ticker {
            position: sticky;
            bottom: 0;
            background: linear-gradient(90deg, #111827, #1f2937);
            color: #f8fafc;
            padding: 10px 12px;
            border-radius: 10px;
            margin-top: 8px;
            font-weight: 600;
        }
        .blue-hint {
            color: #2563eb;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def parse_amount(value) -> float:
    if pd.isna(value):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^0-9.\-]", "", str(value))
    if cleaned in {"", "-", ".", "-."}:
        return 0.0
    return float(cleaned)


def normalize_date(value) -> pd.Timestamp:
    if pd.isna(value) or str(value).strip() == "":
        return pd.NaT
    return pd.to_datetime(value, errors="coerce", dayfirst=True)


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    out = df[EXPECTED_COLUMNS].copy()
    out["Date"] = out["Date"].apply(normalize_date)
    out["Particulars"] = out["Particulars"].astype(str).str.strip()
    out["Debit"] = out["Debit"].apply(parse_amount)
    out["Credit"] = out["Credit"].apply(parse_amount)
    return out


def compute_running_balance(df: pd.DataFrame, opening_balance: float, kind: str) -> pd.DataFrame:
    out = df.copy()
    if kind == "books":
        out["Balance"] = opening_balance + (out["Debit"] - out["Credit"]).cumsum()
    else:
        out["Balance"] = opening_balance + (out["Credit"] - out["Debit"]).cumsum()
    return out


def parse_pasted_tsv(raw: str) -> pd.DataFrame:
    if not raw.strip():
        return pd.DataFrame(columns=EXPECTED_COLUMNS)
    data = pd.read_csv(io.StringIO(raw), sep="\t")
    return data


def extract_bank_pdf(uploaded_file) -> pd.DataFrame:
    """Best effort extraction (text based PDF); falls back to empty DF if unavailable."""
    try:
        import pdfplumber
    except Exception:
        st.warning("pdfplumber is not installed; use manual paste mode for bank statement.")
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    rows: List[Dict[str, str]] = []
    date_pattern = re.compile(r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})")

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.splitlines():
                if "date" in line.lower() and "particular" in line.lower():
                    continue
                m = date_pattern.search(line)
                if not m:
                    continue
                parts = re.split(r"\s{2,}", line.strip())
                if len(parts) < 3:
                    continue
                date = parts[0]
                dr = ""
                cr = ""
                particulars = " ".join(parts[1:-2]) if len(parts) >= 4 else parts[1]
                if len(parts) >= 4:
                    dr, cr = parts[-2], parts[-1]
                elif len(parts) == 3:
                    dr = parts[-1]
                rows.append({"Date": date, "Particulars": particulars, "Debit": dr, "Credit": cr})

    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


def get_side(row: pd.Series) -> str:
    if row["Debit"] > 0:
        return "Dr"
    if row["Credit"] > 0:
        return "Cr"
    return "NA"


def non_working_day(day: datetime) -> bool:
    if day.weekday() == 6:
        return True
    if day.weekday() == 5 and 8 <= day.day <= 14:
        return True
    return False


def business_gap_with_skip(d1: pd.Timestamp, d2: pd.Timestamp) -> int:
    if pd.isna(d1) or pd.isna(d2):
        return 10**9
    start, end = sorted([d1.date(), d2.date()])
    days = 0
    cur = start
    while cur <= end:
        if not non_working_day(datetime.combine(cur, datetime.min.time())):
            days += 1
        cur += timedelta(days=1)
    return max(days - 1, 0)


def run_batch_matching(books: pd.DataFrame, bank: pd.DataFrame) -> Tuple[List[MatchPair], List[int], List[int], Dict[int, List[int]]]:
    books = books.copy()
    bank = bank.copy()
    books["abs_amount"] = books[["Debit", "Credit"]].max(axis=1).round(2)
    bank["abs_amount"] = bank[["Debit", "Credit"]].max(axis=1).round(2)
    books["side"] = books.apply(get_side, axis=1)
    bank["side"] = bank.apply(get_side, axis=1)

    unmatched_books = set(books.index.tolist())
    unmatched_bank = set(bank.index.tolist())
    matched: List[MatchPair] = []

    def match_condition(bk_i: int, ld_i: int, mode: str) -> bool:
        bank_row = bank.loc[bk_i]
        book_row = books.loc[ld_i]
        if bank_row["abs_amount"] != book_row["abs_amount"]:
            return False
        if bank_row["side"] != book_row["side"]:
            return False
        date_gap = abs((bank_row["Date"] - book_row["Date"]).days) if pd.notna(bank_row["Date"]) and pd.notna(book_row["Date"]) else 10**9

        if mode == "perfect":
            return date_gap == 0
        if mode == "tolerance":
            return date_gap <= 2
        if mode == "cheque":
            p = f"{bank_row['Particulars']} {book_row['Particulars']}".lower()
            if "chq" not in p and "cheque" not in p:
                return False
            return business_gap_with_skip(bank_row["Date"], book_row["Date"]) <= 5
        return False

    def run_pass(mode: str, label: str) -> None:
        for b_idx in list(unmatched_bank):
            possible = [
                l_idx
                for l_idx in list(unmatched_books)
                if match_condition(b_idx, l_idx, mode)
            ]
            if len(possible) == 1:
                l_idx = possible[0]
                unmatched_bank.remove(b_idx)
                unmatched_books.remove(l_idx)
                matched.append(MatchPair(bank_index=b_idx, book_index=l_idx, pass_name=label))

    run_pass("perfect", "Pass 1 - Perfect")
    run_pass("tolerance", "Pass 2 - ±2 days")
    run_pass("cheque", "Pass 3 - Cheque/Holiday")

    candidates: Dict[int, List[int]] = {}
    for b_idx in unmatched_bank:
        c = []
        for l_idx in unmatched_books:
            if bank.loc[b_idx, "abs_amount"] == books.loc[l_idx, "abs_amount"]:
                c.append(l_idx)
        if c:
            candidates[b_idx] = c

    return matched, sorted(unmatched_bank), sorted(unmatched_books), candidates


def get_df_from_editor(key: str, title: str) -> pd.DataFrame:
    st.subheader(title)
    mode = st.radio(
        f"{title} Input Mode",
        options=["Smart Paste", "Manual Table"],
        horizontal=True,
        key=f"{key}_mode",
    )

    if mode == "Smart Paste":
        raw = st.text_area(
            "Paste tabular data copied from Excel/Tally (tab-delimited)",
            key=f"{key}_paste",
            height=160,
        )
        df = parse_pasted_tsv(raw)
    else:
        seed = pd.DataFrame(columns=EXPECTED_COLUMNS, data=[["", "", 0, 0] for _ in range(8)])
        df = st.data_editor(seed, num_rows="dynamic", key=f"{key}_editor")
    return normalize_frame(df)


def disclosure_summary(books: pd.DataFrame, unmatched_bank: pd.DataFrame, unmatched_books: pd.DataFrame, opening_books: float) -> pd.DataFrame:
    closing_books = opening_books + books["Debit"].sum() - books["Credit"].sum()
    bank_not_books = unmatched_bank[["Debit", "Credit"]].max(axis=1).sum() if not unmatched_bank.empty else 0
    extra_books = unmatched_books[["Debit", "Credit"]].max(axis=1).sum() if not unmatched_books.empty else 0
    restated = closing_books + bank_not_books - extra_books

    return pd.DataFrame(
        [
            ["Closing Balance (Books)", closing_books],
            ["(+) Entries in Bank NOT in Books", bank_not_books],
            ["(-) Entries Extra in Books", extra_books],
            ["(=) Restated Balance", restated],
        ],
        columns=["Component", "Amount"],
    )


def main() -> None:
    apply_theme()
    st.title("Bank Match · Accountrix AI")
    st.caption("Privacy-first reconciliation with batch matching and zero persistent storage.")

    with st.sidebar:
        st.header("Session Controls")
        if st.button("Clear Session (Home)"):
            st.session_state.clear()
            st.rerun()

    col_a, col_b = st.columns(2)
    with col_a:
        opening_books = st.number_input("Opening Balance (Books)", value=0.0, step=100.0)
        books_raw = get_df_from_editor("books", "Books Ledger")
        books_df = compute_running_balance(books_raw, opening_books, kind="books")
        st.dataframe(books_df, use_container_width=True)

    with col_b:
        opening_bank = st.number_input("Opening Balance (Bank)", value=0.0, step=100.0)
        bank_mode = st.radio("Bank Statement Input", ["Smart Paste", "PDF Extract"], horizontal=True)
        if bank_mode == "PDF Extract":
            uploaded = st.file_uploader("Upload bank statement PDF", type=["pdf"])
            bank_raw = extract_bank_pdf(uploaded) if uploaded else pd.DataFrame(columns=EXPECTED_COLUMNS)
            st.dataframe(bank_raw, use_container_width=True)
        else:
            bank_raw = get_df_from_editor("bank", "Bank Statement")
        bank_df = compute_running_balance(normalize_frame(bank_raw), opening_bank, kind="bank")
        st.dataframe(bank_df, use_container_width=True)

    if st.button("Reconcile", type="primary"):
        matched, unmatched_bank_idx, unmatched_books_idx, candidates = run_batch_matching(books_df, bank_df)
        matched_df = pd.DataFrame(
            [
                {
                    "Bank Date": bank_df.loc[m.bank_index, "Date"],
                    "Bank Particulars": bank_df.loc[m.bank_index, "Particulars"],
                    "Book Date": books_df.loc[m.book_index, "Date"],
                    "Book Particulars": books_df.loc[m.book_index, "Particulars"],
                    "Amount": bank_df.loc[m.bank_index, ["Debit", "Credit"]].max(),
                    "Pass": m.pass_name,
                }
                for m in matched
            ]
        )

        st.success(f"Matched entries: {len(matched)}")
        if not matched_df.empty:
            st.dataframe(matched_df, use_container_width=True)

        unmatched_bank = bank_df.loc[unmatched_bank_idx].copy() if unmatched_bank_idx else pd.DataFrame(columns=bank_df.columns)
        unmatched_books = books_df.loc[unmatched_books_idx].copy() if unmatched_books_idx else pd.DataFrame(columns=books_df.columns)

        st.markdown("### War Room")
        w1, w2 = st.columns(2)
        with w1:
            st.markdown("#### Not in Books")
            st.dataframe(unmatched_bank, use_container_width=True)
        with w2:
            st.markdown("#### Extra in Books")
            st.dataframe(unmatched_books, use_container_width=True)

        if candidates:
            st.markdown('<p class="blue-hint">Blue Highlight Queue (Pass 4): manual verification needed.</p>', unsafe_allow_html=True)
            for b_idx, options in candidates.items():
                with st.expander(f"Verify Bank row #{b_idx} | {bank_df.loc[b_idx, 'Particulars']} | amount {bank_df.loc[b_idx, ['Debit','Credit']].max()}"):
                    st.dataframe(books_df.loc[options], use_container_width=True)

        summary = disclosure_summary(books_df, unmatched_bank, unmatched_books, opening_books)
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Disclosure Summary")
        st.table(summary)
        st.markdown("</div>", unsafe_allow_html=True)

        difference = summary.loc[1, "Amount"] - summary.loc[2, "Amount"]
        st.markdown(f"<div class='ticker'>Difference (A-B): {difference:,.2f}</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
