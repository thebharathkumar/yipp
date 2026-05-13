"""Load and align the two source series.

The two datasets are on different calendars:

  retail_sales_fred.csv   monthly, calendar month-start dates (RSXFS, SA, USD millions)
  walmart_revenue.csv     quarterly, Walmart fiscal-quarter-end dates (USD)

Walmart's fiscal year ends on the Saturday nearest Jan 31, so the four
quarter-end labels round to Apr 30 (FQ1), Jul 31 (FQ2), Oct 31 (FQ3),
Jan 31 (FQ4). The retail series therefore has to be summed across the
three calendar months that map into each fiscal quarter, not the three
calendar months of a standard CY quarter.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_retail(path: str | Path | None = None) -> pd.DataFrame:
    """Return a monthly DataFrame with columns ['date', 'retail']."""
    path = Path(path) if path is not None else DATA_DIR / "retail_sales_fred.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.rename(columns={"value": "retail"})
    df["date"] = df["date"] + pd.offsets.MonthEnd(0)  # normalize to month-end
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df[["date", "retail"]]


def load_revenue(path: str | Path | None = None) -> pd.DataFrame:
    """Return a quarterly DataFrame with columns ['date', 'revenue', 'fq']."""
    path = Path(path) if path is not None else DATA_DIR / "walmart_revenue.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.rename(columns={"value": "revenue"})
    df["date"] = df["date"] + pd.offsets.MonthEnd(0)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    df["fq"] = df["date"].apply(_fiscal_quarter_label)
    return df[["date", "revenue", "fq"]]


def _fiscal_quarter_label(end: pd.Timestamp) -> str:
    """Map a fiscal-quarter-end month to FQ1..FQ4."""
    return {4: "FQ1", 7: "FQ2", 10: "FQ3", 1: "FQ4"}[end.month]


def fiscal_quarter_months(end: pd.Timestamp) -> list[pd.Timestamp]:
    """Three calendar month-end dates that make up the fiscal quarter ending at `end`."""
    months: list[pd.Timestamp] = []
    for offset in (2, 1, 0):
        y, m = end.year, end.month - offset
        if m <= 0:
            m += 12
            y -= 1
        months.append(pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0))
    return months


def align_to_fiscal_quarters(
    retail_monthly: pd.DataFrame, revenue: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate monthly retail to Walmart fiscal quarters.

    The output is a quarter-aligned DataFrame containing both series. We sum
    retail across the three calendar months that map into each fiscal quarter
    and only return rows where all three months are present (no partial sums).
    """
    monthly = retail_monthly.set_index("date")["retail"]
    rows: list[dict[str, object]] = []
    for fq_end in revenue["date"]:
        months = fiscal_quarter_months(fq_end)
        if not all(m in monthly.index for m in months):
            continue
        rows.append(
            {
                "date": fq_end,
                "retail_fq": float(sum(monthly.loc[m] for m in months)),
                "m1": float(monthly.loc[months[0]]),
                "m2": float(monthly.loc[months[1]]),
                "m3": float(monthly.loc[months[2]]),
            }
        )
    retail_q = pd.DataFrame(rows)
    panel = revenue.merge(retail_q, on="date", how="inner")
    return panel.sort_values("date").reset_index(drop=True)
