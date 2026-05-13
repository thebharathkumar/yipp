"""Feature construction.

We work mostly in YoY growth space (period-over-same-period-last-year).
That removes Walmart's enormous seasonal Q4, removes long-run drift, and
makes the two series comparable in units (% change).

Look-ahead bias notes
---------------------
- RSXFS for calendar month M is released around the 14th of M+1. So at the
  end of a Walmart fiscal quarter we know retail for months 1 and 2 of the
  quarter for sure and only "probably" know month 3 (because the release
  for month 3 lands ~2 weeks after the quarter ends).
- Walmart reports its quarterly revenue ~3-5 weeks after quarter end.
- The "leading" framing we evaluate uses retail growth in the *prior*
  fiscal quarter to predict the *next* fiscal quarter's revenue. That is
  the strictest available-at framing: by the time the next quarter starts
  we already know all three retail months of the prior quarter and have
  not yet seen WMT's report for it either.
- A separate "nowcast" framing uses retail through month 2 of the
  forecasted quarter; we include it for comparison but flag it as a
  weaker statement of leading-ness.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def yoy_growth(series: pd.Series, periods: int = 4) -> pd.Series:
    """YoY % growth, expressed as a decimal (0.05 == +5%)."""
    return series.pct_change(periods=periods)


def build_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Add YoY growth columns and a few lagged features.

    Input must be the output of `data.align_to_fiscal_quarters`.
    Output adds:
      rev_yoy        Walmart YoY revenue growth (target)
      retail_yoy     YoY growth of fiscal-quarter retail (contemporaneous)
      retail_yoy_l1  Same, lagged 1 fiscal quarter (the strict "leading" feature)
      m12_yoy        YoY growth of months 1+2 only (the "nowcast" feature)
    """
    out = panel.copy().sort_values("date").reset_index(drop=True)
    out["rev_yoy"] = yoy_growth(out["revenue"])
    out["retail_yoy"] = yoy_growth(out["retail_fq"])
    out["retail_yoy_l1"] = out["retail_yoy"].shift(1)
    m12 = out["m1"] + out["m2"]
    out["m12_yoy"] = yoy_growth(m12)
    return out


def train_test_split_by_date(
    panel: pd.DataFrame, cutoff: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-ordered split, inclusive of cutoff in the training set."""
    cutoff = pd.Timestamp(cutoff)
    train = panel[panel["date"] <= cutoff].copy()
    test = panel[panel["date"] > cutoff].copy()
    return train, test


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error on positive levels.

    Use only on level forecasts (revenue $), never on growth rates that
    can be near zero. We protect against zeros just in case.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nz = np.abs(y_true) > 1e-9
    return float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
