"""End-to-end sanity tests for the analysis pipeline.

These are intentionally narrow. The goal isn't to cover every code path,
it's to catch the three categories of bug I'd be most embarrassed by:

  - off-by-one fiscal quarter alignment,
  - YoY shift direction,
  - silently-empty walk-forward output.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yipp.data import (  # noqa: E402
    align_to_fiscal_quarters,
    fiscal_quarter_months,
    load_retail,
    load_revenue,
)
from yipp.evaluation import diebold_mariano, summarize, walk_forward  # noqa: E402
from yipp.features import build_panel, yoy_growth  # noqa: E402
from yipp.models import (  # noqa: E402
    SeasonalNaive,
    SeasonalNaiveDrift,
    YoYRegression,
)


def test_fiscal_quarter_months_FQ1():
    months = fiscal_quarter_months(pd.Timestamp("2015-04-30"))
    assert [(m.year, m.month) for m in months] == [(2015, 2), (2015, 3), (2015, 4)]


def test_fiscal_quarter_months_FQ4_crosses_year():
    months = fiscal_quarter_months(pd.Timestamp("2015-01-31"))
    assert [(m.year, m.month) for m in months] == [(2014, 11), (2014, 12), (2015, 1)]


def test_align_pairs_each_quarter_with_three_months():
    retail = load_retail()
    revenue = load_revenue()
    panel = align_to_fiscal_quarters(retail, revenue)
    # No partial-quarter row should have leaked in.
    assert (panel[["m1", "m2", "m3"]].notna().all(axis=1)).all()
    # Retail FQ sum must equal m1+m2+m3.
    assert np.allclose(panel["retail_fq"], panel[["m1", "m2", "m3"]].sum(axis=1))


def test_yoy_growth_is_pct_change_4():
    s = pd.Series([100, 101, 102, 103, 110, 112, 114, 116])
    out = yoy_growth(s, periods=4)
    assert np.isnan(out.iloc[3])
    assert out.iloc[4] == pytest.approx(0.10)


def test_build_panel_has_required_columns():
    retail = load_retail()
    revenue = load_revenue()
    panel = build_panel(align_to_fiscal_quarters(retail, revenue))
    for col in ("rev_yoy", "retail_yoy", "retail_yoy_l1", "m12_yoy"):
        assert col in panel.columns


def test_seasonal_naive_predicts_last_year():
    retail = load_retail()
    revenue = load_revenue()
    panel = build_panel(align_to_fiscal_quarters(retail, revenue))
    fcs = walk_forward(panel, [SeasonalNaive()], start="2017-01-01")
    # Seasonal naive level should equal revenue 4 quarters earlier.
    panel_sorted = panel.set_index("date").sort_index()
    for _, f in fcs.iterrows():
        lag4_date = (
            panel_sorted.loc[: f["date"]].iloc[-5].name
            if len(panel_sorted.loc[: f["date"]]) >= 5
            else None
        )
        if lag4_date is None:
            continue
        assert f["y_pred"] == pytest.approx(
            panel_sorted.loc[lag4_date, "revenue"], rel=1e-6
        )


def test_walk_forward_nonempty_and_metrics_sane():
    retail = load_retail()
    revenue = load_revenue()
    panel = build_panel(align_to_fiscal_quarters(retail, revenue))
    fcs = walk_forward(
        panel,
        [SeasonalNaive(), SeasonalNaiveDrift(k=4), YoYRegression()],
        start="2017-01-01",
    )
    assert not fcs.empty
    summary = summarize(fcs)
    # All MAPEs in (0, 0.5). If you get more than 50% off Walmart's revenue
    # something is profoundly wrong.
    assert (summary["mape"] > 0).all()
    assert (summary["mape"] < 0.5).all()


def test_diebold_mariano_runs_and_returns_p_value():
    retail = load_retail()
    revenue = load_revenue()
    panel = build_panel(align_to_fiscal_quarters(retail, revenue))
    fcs = walk_forward(
        panel,
        [SeasonalNaive(), YoYRegression()],
        start="2017-01-01",
    )
    out = diebold_mariano(fcs, "yoy_reg_lead", "seasonal_naive")
    assert "p_value" in out and 0.0 <= out["p_value"] <= 1.0
