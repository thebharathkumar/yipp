"""Baselines and signal models.

Each model exposes the same minimal interface:

    model.fit(train: pd.DataFrame) -> self
    model.predict_level(row: pd.Series) -> float     # next-quarter revenue $
    model.predict_yoy(row: pd.Series) -> float       # next-quarter YoY growth

`row` is a single panel row representing the quarter to forecast. It must
already contain the features the model needs (built by features.build_panel)
and a `rev_lag4` column with the same-quarter-prior-year revenue level used
to convert YoY predictions back to dollars.

The split between "growth" and "level" matters: the signal is identified in
growth space; we then anchor to last year's same-quarter level to recover a
dollar forecast. That avoids accidentally chasing the trend.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


def attach_anchor(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach the same-fiscal-quarter-prior-year revenue level as `rev_lag4`."""
    out = panel.copy().sort_values("date").reset_index(drop=True)
    out["rev_lag4"] = out["revenue"].shift(4)
    return out


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


class SeasonalNaive:
    """Forecast revenue = same fiscal quarter last year. Zero YoY growth."""

    name = "seasonal_naive"

    def fit(self, train: pd.DataFrame) -> "SeasonalNaive":
        return self

    def predict_level(self, row: pd.Series) -> float:
        return float(row["rev_lag4"])

    def predict_yoy(self, row: pd.Series) -> float:
        return 0.0


class SeasonalNaiveDrift:
    """Forecast next-quarter YoY growth = mean of the last `k` YoY observations.

    This is the "harder" baseline. It captures Walmart's slow underlying
    growth without using the retail signal at all.
    """

    def __init__(self, k: int = 4):
        self.k = k
        self.name = f"seasonal_naive_drift_k{k}"
        self._fallback = 0.0

    def fit(self, train: pd.DataFrame) -> "SeasonalNaiveDrift":
        yoy = train["rev_yoy"].dropna()
        self._fallback = float(yoy.tail(self.k).mean()) if len(yoy) else 0.0
        return self

    def predict_yoy(self, row: pd.Series) -> float:
        history = row.get("_train_yoy_history")
        if isinstance(history, pd.Series) and len(history) >= self.k:
            return float(history.tail(self.k).mean())
        return self._fallback

    def predict_level(self, row: pd.Series) -> float:
        return float(row["rev_lag4"]) * (1.0 + self.predict_yoy(row))


# ---------------------------------------------------------------------------
# Signal models
# ---------------------------------------------------------------------------


@dataclass
class _OLSFit:
    params: pd.Series
    feature_names: list[str]

    def predict(self, x: pd.Series) -> float:
        z = pd.Series({"const": 1.0, **{f: float(x[f]) for f in self.feature_names}})
        return float((z * self.params.reindex(z.index)).sum())


class _OLSBase:
    feature: list[str] = []
    name: str = "ols"

    def __init__(self) -> None:
        self._fit: _OLSFit | None = None

    def fit(self, train: pd.DataFrame) -> "_OLSBase":
        df = train.dropna(subset=["rev_yoy", *self.feature]).copy()
        X = sm.add_constant(df[self.feature], has_constant="add")
        y = df["rev_yoy"].astype(float)
        result = sm.OLS(y, X).fit()
        self._fit = _OLSFit(
            params=result.params, feature_names=list(self.feature)
        )
        return self

    def predict_yoy(self, row: pd.Series) -> float:
        if self._fit is None:
            raise RuntimeError("fit() before predict")
        if any(pd.isna(row.get(f)) for f in self.feature):
            return 0.0
        return self._fit.predict(row)

    def predict_level(self, row: pd.Series) -> float:
        return float(row["rev_lag4"]) * (1.0 + self.predict_yoy(row))


class YoYRegression(_OLSBase):
    """Strict-leading: predict revenue YoY from PRIOR-quarter retail YoY."""

    feature = ["retail_yoy_l1"]
    name = "yoy_reg_lead"


class YoYRegressionNowcast(_OLSBase):
    """Nowcast: use retail growth from months 1+2 of the quarter being forecasted."""

    feature = ["m12_yoy"]
    name = "yoy_reg_nowcast"


class YoYRegressionWithLag(_OLSBase):
    """Both contemporaneous-lagged retail and prior-quarter retail (leading only)."""

    feature = ["retail_yoy_l1", "m12_yoy"]
    name = "yoy_reg_lead_plus_nowcast"


# ---------------------------------------------------------------------------
# ARIMAX with retail as exogenous regressor
# ---------------------------------------------------------------------------


class ARIMAXModel:
    """SARIMAX(1,0,0)(0,1,1,4) on revenue with retail YoY as exogenous.

    Modeling choices:
      - We model the level (not YoY) so the seasonal differencing is
        explicit in the spec, which makes the fit more stable on small
        samples than implicit YoY differencing.
      - Exogenous variable is retail_yoy_l1 (strict-leading).
    """

    name = "sarimax_retail_lead"

    def __init__(self) -> None:
        self._res = None
        self._exog_col = "retail_yoy_l1"

    def fit(self, train: pd.DataFrame) -> "ARIMAXModel":
        df = train.dropna(subset=["revenue", self._exog_col]).copy()
        y = df["revenue"].astype(float).values
        x = df[[self._exog_col]].astype(float).values
        # Lazy import to keep module import cheap.
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        model = SARIMAX(
            y,
            exog=x,
            order=(1, 0, 0),
            seasonal_order=(0, 1, 1, 4),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._res = model.fit(disp=False, maxiter=200)
        return self

    def predict_level(self, row: pd.Series) -> float:
        if self._res is None:
            raise RuntimeError("fit() before predict")
        if pd.isna(row.get(self._exog_col)):
            return float(row["rev_lag4"])
        fc = self._res.get_forecast(
            steps=1, exog=np.array([[float(row[self._exog_col])]])
        )
        return float(fc.predicted_mean[0])

    def predict_yoy(self, row: pd.Series) -> float:
        return self.predict_level(row) / float(row["rev_lag4"]) - 1.0
