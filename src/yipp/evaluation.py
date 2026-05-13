"""Walk-forward out-of-sample evaluation and forecast-accuracy tests.

The evaluator is the same for every model. For each test quarter we:

  1. Take all panel rows strictly older than the target quarter as `train`.
  2. Fit the model on `train`.
  3. Predict the target quarter's revenue level.

This is an expanding window, not a sliding window: each successive forecast
sees more history. That matches how an analyst would actually re-fit going
forward.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from yipp.features import mae, rmse, safe_mape
from yipp.models import attach_anchor


@dataclass
class Forecast:
    date: pd.Timestamp
    model: str
    y_true: float
    y_pred: float
    yoy_true: float
    yoy_pred: float


def walk_forward(
    panel: pd.DataFrame,
    models: Iterable,
    *,
    start: str | pd.Timestamp,
) -> pd.DataFrame:
    """Walk forward over `panel` from `start` onward and forecast each row.

    Returns long-format forecasts: one row per (date, model).
    """
    panel = attach_anchor(panel)
    start = pd.Timestamp(start)
    test_rows = panel[(panel["date"] >= start) & panel["rev_lag4"].notna()]
    out: list[Forecast] = []
    for _, target in test_rows.iterrows():
        train = panel[panel["date"] < target["date"]].copy()
        # Build the rolling YoY history view the drift baseline asks for.
        target_with_history = target.copy()
        target_with_history["_train_yoy_history"] = train["rev_yoy"].dropna()
        for m in models:
            m.fit(train)
            yhat = m.predict_level(target_with_history)
            ghat = (
                yhat / float(target["rev_lag4"]) - 1.0
                if target["rev_lag4"]
                else np.nan
            )
            out.append(
                Forecast(
                    date=target["date"],
                    model=m.name,
                    y_true=float(target["revenue"]),
                    y_pred=float(yhat),
                    yoy_true=float(target["rev_yoy"]),
                    yoy_pred=float(ghat),
                )
            )
    return pd.DataFrame([f.__dict__ for f in out])


def summarize(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Per-model error metrics on the test window."""
    rows: list[dict[str, float | str]] = []
    for name, g in forecasts.groupby("model"):
        rows.append(
            {
                "model": name,
                "n": int(len(g)),
                "mape": safe_mape(g["y_true"].values, g["y_pred"].values),
                "rmse_$bn": rmse(g["y_true"].values, g["y_pred"].values) / 1e9,
                "mae_$bn": mae(g["y_true"].values, g["y_pred"].values) / 1e9,
                "mae_yoy_pp": 100
                * mae(g["yoy_true"].values, g["yoy_pred"].values),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("mape")
        .reset_index(drop=True)
    )


def diebold_mariano(
    forecasts: pd.DataFrame, model_a: str, model_b: str, *, h: int = 1
) -> dict[str, float]:
    """Diebold-Mariano test that model_a is more accurate than model_b.

    Uses squared-error loss differential and an HAC variance with bandwidth
    h-1 (Newey-West-style for forecast horizon h). The small-sample
    Harvey-Leybourne-Newbold correction is applied. Negative DM => model_a
    has smaller loss => model_a is better.
    """
    pivot = forecasts.pivot_table(
        index="date", columns="model", values="y_pred", aggfunc="first"
    )
    actual = forecasts.pivot_table(
        index="date", columns="model", values="y_true", aggfunc="first"
    )[model_a]
    common = pivot[[model_a, model_b]].dropna().index.intersection(actual.dropna().index)
    a = (pivot.loc[common, model_a] - actual.loc[common]).values
    b = (pivot.loc[common, model_b] - actual.loc[common]).values
    d = a**2 - b**2
    n = len(d)
    if n < 5:
        return {"dm": float("nan"), "p_value": float("nan"), "n": float(n)}
    dbar = float(np.mean(d))
    # HAC variance with Bartlett kernel, bandwidth h-1.
    gammas = [float(np.cov(d, bias=True)[()])] if d.ndim == 0 else [
        float(np.mean((d - dbar) ** 2))
    ]
    for k in range(1, h):
        cov = float(np.mean((d[k:] - dbar) * (d[:-k] - dbar)))
        gammas.append(cov)
    var = (gammas[0] + 2 * sum(gammas[1:])) / n
    if var <= 0:
        return {"dm": float("nan"), "p_value": float("nan"), "n": float(n)}
    dm = dbar / np.sqrt(var)
    # Harvey-Leybourne-Newbold finite-sample correction.
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * hln
    p = 2 * (1 - stats.t.cdf(abs(dm_hln), df=n - 1))
    return {"dm": float(dm_hln), "p_value": float(p), "n": float(n)}


def regime_split(
    forecasts: pd.DataFrame, regimes: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """Compute per-regime, per-model errors.

    regimes: {label: (start_date_inclusive, end_date_inclusive)}
    """
    out = []
    for label, (a, b) in regimes.items():
        sub = forecasts[
            (forecasts["date"] >= pd.Timestamp(a))
            & (forecasts["date"] <= pd.Timestamp(b))
        ]
        if sub.empty:
            continue
        for name, g in sub.groupby("model"):
            out.append(
                {
                    "regime": label,
                    "model": name,
                    "n": int(len(g)),
                    "mape": safe_mape(g["y_true"].values, g["y_pred"].values),
                    "mae_yoy_pp": 100
                    * mae(g["yoy_true"].values, g["yoy_pred"].values),
                }
            )
    return pd.DataFrame(out)
