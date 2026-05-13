"""Minimal plotting helpers. Keep it boring on purpose."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


FIG_DIR = Path(__file__).resolve().parents[2] / "figures"
FIG_DIR.mkdir(exist_ok=True)


def plot_yoy_series(panel: pd.DataFrame, savepath: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(panel["date"], 100 * panel["rev_yoy"], label="Walmart revenue YoY", lw=2)
    ax.plot(
        panel["date"],
        100 * panel["retail_yoy"],
        label="FRED RSXFS YoY (fiscal-quarter sum)",
        lw=2,
        alpha=0.85,
    )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("YoY % change")
    ax.set_title("Walmart quarterly revenue vs. FRED RSXFS, YoY growth")
    ax.legend(loc="upper left")
    fig.tight_layout()
    out = savepath or FIG_DIR / "fig1_yoy_series.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_forecasts(
    forecasts: pd.DataFrame,
    panel: pd.DataFrame,
    models_to_show: list[str],
    savepath: Path | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    actual = forecasts.drop_duplicates("date").sort_values("date")
    ax.plot(actual["date"], actual["y_true"] / 1e9, label="Actual", color="black", lw=2)
    for m in models_to_show:
        sub = forecasts[forecasts["model"] == m].sort_values("date")
        ax.plot(sub["date"], sub["y_pred"] / 1e9, label=m, lw=1.2, alpha=0.9)
    ax.set_ylabel("Quarterly revenue, $bn")
    ax.set_title("Out-of-sample forecasts vs. actual")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = savepath or FIG_DIR / "fig2_forecasts.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_residual_scatter(
    panel: pd.DataFrame, savepath: Path | None = None
) -> Path:
    df = panel.dropna(subset=["rev_yoy", "retail_yoy_l1"])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(100 * df["retail_yoy_l1"], 100 * df["rev_yoy"], alpha=0.7)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Retail YoY, prior fiscal quarter (%)")
    ax.set_ylabel("Walmart revenue YoY (%)")
    ax.set_title("Leading-indicator scatter")
    fig.tight_layout()
    out = savepath or FIG_DIR / "fig3_scatter.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
