# Memo: is FRED RSXFS a useful leading indicator for Walmart revenue?

**To:** PM  
**Re:** Does monthly retail-sales (RSXFS) help us forecast WMT quarterly revenue?

## Setup

- 64 fiscal quarters of Walmart revenue (FY2010-Q4 through FY2026-Q4 reported), aligned to Walmart's fiscal calendar (year ends in January, so FQ1 = Feb-Apr, FQ4 = Nov-Jan).
- 195 monthly RSXFS observations, summed across the three calendar months that fall inside each Walmart fiscal quarter.
- Out-of-sample test: expanding-window walk-forward starting 2017Q1 (36 quarters scored). For each test quarter we re-fit on everything older than it, then predict.
- Two baselines:
  1. **Seasonal naive** - next quarter = same quarter last year, flat.
  2. **Seasonal-naive-with-drift** - same quarter last year, scaled by Walmart's average YoY growth over the last four quarters. (The harder bar.)

## Answer

**Yes, it beats the simple baseline. No, it does not clearly beat the smarter baseline.**

| Model | OOS MAPE | MAE on YoY (pp) |
| --- | ---: | ---: |
| Seasonal naive (flat) | **4.08%** | 4.32 |
| Seasonal-naive + drift | **2.03%** | 2.12 |
| YoY regression, retail leads by 1 quarter | 2.83% | 2.97 |
| YoY regression with nowcast | 2.65% | 2.78 |
| SARIMAX(1,0,0)(0,1,1,4) with retail YoY as exog | **1.95%** | 2.04 |

Diebold-Mariano (HLN-corrected) on 36 quarters:
- Leading regression vs flat seasonal naive: **p = 0.04** (signal wins).
- Leading regression vs drift baseline: **p = 0.14**, sign favors drift (signal does not win).
- SARIMAX vs drift baseline: **p = 0.76** (no meaningful difference).

By regime:
- **Pre-COVID (12 q):** signal wins clearly. Nowcast MAPE 0.89%, drift baseline 1.56%.
- **COVID shock (7 q):** signal *loses*. RSXFS collapsed in 2020Q1-Q2; Walmart's revenue spiked on stockpiling, and the model pulled forecasts in the wrong direction.
- **Post-COVID (17 q):** essentially a tie; drift baseline narrowly best.

## What I'd tell you to do

- If your current process anchors next quarter to last year's same quarter and stops there, RSXFS is a worthwhile add. It will save you ~120 bps of MAPE on average.
- If your current process already incorporates Walmart's recent growth (which is what the drift baseline does in a stylized way), RSXFS won't add much. The signal and the trend are picking up the same thing.
- Either way, **down-weight or disable the signal during regime breaks** (e.g., when aggregate retail YoY itself is far from its rolling mean). The 2020 shock is the clearest example of when it points wrong.

## What I'd worry about

1. **Mix mismatch.** RSXFS is all of US retail and food services. Walmart is grocery-heavy and shifting that way. Their slope is < 1 and probably drifting; the rolling-beta chart in the notebook shows this.
2. **Walmart is in the aggregate.** A few percent of RSXFS by weight *is* Walmart. The regression is partly self-explaining.
3. **Vintages.** RSXFS is revised. The data we trained on is the latest revision, not the one available in real time. Real-time performance will be a bit worse than what's reported here. A production version needs ALFRED vintages.
4. **Fiscal Q4 derivation.** Walmart's fiscal Q4 in the input CSV is implied from FY - (Q1+Q2+Q3) - if an interim quarter amendment was missed at FY filing time, Q4 inherits the error.
5. **Sample size.** 36 OOS quarters with HLN. The confidence bands around the reported gaps are wide.

## What would change my mind

Toward: vintage RSXFS (ALFRED) gives the same OOS gain we see here; a 4-6 quarter prospective live test confirms it.

Away: vintage RSXFS shrinks most of the gain; or the rolling slope keeps drifting toward zero as Walmart's mix shifts further from the RSXFS average.
