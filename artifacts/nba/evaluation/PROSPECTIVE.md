# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Tue, Dec 15, 2026, 5:07 PM EST. 366 of 366 tipped games graded through Dec 14; 34947 main-line and 73921 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 366 | +0.010 (+0.007 to +0.014) | -0.000 (-0.001 to +0.000) | +0.90 (+0.82 to +0.98) | 1636-1893-0, -76.43u | not supported |
| **All game lines** | 366 | +0.026 (+0.012 to +0.039) | +0.001 (-0.000 to +0.002) | +0.30 (+0.08 to +0.52) | 54-108-0, -19.62u | not supported |
| Moneyline | 366 | +0.028 (+0.009 to +0.046) | +0.001 (-0.000 to +0.003) | +0.60 (+0.23 to +1.00) | 32-84-0, -16.88u | not supported |
| Spread | 363 | +0.025 (+0.005 to +0.045) | +0.001 (-0.001 to +0.003) | -0.09 (-0.27 to +0.08) | 16-14-0, +1.47u | not supported |
| Game total | 364 | +0.026 (+0.009 to +0.043) | +0.001 (-0.000 to +0.003) | +0.05 (-0.09 to +0.20) | 6-10-0, -4.21u | not supported |
| Assists | 366 | +0.014 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +1.05 (+0.92 to +1.18) | 234-272-0, -0.31u | not supported |
| Blocks | 230 | +0.004 (-0.010 to +0.018) | -0.001 (-0.002 to +0.001) | +0.55 (+0.25 to +0.87) | 1-4-0, -3.07u | not supported |
| Points | 366 | +0.007 (+0.003 to +0.011) | -0.000 (-0.001 to +0.000) | +0.92 (+0.77 to +1.05) | 282-306-0, -2.39u | not supported |
| Points + assists | 366 | +0.010 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.95 (+0.82 to +1.07) | 100-109-0, -6.44u | not supported |
| Points + rebounds | 366 | +0.006 (+0.002 to +0.011) | -0.001 (-0.001 to -0.000) | +0.97 (+0.86 to +1.09) | 169-190-0, -12.41u | supported |
| Points + rebounds + assists | 366 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +0.87 (+0.72 to +1.01) | 193-218-0, -16.67u | not supported |
| Rebounds | 366 | +0.011 (+0.006 to +0.016) | -0.000 (-0.001 to +0.000) | +1.02 (+0.90 to +1.14) | 256-292-0, -13.55u | not supported |
| Rebounds + assists | 366 | +0.015 (+0.009 to +0.023) | -0.000 (-0.001 to +0.000) | +0.98 (+0.82 to +1.11) | 193-207-0, -8.78u | not supported |
| Steals | 308 | -0.000 (-0.008 to +0.008) | -0.001 (-0.002 to -0.000) | +0.42 (+0.21 to +0.64) | 6-3-0, +4.37u | supported |
| Threes made | 366 | +0.010 (+0.006 to +0.014) | +0.000 (-0.000 to +0.000) | +0.52 (+0.43 to +0.62) | 202-292-0, -17.17u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1731 bets, 749-982-0, -104.76u (ROI -0.06 (-0.11 to -0.00))
- Props, model: 1798 bets, 887-911-0, +28.32u (ROI +0.02 (-0.04 to +0.07))
- Game lines, price: 44 bets, 9-35-0, -9.06u (ROI -0.21 (-0.68 to +0.32))
- Game lines, model: 118 bets, 45-73-0, -10.56u (ROI -0.09 (-0.33 to +0.16))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
