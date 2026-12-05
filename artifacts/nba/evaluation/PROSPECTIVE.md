# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sat, Dec 5, 2026, 5:06 PM EST. 312 of 312 tipped games graded through Dec 4; 29652 main-line and 62156 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 312 | +0.011 (+0.007 to +0.015) | -0.000 (-0.001 to +0.000) | +0.93 (+0.84 to +1.02) | 1441-1664-0, -65.08u | not supported |
| **All game lines** | 312 | +0.027 (+0.012 to +0.042) | +0.001 (-0.000 to +0.003) | +0.33 (+0.10 to +0.60) | 46-91-0, -15.77u | not supported |
| Moneyline | 312 | +0.031 (+0.011 to +0.051) | +0.002 (-0.000 to +0.004) | +0.66 (+0.23 to +1.09) | 28-74-0, -16.06u | not supported |
| Spread | 309 | +0.025 (+0.004 to +0.048) | +0.001 (-0.001 to +0.003) | -0.09 (-0.29 to +0.10) | 15-12-0, +2.45u | not supported |
| Game total | 310 | +0.026 (+0.008 to +0.043) | +0.001 (-0.000 to +0.003) | +0.06 (-0.12 to +0.24) | 3-5-0, -2.16u | not supported |
| Assists | 312 | +0.013 (+0.006 to +0.020) | -0.000 (-0.001 to +0.000) | +1.09 (+0.93 to +1.24) | 207-242-0, -2.86u | not supported |
| Blocks | 195 | +0.005 (-0.010 to +0.021) | -0.001 (-0.002 to +0.001) | +0.67 (+0.32 to +1.05) | 1-4-0, -3.07u | not supported |
| Points | 312 | +0.008 (+0.003 to +0.013) | -0.000 (-0.001 to +0.000) | +0.96 (+0.81 to +1.12) | 247-263-0, +3.44u | not supported |
| Points + assists | 312 | +0.010 (+0.005 to +0.017) | -0.000 (-0.001 to +0.000) | +0.98 (+0.85 to +1.13) | 82-91-0, -6.06u | not supported |
| Points + rebounds | 312 | +0.007 (+0.001 to +0.012) | -0.001 (-0.001 to -0.000) | +1.00 (+0.88 to +1.13) | 150-169-0, -10.85u | supported |
| Points + rebounds + assists | 312 | +0.013 (+0.006 to +0.020) | -0.000 (-0.001 to +0.000) | +0.93 (+0.77 to +1.07) | 171-199-0, -20.58u | not supported |
| Rebounds | 312 | +0.012 (+0.006 to +0.018) | -0.000 (-0.001 to +0.000) | +1.03 (+0.90 to +1.17) | 231-257-0, -8.54u | not supported |
| Rebounds + assists | 312 | +0.017 (+0.008 to +0.024) | -0.000 (-0.001 to +0.001) | +1.00 (+0.84 to +1.16) | 170-185-0, -10.27u | not supported |
| Steals | 256 | -0.000 (-0.009 to +0.009) | -0.001 (-0.002 to -0.000) | +0.42 (+0.19 to +0.68) | 5-3-0, +2.43u | supported |
| Threes made | 312 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.001) | +0.54 (+0.43 to +0.65) | 177-251-0, -8.71u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1498 bets, 651-847-0, -84.78u (ROI -0.06 (-0.12 to +0.01))
- Props, model: 1607 bets, 790-817-0, +19.70u (ROI +0.01 (-0.05 to +0.08))
- Game lines, price: 39 bets, 8-31-0, -8.56u (ROI -0.22 (-0.68 to +0.34))
- Game lines, model: 98 bets, 38-60-0, -7.21u (ROI -0.07 (-0.34 to +0.21))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
