# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Fri, Dec 4, 2026, 5:06 PM EST. 310 of 310 tipped games graded through Dec 3; 29427 main-line and 61661 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 310 | +0.011 (+0.007 to +0.015) | -0.000 (-0.001 to +0.000) | +0.93 (+0.83 to +1.02) | 1434-1657-0, -65.12u | not supported |
| **All game lines** | 310 | +0.028 (+0.013 to +0.043) | +0.001 (-0.000 to +0.003) | +0.33 (+0.07 to +0.59) | 45-91-0, -16.77u | not supported |
| Moneyline | 310 | +0.032 (+0.011 to +0.053) | +0.002 (-0.000 to +0.004) | +0.65 (+0.24 to +1.09) | 27-74-0, -17.06u | not supported |
| Spread | 307 | +0.026 (+0.005 to +0.049) | +0.001 (-0.001 to +0.003) | -0.09 (-0.29 to +0.10) | 15-12-0, +2.45u | not supported |
| Game total | 308 | +0.026 (+0.010 to +0.043) | +0.001 (-0.000 to +0.003) | +0.05 (-0.12 to +0.23) | 3-5-0, -2.16u | not supported |
| Assists | 310 | +0.013 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +1.08 (+0.92 to +1.24) | 205-241-0, -3.64u | not supported |
| Blocks | 193 | +0.006 (-0.008 to +0.022) | -0.001 (-0.002 to +0.001) | +0.68 (+0.31 to +1.07) | 1-4-0, -3.07u | not supported |
| Points | 310 | +0.008 (+0.003 to +0.013) | -0.000 (-0.001 to +0.000) | +0.95 (+0.78 to +1.11) | 247-260-0, +6.44u | not supported |
| Points + assists | 310 | +0.010 (+0.004 to +0.017) | -0.000 (-0.001 to +0.000) | +0.97 (+0.84 to +1.12) | 82-91-0, -6.06u | not supported |
| Points + rebounds | 310 | +0.007 (+0.001 to +0.012) | -0.001 (-0.001 to -0.000) | +0.99 (+0.86 to +1.12) | 150-168-0, -9.85u | supported |
| Points + rebounds + assists | 310 | +0.013 (+0.006 to +0.020) | -0.000 (-0.001 to +0.000) | +0.91 (+0.75 to +1.07) | 170-198-0, -20.63u | not supported |
| Rebounds | 310 | +0.013 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +1.03 (+0.90 to +1.16) | 230-257-0, -9.37u | not supported |
| Rebounds + assists | 310 | +0.017 (+0.009 to +0.025) | -0.000 (-0.001 to +0.001) | +1.00 (+0.83 to +1.16) | 169-185-0, -11.22u | not supported |
| Steals | 254 | +0.001 (-0.009 to +0.011) | -0.001 (-0.002 to +0.000) | +0.44 (+0.20 to +0.71) | 5-3-0, +2.43u | not supported |
| Threes made | 310 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.001) | +0.54 (+0.44 to +0.65) | 175-250-0, -10.14u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1494 bets, 649-845-0, -84.73u (ROI -0.06 (-0.11 to +0.00))
- Props, model: 1597 bets, 785-812-0, +19.61u (ROI +0.01 (-0.05 to +0.07))
- Game lines, price: 39 bets, 8-31-0, -8.56u (ROI -0.22 (-0.73 to +0.33))
- Game lines, model: 97 bets, 37-60-0, -8.21u (ROI -0.08 (-0.35 to +0.18))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
