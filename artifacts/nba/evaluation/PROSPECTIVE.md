# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Thu, Dec 24, 2026, 5:08 PM EST. 438 of 438 tipped games graded through Dec 23; 42027 main-line and 89241 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 438 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.89 (+0.82 to +0.97) | 1980-2240-0, -34.25u | not supported |
| **All game lines** | 438 | +0.022 (+0.010 to +0.034) | +0.001 (-0.000 to +0.002) | +0.27 (+0.06 to +0.47) | 67-131-0, -16.36u | not supported |
| Moneyline | 438 | +0.024 (+0.007 to +0.040) | +0.001 (-0.001 to +0.003) | +0.53 (+0.17 to +0.89) | 41-105-0, -15.47u | not supported |
| Spread | 434 | +0.020 (+0.002 to +0.039) | +0.000 (-0.001 to +0.002) | -0.05 (-0.21 to +0.11) | 20-16-0, +3.31u | not supported |
| Game total | 436 | +0.023 (+0.009 to +0.039) | +0.001 (-0.000 to +0.003) | +0.05 (-0.07 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 438 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +1.00 (+0.86 to +1.13) | 280-315-0, +11.23u | not supported |
| Blocks | 285 | +0.002 (-0.011 to +0.015) | -0.001 (-0.002 to +0.000) | +0.68 (+0.39 to +0.98) | 1-4-0, -3.07u | not supported |
| Points | 438 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.94 (+0.80 to +1.08) | 337-370-0, -6.41u | not supported |
| Points + assists | 438 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +0.90 (+0.78 to +1.02) | 129-127-0, +5.88u | not supported |
| Points + rebounds | 438 | +0.007 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +0.96 (+0.85 to +1.06) | 209-221-0, -1.91u | supported |
| Points + rebounds + assists | 438 | +0.013 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +0.83 (+0.71 to +0.96) | 240-262-0, -11.22u | not supported |
| Rebounds | 438 | +0.008 (+0.004 to +0.013) | -0.000 (-0.001 to +0.000) | +1.07 (+0.97 to +1.18) | 310-345-0, -4.41u | not supported |
| Rebounds + assists | 438 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +0.98 (+0.85 to +1.11) | 217-239-0, -17.35u | not supported |
| Steals | 377 | -0.001 (-0.009 to +0.006) | -0.001 (-0.002 to -0.000) | +0.40 (+0.22 to +0.58) | 6-3-0, +4.37u | supported |
| Threes made | 438 | +0.010 (+0.005 to +0.015) | +0.000 (-0.000 to +0.000) | +0.51 (+0.42 to +0.60) | 251-354-0, -11.36u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2116 bets, 948-1168-0, -55.87u (ROI -0.03 (-0.07 to +0.02))
- Props, model: 2104 bets, 1032-1072-0, +21.61u (ROI +0.01 (-0.04 to +0.06))
- Game lines, price: 56 bets, 13-43-0, -4.76u (ROI -0.09 (-0.50 to +0.36))
- Game lines, model: 142 bets, 54-88-0, -11.60u (ROI -0.08 (-0.30 to +0.15))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
