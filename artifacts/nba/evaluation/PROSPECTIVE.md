# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Fri, Dec 25, 2026, 5:09 PM EST. 440 of 440 tipped games graded through Dec 25; 42221 main-line and 89647 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 440 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.89 (+0.82 to +0.96) | 1989-2245-0, -28.79u | not supported |
| **All game lines** | 440 | +0.022 (+0.011 to +0.034) | +0.001 (-0.000 to +0.002) | +0.27 (+0.06 to +0.49) | 67-131-0, -16.36u | not supported |
| Moneyline | 440 | +0.024 (+0.007 to +0.041) | +0.001 (-0.001 to +0.003) | +0.52 (+0.15 to +0.89) | 41-105-0, -15.47u | not supported |
| Spread | 436 | +0.019 (+0.002 to +0.037) | +0.000 (-0.001 to +0.002) | -0.05 (-0.20 to +0.11) | 20-16-0, +3.31u | not supported |
| Game total | 438 | +0.023 (+0.008 to +0.039) | +0.001 (-0.000 to +0.003) | +0.05 (-0.08 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 440 | +0.014 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +0.99 (+0.87 to +1.12) | 282-316-0, +13.08u | not supported |
| Blocks | 287 | +0.002 (-0.010 to +0.015) | -0.001 (-0.002 to +0.000) | +0.67 (+0.39 to +0.96) | 1-4-0, -3.07u | not supported |
| Points | 440 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.94 (+0.81 to +1.07) | 339-371-0, -5.06u | not supported |
| Points + assists | 440 | +0.011 (+0.007 to +0.016) | -0.000 (-0.001 to +0.000) | +0.90 (+0.78 to +1.02) | 129-127-0, +5.88u | not supported |
| Points + rebounds | 440 | +0.007 (+0.002 to +0.011) | -0.000 (-0.001 to -0.000) | +0.95 (+0.84 to +1.06) | 209-221-0, -1.91u | supported |
| Points + rebounds + assists | 440 | +0.013 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +0.83 (+0.71 to +0.97) | 241-263-0, -11.17u | not supported |
| Rebounds | 440 | +0.008 (+0.004 to +0.013) | -0.000 (-0.001 to +0.000) | +1.07 (+0.96 to +1.19) | 312-345-0, -2.37u | not supported |
| Rebounds + assists | 440 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +0.98 (+0.85 to +1.12) | 218-240-0, -17.48u | not supported |
| Steals | 379 | -0.002 (-0.009 to +0.005) | -0.001 (-0.002 to -0.000) | +0.40 (+0.22 to +0.58) | 6-3-0, +4.37u | supported |
| Threes made | 440 | +0.010 (+0.006 to +0.014) | +0.000 (-0.000 to +0.000) | +0.50 (+0.42 to +0.60) | 252-355-0, -11.05u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2124 bets, 954-1170-0, -50.77u (ROI -0.02 (-0.07 to +0.02))
- Props, model: 2110 bets, 1035-1075-0, +21.98u (ROI +0.01 (-0.04 to +0.07))
- Game lines, price: 56 bets, 13-43-0, -4.76u (ROI -0.09 (-0.50 to +0.40))
- Game lines, model: 142 bets, 54-88-0, -11.60u (ROI -0.08 (-0.30 to +0.15))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
