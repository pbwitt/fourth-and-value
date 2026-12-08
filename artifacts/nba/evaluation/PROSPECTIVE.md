# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Tue, Dec 8, 2026, 6:51 AM EST. 325 of 325 tipped games graded through Dec 7; 30911 main-line and 64977 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 325 | +0.010 (+0.007 to +0.014) | -0.000 (-0.001 to +0.000) | +0.92 (+0.84 to +1.01) | 1477-1713-0, -75.55u | not supported |
| **All game lines** | 325 | +0.028 (+0.014 to +0.041) | +0.001 (-0.000 to +0.003) | +0.31 (+0.09 to +0.57) | 48-94-0, -16.84u | not supported |
| Moneyline | 325 | +0.033 (+0.012 to +0.050) | +0.002 (-0.000 to +0.004) | +0.63 (+0.22 to +1.04) | 28-76-0, -18.06u | not supported |
| Spread | 322 | +0.027 (+0.006 to +0.049) | +0.001 (-0.001 to +0.003) | -0.08 (-0.28 to +0.10) | 15-12-0, +2.45u | not supported |
| Game total | 323 | +0.024 (+0.007 to +0.042) | +0.001 (-0.000 to +0.003) | +0.04 (-0.13 to +0.22) | 5-6-0, -1.23u | not supported |
| Assists | 325 | +0.012 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +1.08 (+0.93 to +1.23) | 214-248-0, -1.16u | not supported |
| Blocks | 203 | +0.006 (-0.008 to +0.020) | -0.000 (-0.002 to +0.001) | +0.60 (+0.25 to +0.99) | 1-4-0, -3.07u | not supported |
| Points | 325 | +0.007 (+0.002 to +0.012) | -0.000 (-0.001 to +0.000) | +0.94 (+0.80 to +1.10) | 254-275-0, -1.06u | not supported |
| Points + assists | 325 | +0.010 (+0.004 to +0.016) | -0.000 (-0.001 to +0.000) | +0.98 (+0.84 to +1.12) | 84-95-0, -8.08u | not supported |
| Points + rebounds | 325 | +0.006 (+0.001 to +0.011) | -0.001 (-0.001 to -0.000) | +0.99 (+0.87 to +1.12) | 152-174-0, -13.90u | supported |
| Points + rebounds + assists | 325 | +0.012 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +0.91 (+0.76 to +1.05) | 171-200-0, -21.58u | not supported |
| Rebounds | 325 | +0.012 (+0.006 to +0.018) | -0.000 (-0.001 to +0.000) | +1.02 (+0.89 to +1.15) | 237-265-0, -10.36u | not supported |
| Rebounds + assists | 325 | +0.016 (+0.009 to +0.024) | -0.000 (-0.001 to +0.001) | +0.99 (+0.84 to +1.14) | 175-191-0, -11.65u | not supported |
| Steals | 269 | -0.000 (-0.009 to +0.009) | -0.001 (-0.002 to -0.000) | +0.43 (+0.21 to +0.66) | 5-3-0, +2.43u | supported |
| Threes made | 325 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.000) | +0.53 (+0.43 to +0.64) | 184-258-0, -7.13u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1546 bets, 664-882-0, -104.62u (ROI -0.07 (-0.13 to -0.01))
- Props, model: 1644 bets, 813-831-0, +29.07u (ROI +0.02 (-0.05 to +0.08))
- Game lines, price: 40 bets, 8-32-0, -9.56u (ROI -0.24 (-0.74 to +0.32))
- Game lines, model: 102 bets, 40-62-0, -7.28u (ROI -0.07 (-0.32 to +0.19))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
