# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sun, Nov 29, 2026, 6:50 AM EST. 271 of 271 tipped games graded through Nov 28; 25687 main-line and 53549 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 271 | +0.011 (+0.006 to +0.015) | -0.000 (-0.001 to +0.000) | +0.89 (+0.79 to +0.99) | 1283-1493-0, -68.63u | not supported |
| **All game lines** | 271 | +0.029 (+0.013 to +0.046) | +0.001 (-0.000 to +0.003) | +0.31 (+0.04 to +0.56) | 39-75-0, -11.68u | not supported |
| Moneyline | 271 | +0.035 (+0.014 to +0.058) | +0.002 (-0.000 to +0.004) | +0.63 (+0.14 to +1.11) | 23-64-0, -16.02u | not supported |
| Spread | 268 | +0.026 (+0.003 to +0.050) | +0.001 (-0.001 to +0.003) | -0.11 (-0.30 to +0.11) | 13-9-0, +3.50u | not supported |
| Game total | 269 | +0.026 (+0.007 to +0.047) | +0.001 (-0.000 to +0.003) | +0.06 (-0.12 to +0.27) | 3-2-0, +0.84u | not supported |
| Assists | 271 | +0.014 (+0.007 to +0.023) | -0.000 (-0.001 to +0.000) | +1.03 (+0.86 to +1.20) | 180-219-0, -10.08u | not supported |
| Blocks | 173 | +0.006 (-0.009 to +0.021) | -0.001 (-0.002 to +0.001) | +0.71 (+0.34 to +1.08) | 1-4-0, -3.07u | not supported |
| Points | 271 | +0.006 (+0.001 to +0.012) | -0.001 (-0.001 to -0.000) | +0.90 (+0.73 to +1.08) | 214-232-0, -1.27u | supported |
| Points + assists | 271 | +0.010 (+0.002 to +0.016) | -0.000 (-0.001 to +0.000) | +0.90 (+0.76 to +1.04) | 71-81-0, -7.59u | not supported |
| Points + rebounds | 271 | +0.005 (-0.001 to +0.011) | -0.001 (-0.001 to -0.000) | +0.94 (+0.81 to +1.07) | 138-153-0, -7.31u | supported |
| Points + rebounds + assists | 271 | +0.013 (+0.005 to +0.021) | -0.000 (-0.001 to +0.000) | +0.88 (+0.72 to +1.05) | 150-181-0, -25.57u | not supported |
| Rebounds | 271 | +0.012 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +1.03 (+0.89 to +1.17) | 206-235-0, -12.73u | not supported |
| Rebounds + assists | 271 | +0.019 (+0.010 to +0.028) | -0.000 (-0.001 to +0.001) | +0.95 (+0.78 to +1.11) | 157-167-0, -5.09u | not supported |
| Steals | 219 | +0.000 (-0.009 to +0.010) | -0.001 (-0.002 to +0.000) | +0.42 (+0.18 to +0.71) | 5-2-0, +3.43u | not supported |
| Threes made | 271 | +0.012 (+0.006 to +0.018) | +0.000 (-0.001 to +0.001) | +0.52 (+0.41 to +0.64) | 161-219-0, +0.65u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1310 bets, 564-746-0, -82.97u (ROI -0.06 (-0.13 to +0.00))
- Props, model: 1466 bets, 719-747-0, +14.34u (ROI +0.01 (-0.05 to +0.08))
- Game lines, price: 32 bets, 7-25-0, -3.92u (ROI -0.12 (-0.71 to +0.55))
- Game lines, model: 82 bets, 32-50-0, -7.75u (ROI -0.09 (-0.39 to +0.17))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
