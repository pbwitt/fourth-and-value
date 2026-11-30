# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Mon, Nov 30, 2026, 5:06 PM EST. 281 of 281 tipped games graded through Nov 29; 26661 main-line and 55607 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 281 | +0.010 (+0.006 to +0.015) | -0.000 (-0.001 to +0.000) | +0.90 (+0.81 to +0.99) | 1339-1538-0, -52.00u | not supported |
| **All game lines** | 281 | +0.030 (+0.014 to +0.046) | +0.002 (+0.000 to +0.003) | +0.33 (+0.08 to +0.60) | 39-78-0, -14.68u | not supported |
| Moneyline | 281 | +0.035 (+0.014 to +0.058) | +0.002 (+0.000 to +0.004) | +0.66 (+0.18 to +1.11) | 23-66-0, -18.02u | not supported |
| Spread | 278 | +0.027 (+0.005 to +0.050) | +0.001 (-0.001 to +0.003) | -0.09 (-0.29 to +0.12) | 13-10-0, +2.50u | not supported |
| Game total | 279 | +0.027 (+0.010 to +0.045) | +0.002 (-0.000 to +0.003) | +0.06 (-0.12 to +0.26) | 3-2-0, +0.84u | not supported |
| Assists | 281 | +0.014 (+0.007 to +0.021) | -0.000 (-0.001 to +0.000) | +1.04 (+0.85 to +1.20) | 191-225-0, -3.58u | not supported |
| Blocks | 176 | +0.007 (-0.008 to +0.024) | -0.000 (-0.002 to +0.001) | +0.71 (+0.34 to +1.12) | 1-4-0, -3.07u | not supported |
| Points | 281 | +0.006 (+0.000 to +0.012) | -0.001 (-0.001 to -0.000) | +0.91 (+0.75 to +1.08) | 225-242-0, +0.55u | supported |
| Points + assists | 281 | +0.010 (+0.003 to +0.016) | -0.000 (-0.001 to +0.000) | +0.93 (+0.79 to +1.07) | 76-84-0, -5.29u | not supported |
| Points + rebounds | 281 | +0.005 (-0.000 to +0.011) | -0.001 (-0.001 to -0.000) | +0.96 (+0.82 to +1.08) | 141-157-0, -8.21u | supported |
| Points + rebounds + assists | 281 | +0.013 (+0.005 to +0.020) | -0.000 (-0.001 to +0.000) | +0.88 (+0.72 to +1.03) | 157-187-0, -23.85u | not supported |
| Rebounds | 281 | +0.012 (+0.005 to +0.018) | -0.000 (-0.001 to +0.000) | +1.04 (+0.91 to +1.19) | 217-237-0, -2.33u | not supported |
| Rebounds + assists | 281 | +0.018 (+0.010 to +0.028) | -0.000 (-0.001 to +0.001) | +0.96 (+0.80 to +1.13) | 163-176-0, -8.64u | not supported |
| Steals | 226 | +0.000 (-0.010 to +0.010) | -0.001 (-0.002 to +0.000) | +0.42 (+0.17 to +0.70) | 5-2-0, +3.43u | not supported |
| Threes made | 281 | +0.012 (+0.006 to +0.017) | +0.000 (-0.001 to +0.001) | +0.52 (+0.40 to +0.62) | 163-224-0, -1.00u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1377 bets, 598-779-0, -77.31u (ROI -0.06 (-0.12 to +0.00))
- Props, model: 1500 bets, 741-759-0, +25.31u (ROI +0.02 (-0.05 to +0.08))
- Game lines, price: 33 bets, 7-26-0, -4.92u (ROI -0.15 (-0.66 to +0.50))
- Game lines, model: 84 bets, 32-52-0, -9.75u (ROI -0.12 (-0.37 to +0.18))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
