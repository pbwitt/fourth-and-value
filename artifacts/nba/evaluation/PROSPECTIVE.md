# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Tue, Dec 1, 2026, 6:51 AM EST. 288 of 288 tipped games graded through Nov 30; 27290 main-line and 56978 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 288 | +0.011 (+0.006 to +0.015) | -0.000 (-0.001 to +0.000) | +0.91 (+0.82 to +1.00) | 1361-1573-0, -62.94u | not supported |
| **All game lines** | 288 | +0.030 (+0.014 to +0.046) | +0.002 (+0.000 to +0.003) | +0.36 (+0.10 to +0.63) | 39-79-0, -15.68u | not supported |
| Moneyline | 288 | +0.035 (+0.012 to +0.058) | +0.002 (+0.000 to +0.004) | +0.70 (+0.26 to +1.17) | 23-67-0, -19.02u | not supported |
| Spread | 285 | +0.027 (+0.004 to +0.049) | +0.001 (-0.001 to +0.003) | -0.08 (-0.29 to +0.11) | 13-10-0, +2.50u | not supported |
| Game total | 286 | +0.028 (+0.010 to +0.047) | +0.002 (-0.000 to +0.003) | +0.07 (-0.13 to +0.27) | 3-2-0, +0.84u | not supported |
| Assists | 288 | +0.014 (+0.006 to +0.021) | -0.000 (-0.001 to +0.000) | +1.06 (+0.90 to +1.23) | 192-231-0, -8.28u | not supported |
| Blocks | 180 | +0.009 (-0.007 to +0.026) | -0.000 (-0.002 to +0.001) | +0.73 (+0.34 to +1.13) | 1-4-0, -3.07u | not supported |
| Points | 288 | +0.007 (+0.002 to +0.012) | -0.000 (-0.001 to +0.000) | +0.92 (+0.77 to +1.09) | 232-252-0, -2.14u | not supported |
| Points + assists | 288 | +0.011 (+0.004 to +0.017) | -0.000 (-0.001 to +0.000) | +0.92 (+0.78 to +1.06) | 78-84-0, -3.19u | not supported |
| Points + rebounds | 288 | +0.006 (+0.000 to +0.011) | -0.001 (-0.001 to -0.000) | +0.95 (+0.82 to +1.07) | 144-159-0, -7.30u | supported |
| Points + rebounds + assists | 288 | +0.013 (+0.006 to +0.021) | -0.000 (-0.001 to +0.000) | +0.89 (+0.74 to +1.04) | 159-191-0, -25.85u | not supported |
| Rebounds | 288 | +0.011 (+0.006 to +0.017) | -0.000 (-0.001 to +0.000) | +1.05 (+0.91 to +1.18) | 220-240-0, -2.15u | not supported |
| Rebounds + assists | 288 | +0.018 (+0.009 to +0.026) | -0.000 (-0.001 to +0.001) | +0.98 (+0.81 to +1.14) | 164-176-0, -7.64u | not supported |
| Steals | 233 | +0.000 (-0.010 to +0.010) | -0.001 (-0.002 to +0.000) | +0.41 (+0.16 to +0.67) | 5-3-0, +2.43u | not supported |
| Threes made | 288 | +0.012 (+0.006 to +0.017) | +0.000 (-0.000 to +0.001) | +0.54 (+0.43 to +0.65) | 166-233-0, -5.75u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1406 bets, 608-798-0, -84.90u (ROI -0.06 (-0.12 to +0.00))
- Props, model: 1528 bets, 753-775-0, +21.96u (ROI +0.01 (-0.05 to +0.08))
- Game lines, price: 34 bets, 7-27-0, -5.92u (ROI -0.17 (-0.72 to +0.47))
- Game lines, model: 84 bets, 32-52-0, -9.75u (ROI -0.12 (-0.40 to +0.17))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
