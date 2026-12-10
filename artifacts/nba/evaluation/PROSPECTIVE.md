# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Thu, Dec 10, 2026, 6:52 AM EST. 327 of 327 tipped games graded through Dec 8; 31178 main-line and 65550 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 327 | +0.010 (+0.006 to +0.014) | -0.000 (-0.001 to +0.000) | +0.92 (+0.83 to +1.01) | 1484-1719-0, -72.68u | not supported |
| **All game lines** | 327 | +0.029 (+0.014 to +0.044) | +0.001 (+0.000 to +0.003) | +0.31 (+0.08 to +0.55) | 48-97-0, -19.84u | not supported |
| Moneyline | 327 | +0.034 (+0.015 to +0.054) | +0.002 (-0.000 to +0.004) | +0.61 (+0.20 to +1.03) | 28-77-0, -19.06u | not supported |
| Spread | 324 | +0.028 (+0.009 to +0.052) | +0.001 (-0.001 to +0.003) | -0.07 (-0.26 to +0.11) | 15-13-0, +1.45u | not supported |
| Game total | 325 | +0.025 (+0.008 to +0.043) | +0.001 (-0.000 to +0.003) | +0.04 (-0.12 to +0.23) | 5-7-0, -2.23u | not supported |
| Assists | 327 | +0.012 (+0.006 to +0.018) | -0.001 (-0.001 to +0.000) | +1.09 (+0.94 to +1.24) | 215-248-0, -0.04u | not supported |
| Blocks | 205 | +0.006 (-0.009 to +0.021) | -0.001 (-0.002 to +0.001) | +0.58 (+0.27 to +0.94) | 1-4-0, -3.07u | not supported |
| Points | 327 | +0.007 (+0.002 to +0.013) | -0.000 (-0.001 to +0.000) | +0.94 (+0.79 to +1.09) | 256-275-0, +1.33u | not supported |
| Points + assists | 327 | +0.010 (+0.004 to +0.016) | -0.000 (-0.001 to +0.000) | +0.99 (+0.85 to +1.12) | 84-95-0, -8.08u | not supported |
| Points + rebounds | 327 | +0.006 (+0.001 to +0.012) | -0.001 (-0.001 to -0.000) | +0.99 (+0.87 to +1.11) | 153-176-0, -14.80u | supported |
| Points + rebounds + assists | 327 | +0.012 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +0.90 (+0.75 to +1.05) | 172-201-0, -21.58u | not supported |
| Rebounds | 327 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +1.02 (+0.90 to +1.14) | 239-265-0, -7.11u | not supported |
| Rebounds + assists | 327 | +0.016 (+0.009 to +0.024) | -0.000 (-0.001 to +0.000) | +0.99 (+0.84 to +1.14) | 175-191-0, -11.65u | not supported |
| Steals | 271 | -0.001 (-0.009 to +0.008) | -0.001 (-0.002 to -0.000) | +0.41 (+0.17 to +0.63) | 5-3-0, +2.43u | supported |
| Threes made | 327 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.000) | +0.54 (+0.44 to +0.65) | 184-261-0, -10.13u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1555 bets, 668-887-0, -103.97u (ROI -0.07 (-0.13 to -0.01))
- Props, model: 1648 bets, 816-832-0, +31.29u (ROI +0.02 (-0.04 to +0.08))
- Game lines, price: 40 bets, 8-32-0, -9.56u (ROI -0.24 (-0.71 to +0.35))
- Game lines, model: 105 bets, 40-65-0, -10.28u (ROI -0.10 (-0.38 to +0.15))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
