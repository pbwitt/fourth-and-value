# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Thu, Dec 17, 2026, 8:13 AM EST. 381 of 381 tipped games graded through Dec 16; 36355 main-line and 77121 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 381 | +0.010 (+0.006 to +0.013) | -0.000 (-0.001 to +0.000) | +0.92 (+0.84 to +1.01) | 1683-1941-0, -73.44u | not supported |
| **All game lines** | 381 | +0.027 (+0.013 to +0.040) | +0.001 (-0.000 to +0.002) | +0.28 (+0.07 to +0.50) | 56-111-0, -20.14u | not supported |
| Moneyline | 381 | +0.028 (+0.009 to +0.048) | +0.001 (-0.001 to +0.003) | +0.58 (+0.19 to +0.99) | 33-87-0, -18.38u | not supported |
| Spread | 378 | +0.027 (+0.007 to +0.047) | +0.001 (-0.001 to +0.003) | -0.10 (-0.28 to +0.07) | 17-14-0, +2.45u | not supported |
| Game total | 379 | +0.024 (+0.008 to +0.042) | +0.001 (-0.000 to +0.003) | +0.05 (-0.10 to +0.20) | 6-10-0, -4.21u | not supported |
| Assists | 381 | +0.013 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +1.05 (+0.92 to +1.20) | 243-279-0, +3.05u | not supported |
| Blocks | 244 | +0.003 (-0.011 to +0.017) | -0.001 (-0.002 to +0.001) | +0.56 (+0.27 to +0.90) | 1-4-0, -3.07u | not supported |
| Points | 381 | +0.007 (+0.002 to +0.011) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.10) | 289-315-0, -3.52u | not supported |
| Points + assists | 381 | +0.010 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.97 (+0.84 to +1.09) | 104-112-0, -5.26u | not supported |
| Points + rebounds | 381 | +0.006 (+0.002 to +0.011) | -0.001 (-0.001 to -0.000) | +0.98 (+0.86 to +1.09) | 174-193-0, -10.43u | supported |
| Points + rebounds + assists | 381 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +0.89 (+0.75 to +1.04) | 200-223-0, -13.97u | not supported |
| Rebounds | 381 | +0.009 (+0.005 to +0.014) | -0.000 (-0.001 to +0.000) | +1.05 (+0.93 to +1.17) | 266-297-0, -7.72u | not supported |
| Rebounds + assists | 381 | +0.015 (+0.008 to +0.022) | -0.000 (-0.001 to +0.000) | +1.01 (+0.86 to +1.14) | 197-213-0, -10.58u | not supported |
| Steals | 322 | -0.001 (-0.009 to +0.007) | -0.001 (-0.002 to -0.000) | +0.42 (+0.22 to +0.61) | 6-3-0, +4.37u | supported |
| Threes made | 381 | +0.010 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.53 (+0.43 to +0.63) | 203-302-0, -26.30u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1790 bets, 779-1011-0, -100.99u (ROI -0.06 (-0.11 to -0.00))
- Props, model: 1834 bets, 904-930-0, +27.56u (ROI +0.02 (-0.04 to +0.08))
- Game lines, price: 46 bets, 9-37-0, -11.06u (ROI -0.24 (-0.73 to +0.25))
- Game lines, model: 121 bets, 47-74-0, -9.08u (ROI -0.07 (-0.32 to +0.19))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
