# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sun, Dec 13, 2026, 6:51 AM EST. 349 of 349 tipped games graded through Dec 12; 33384 main-line and 70468 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 349 | +0.010 (+0.007 to +0.014) | -0.000 (-0.001 to +0.000) | +0.92 (+0.83 to +1.00) | 1552-1814-0, -88.52u | not supported |
| **All game lines** | 349 | +0.028 (+0.014 to +0.042) | +0.001 (+0.000 to +0.003) | +0.28 (+0.03 to +0.50) | 51-104-0, -21.26u | not supported |
| Moneyline | 349 | +0.031 (+0.012 to +0.051) | +0.002 (-0.000 to +0.003) | +0.57 (+0.19 to +0.95) | 30-81-0, -18.50u | not supported |
| Spread | 346 | +0.026 (+0.007 to +0.047) | +0.001 (-0.001 to +0.003) | -0.10 (-0.27 to +0.08) | 15-13-0, +1.45u | not supported |
| Game total | 347 | +0.027 (+0.009 to +0.045) | +0.001 (-0.000 to +0.003) | +0.04 (-0.10 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 349 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +1.06 (+0.92 to +1.20) | 224-266-0, -5.82u | not supported |
| Blocks | 221 | +0.006 (-0.007 to +0.020) | -0.000 (-0.002 to +0.001) | +0.55 (+0.24 to +0.89) | 1-4-0, -3.07u | not supported |
| Points | 349 | +0.007 (+0.002 to +0.012) | -0.000 (-0.001 to +0.000) | +0.95 (+0.80 to +1.10) | 264-291-0, -5.71u | not supported |
| Points + assists | 349 | +0.010 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.97 (+0.84 to +1.09) | 90-102-0, -9.22u | not supported |
| Points + rebounds | 349 | +0.006 (+0.001 to +0.011) | -0.001 (-0.001 to -0.000) | +1.00 (+0.88 to +1.13) | 158-182-0, -15.77u | supported |
| Points + rebounds + assists | 349 | +0.013 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +0.89 (+0.74 to +1.03) | 182-208-0, -17.86u | not supported |
| Rebounds | 349 | +0.011 (+0.006 to +0.016) | -0.000 (-0.001 to +0.000) | +1.02 (+0.90 to +1.14) | 246-277-0, -10.71u | not supported |
| Rebounds + assists | 349 | +0.015 (+0.008 to +0.023) | -0.000 (-0.001 to +0.000) | +0.99 (+0.85 to +1.14) | 186-203-0, -11.45u | not supported |
| Steals | 292 | -0.001 (-0.010 to +0.007) | -0.001 (-0.002 to -0.000) | +0.43 (+0.21 to +0.65) | 6-3-0, +4.37u | supported |
| Threes made | 349 | +0.010 (+0.006 to +0.015) | -0.000 (-0.001 to +0.000) | +0.52 (+0.43 to +0.63) | 195-278-0, -13.26u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1650 bets, 711-939-0, -104.66u (ROI -0.06 (-0.12 to -0.01))
- Props, model: 1716 bets, 841-875-0, +16.15u (ROI +0.01 (-0.05 to +0.07))
- Game lines, price: 42 bets, 8-34-0, -11.56u (ROI -0.28 (-0.74 to +0.32))
- Game lines, model: 113 bets, 43-70-0, -9.70u (ROI -0.09 (-0.32 to +0.15))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
