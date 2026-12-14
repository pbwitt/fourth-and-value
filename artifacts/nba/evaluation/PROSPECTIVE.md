# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Mon, Dec 14, 2026, 5:08 PM EST. 355 of 355 tipped games graded through Dec 13; 33894 main-line and 71612 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 355 | +0.010 (+0.006 to +0.013) | -0.000 (-0.001 to +0.000) | +0.92 (+0.84 to +1.01) | 1587-1837-0, -75.02u | not supported |
| **All game lines** | 355 | +0.028 (+0.014 to +0.043) | +0.001 (+0.000 to +0.003) | +0.28 (+0.07 to +0.51) | 52-107-0, -20.76u | not supported |
| Moneyline | 355 | +0.030 (+0.012 to +0.050) | +0.002 (-0.000 to +0.003) | +0.58 (+0.21 to +0.98) | 31-83-0, -17.00u | not supported |
| Spread | 352 | +0.028 (+0.010 to +0.048) | +0.001 (-0.001 to +0.003) | -0.11 (-0.28 to +0.07) | 15-14-0, +0.45u | not supported |
| Game total | 353 | +0.027 (+0.011 to +0.044) | +0.001 (-0.000 to +0.003) | +0.04 (-0.10 to +0.20) | 6-10-0, -4.21u | not supported |
| Assists | 355 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +1.06 (+0.91 to +1.20) | 229-267-0, -0.67u | not supported |
| Blocks | 223 | +0.006 (-0.009 to +0.021) | -0.001 (-0.002 to +0.001) | +0.55 (+0.23 to +0.87) | 1-4-0, -3.07u | not supported |
| Points | 355 | +0.006 (+0.002 to +0.010) | -0.000 (-0.001 to -0.000) | +0.94 (+0.80 to +1.09) | 272-297-0, -3.28u | supported |
| Points + assists | 355 | +0.010 (+0.004 to +0.015) | -0.000 (-0.001 to +0.000) | +0.97 (+0.84 to +1.10) | 93-104-0, -8.10u | not supported |
| Points + rebounds | 355 | +0.006 (+0.001 to +0.010) | -0.001 (-0.001 to -0.000) | +1.00 (+0.88 to +1.12) | 164-183-0, -10.67u | supported |
| Points + rebounds + assists | 355 | +0.012 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +0.89 (+0.74 to +1.02) | 188-208-0, -11.79u | not supported |
| Rebounds | 355 | +0.011 (+0.006 to +0.016) | -0.000 (-0.001 to +0.000) | +1.03 (+0.90 to +1.15) | 247-286-0, -18.81u | not supported |
| Rebounds + assists | 355 | +0.015 (+0.008 to +0.022) | -0.000 (-0.001 to +0.000) | +1.00 (+0.85 to +1.14) | 190-204-0, -8.61u | not supported |
| Steals | 297 | -0.001 (-0.009 to +0.009) | -0.001 (-0.002 to -0.000) | +0.41 (+0.22 to +0.63) | 6-3-0, +4.37u | supported |
| Threes made | 355 | +0.010 (+0.005 to +0.015) | -0.000 (-0.000 to +0.000) | +0.52 (+0.43 to +0.61) | 197-281-0, -14.37u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1678 bets, 724-954-0, -105.25u (ROI -0.06 (-0.12 to -0.01))
- Props, model: 1746 bets, 863-883-0, +30.23u (ROI +0.02 (-0.04 to +0.08))
- Game lines, price: 44 bets, 9-35-0, -9.06u (ROI -0.21 (-0.67 to +0.36))
- Game lines, model: 115 bets, 43-72-0, -11.70u (ROI -0.10 (-0.33 to +0.14))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
