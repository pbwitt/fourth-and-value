# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Mon, Dec 21, 2026, 8:16 AM EST. 410 of 410 tipped games graded through Dec 20; 39298 main-line and 83398 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 410 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.91 (+0.83 to +0.99) | 1822-2088-0, -64.83u | not supported |
| **All game lines** | 410 | +0.023 (+0.012 to +0.036) | +0.001 (-0.000 to +0.002) | +0.24 (+0.04 to +0.46) | 64-121-0, -13.67u | not supported |
| Moneyline | 410 | +0.024 (+0.007 to +0.042) | +0.001 (-0.001 to +0.003) | +0.49 (+0.11 to +0.87) | 38-97-0, -14.78u | not supported |
| Spread | 406 | +0.021 (+0.002 to +0.040) | +0.000 (-0.001 to +0.002) | -0.08 (-0.25 to +0.08) | 20-14-0, +5.32u | not supported |
| Game total | 408 | +0.025 (+0.008 to +0.041) | +0.001 (-0.000 to +0.003) | +0.06 (-0.07 to +0.20) | 6-10-0, -4.21u | not supported |
| Assists | 410 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +1.02 (+0.89 to +1.15) | 258-299-0, +1.13u | not supported |
| Blocks | 269 | +0.002 (-0.009 to +0.015) | -0.001 (-0.002 to +0.000) | +0.59 (+0.31 to +0.91) | 1-4-0, -3.07u | not supported |
| Points | 410 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.95 (+0.80 to +1.10) | 312-347-0, -11.52u | not supported |
| Points + assists | 410 | +0.011 (+0.006 to +0.016) | -0.000 (-0.001 to +0.000) | +0.94 (+0.81 to +1.06) | 112-120-0, -5.21u | not supported |
| Points + rebounds | 410 | +0.006 (+0.002 to +0.011) | -0.001 (-0.001 to -0.000) | +0.97 (+0.85 to +1.08) | 187-202-0, -5.62u | supported |
| Points + rebounds + assists | 410 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +0.87 (+0.74 to +1.01) | 218-242-0, -13.85u | not supported |
| Rebounds | 410 | +0.009 (+0.005 to +0.014) | -0.000 (-0.001 to +0.000) | +1.05 (+0.93 to +1.17) | 291-320-0, -2.45u | not supported |
| Rebounds + assists | 410 | +0.015 (+0.009 to +0.021) | -0.000 (-0.001 to +0.001) | +1.01 (+0.87 to +1.14) | 207-223-0, -11.22u | not supported |
| Steals | 350 | -0.001 (-0.008 to +0.007) | -0.001 (-0.002 to -0.000) | +0.42 (+0.22 to +0.62) | 6-3-0, +4.37u | supported |
| Threes made | 410 | +0.010 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.53 (+0.44 to +0.61) | 230-328-0, -17.39u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1945 bets, 863-1082-0, -73.04u (ROI -0.04 (-0.09 to +0.02))
- Props, model: 1965 bets, 959-1006-0, +8.21u (ROI +0.00 (-0.06 to +0.06))
- Game lines, price: 54 bets, 13-41-0, -2.77u (ROI -0.05 (-0.51 to +0.45))
- Game lines, model: 131 bets, 51-80-0, -10.91u (ROI -0.08 (-0.30 to +0.14))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
