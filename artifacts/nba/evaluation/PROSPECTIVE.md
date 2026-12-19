# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sat, Dec 19, 2026, 12:04 PM EST. 396 of 396 tipped games graded through Dec 18; 37949 main-line and 80494 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 396 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.91 (+0.83 to +0.99) | 1765-2020-0, -61.82u | not supported |
| **All game lines** | 396 | +0.025 (+0.011 to +0.036) | +0.001 (-0.000 to +0.002) | +0.25 (+0.03 to +0.48) | 60-116-0, -15.50u | not supported |
| Moneyline | 396 | +0.026 (+0.007 to +0.045) | +0.001 (-0.001 to +0.003) | +0.52 (+0.12 to +0.93) | 36-92-0, -14.68u | not supported |
| Spread | 393 | +0.023 (+0.005 to +0.042) | +0.001 (-0.001 to +0.003) | -0.09 (-0.26 to +0.08) | 18-14-0, +3.39u | not supported |
| Game total | 394 | +0.025 (+0.009 to +0.041) | +0.001 (-0.000 to +0.003) | +0.05 (-0.09 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 396 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +1.03 (+0.89 to +1.16) | 251-289-0, +2.04u | not supported |
| Blocks | 258 | +0.003 (-0.010 to +0.016) | -0.001 (-0.002 to +0.001) | +0.58 (+0.27 to +0.88) | 1-4-0, -3.07u | not supported |
| Points | 396 | +0.007 (+0.003 to +0.011) | -0.000 (-0.001 to +0.000) | +0.95 (+0.80 to +1.08) | 302-333-0, -7.78u | not supported |
| Points + assists | 396 | +0.010 (+0.005 to +0.015) | -0.000 (-0.001 to +0.000) | +0.95 (+0.82 to +1.07) | 111-116-0, -2.16u | not supported |
| Points + rebounds | 396 | +0.006 (+0.002 to +0.011) | -0.001 (-0.001 to -0.000) | +0.96 (+0.85 to +1.08) | 181-198-0, -7.85u | supported |
| Points + rebounds + assists | 396 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +0.87 (+0.75 to +1.01) | 212-232-0, -10.02u | not supported |
| Rebounds | 396 | +0.010 (+0.005 to +0.015) | -0.000 (-0.001 to +0.000) | +1.03 (+0.92 to +1.15) | 280-311-0, -5.97u | not supported |
| Rebounds + assists | 396 | +0.015 (+0.009 to +0.021) | -0.000 (-0.001 to +0.000) | +1.00 (+0.87 to +1.14) | 204-217-0, -8.31u | not supported |
| Steals | 337 | -0.001 (-0.009 to +0.007) | -0.001 (-0.002 to -0.000) | +0.41 (+0.22 to +0.62) | 6-3-0, +4.37u | supported |
| Threes made | 396 | +0.010 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.52 (+0.44 to +0.61) | 217-317-0, -23.05u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1883 bets, 832-1051-0, -80.03u (ROI -0.04 (-0.10 to +0.01))
- Props, model: 1902 bets, 933-969-0, +18.21u (ROI +0.01 (-0.05 to +0.07))
- Game lines, price: 50 bets, 11-39-0, -5.67u (ROI -0.11 (-0.58 to +0.39))
- Game lines, model: 126 bets, 49-77-0, -9.83u (ROI -0.08 (-0.30 to +0.16))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
