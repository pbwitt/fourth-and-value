# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Fri, Dec 11, 2026, 5:06 PM EST. 340 of 340 tipped games graded through Dec 10; 32462 main-line and 68457 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 340 | +0.010 (+0.006 to +0.014) | -0.000 (-0.001 to +0.000) | +0.92 (+0.83 to +1.01) | 1523-1773-0, -82.79u | not supported |
| **All game lines** | 340 | +0.029 (+0.014 to +0.043) | +0.001 (+0.000 to +0.003) | +0.27 (+0.06 to +0.51) | 50-101-0, -19.28u | not supported |
| Moneyline | 340 | +0.032 (+0.013 to +0.052) | +0.002 (-0.000 to +0.004) | +0.57 (+0.20 to +0.95) | 30-79-0, -16.50u | not supported |
| Spread | 337 | +0.028 (+0.008 to +0.050) | +0.001 (-0.001 to +0.003) | -0.12 (-0.30 to +0.06) | 15-13-0, +1.45u | not supported |
| Game total | 338 | +0.026 (+0.008 to +0.043) | +0.001 (-0.000 to +0.003) | +0.04 (-0.11 to +0.20) | 5-9-0, -4.22u | not supported |
| Assists | 340 | +0.012 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +1.07 (+0.93 to +1.22) | 219-258-0, -4.58u | not supported |
| Blocks | 212 | +0.006 (-0.009 to +0.022) | -0.001 (-0.002 to +0.001) | +0.55 (+0.23 to +0.95) | 1-4-0, -3.07u | not supported |
| Points | 340 | +0.007 (+0.003 to +0.012) | -0.000 (-0.001 to +0.000) | +0.94 (+0.79 to +1.08) | 260-284-0, -3.06u | not supported |
| Points + assists | 340 | +0.011 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.98 (+0.85 to +1.11) | 88-100-0, -9.16u | not supported |
| Points + rebounds | 340 | +0.006 (+0.001 to +0.011) | -0.001 (-0.001 to -0.000) | +1.01 (+0.89 to +1.12) | 155-179-0, -15.77u | supported |
| Points + rebounds + assists | 340 | +0.013 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +0.90 (+0.76 to +1.05) | 177-205-0, -20.11u | not supported |
| Rebounds | 340 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +1.02 (+0.89 to +1.14) | 243-272-0, -9.32u | not supported |
| Rebounds + assists | 340 | +0.016 (+0.008 to +0.023) | -0.000 (-0.001 to +0.000) | +1.00 (+0.85 to +1.15) | 183-196-0, -7.91u | not supported |
| Steals | 283 | -0.001 (-0.010 to +0.008) | -0.001 (-0.002 to -0.000) | +0.42 (+0.18 to +0.63) | 6-3-0, +4.37u | supported |
| Threes made | 340 | +0.010 (+0.005 to +0.015) | -0.000 (-0.000 to +0.000) | +0.53 (+0.43 to +0.64) | 191-272-0, -14.16u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1608 bets, 690-918-0, -110.85u (ROI -0.07 (-0.13 to -0.01))
- Props, model: 1688 bets, 833-855-0, +28.06u (ROI +0.02 (-0.04 to +0.07))
- Game lines, price: 41 bets, 8-33-0, -10.56u (ROI -0.26 (-0.74 to +0.30))
- Game lines, model: 110 bets, 42-68-0, -8.72u (ROI -0.08 (-0.33 to +0.17))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
