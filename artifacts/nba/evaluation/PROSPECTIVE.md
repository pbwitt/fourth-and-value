# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sat, Dec 12, 2026, 6:52 AM EST. 341 of 341 tipped games graded through Dec 11; 32572 main-line and 68690 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 341 | +0.010 (+0.007 to +0.014) | -0.000 (-0.001 to +0.000) | +0.93 (+0.84 to +1.01) | 1528-1779-0, -82.96u | not supported |
| **All game lines** | 341 | +0.029 (+0.015 to +0.043) | +0.001 (+0.000 to +0.003) | +0.27 (+0.04 to +0.50) | 50-101-0, -19.28u | not supported |
| Moneyline | 341 | +0.032 (+0.013 to +0.052) | +0.002 (-0.000 to +0.004) | +0.57 (+0.18 to +0.97) | 30-79-0, -16.50u | not supported |
| Spread | 338 | +0.028 (+0.007 to +0.048) | +0.001 (-0.001 to +0.003) | -0.12 (-0.30 to +0.05) | 15-13-0, +1.45u | not supported |
| Game total | 339 | +0.026 (+0.008 to +0.044) | +0.001 (-0.000 to +0.003) | +0.04 (-0.11 to +0.19) | 5-9-0, -4.22u | not supported |
| Assists | 341 | +0.012 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +1.08 (+0.93 to +1.22) | 220-260-0, -4.93u | not supported |
| Blocks | 213 | +0.005 (-0.010 to +0.020) | -0.001 (-0.002 to +0.001) | +0.55 (+0.22 to +0.90) | 1-4-0, -3.07u | not supported |
| Points | 341 | +0.007 (+0.002 to +0.012) | -0.000 (-0.001 to +0.000) | +0.95 (+0.80 to +1.11) | 260-285-0, -4.07u | not supported |
| Points + assists | 341 | +0.010 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.98 (+0.84 to +1.12) | 89-100-0, -8.22u | not supported |
| Points + rebounds | 341 | +0.006 (+0.001 to +0.011) | -0.001 (-0.001 to -0.000) | +1.01 (+0.88 to +1.13) | 155-180-0, -16.77u | supported |
| Points + rebounds + assists | 341 | +0.013 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +0.90 (+0.75 to +1.05) | 179-205-0, -18.01u | not supported |
| Rebounds | 341 | +0.012 (+0.006 to +0.017) | -0.000 (-0.001 to +0.000) | +1.03 (+0.91 to +1.16) | 243-272-0, -9.32u | not supported |
| Rebounds + assists | 341 | +0.016 (+0.008 to +0.023) | -0.000 (-0.001 to +0.000) | +1.00 (+0.86 to +1.15) | 184-197-0, -7.77u | not supported |
| Steals | 284 | -0.001 (-0.011 to +0.008) | -0.001 (-0.002 to -0.000) | +0.43 (+0.23 to +0.66) | 6-3-0, +4.37u | supported |
| Threes made | 341 | +0.010 (+0.005 to +0.015) | -0.000 (-0.000 to +0.000) | +0.54 (+0.44 to +0.62) | 191-273-0, -15.16u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1612 bets, 693-919-0, -108.12u (ROI -0.07 (-0.13 to -0.01))
- Props, model: 1695 bets, 835-860-0, +25.16u (ROI +0.01 (-0.05 to +0.07))
- Game lines, price: 41 bets, 8-33-0, -10.56u (ROI -0.26 (-0.72 to +0.27))
- Game lines, model: 110 bets, 42-68-0, -8.72u (ROI -0.08 (-0.34 to +0.20))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
