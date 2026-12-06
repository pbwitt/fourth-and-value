# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sun, Dec 6, 2026, 6:51 AM EST. 314 of 314 tipped games graded through Dec 5; 29857 main-line and 62594 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 314 | +0.011 (+0.006 to +0.015) | -0.000 (-0.001 to +0.000) | +0.93 (+0.84 to +1.03) | 1453-1673-0, -61.10u | not supported |
| **All game lines** | 314 | +0.028 (+0.014 to +0.043) | +0.001 (-0.000 to +0.003) | +0.33 (+0.10 to +0.58) | 46-92-0, -16.77u | not supported |
| Moneyline | 314 | +0.032 (+0.012 to +0.051) | +0.002 (-0.000 to +0.004) | +0.65 (+0.25 to +1.07) | 28-75-0, -17.06u | not supported |
| Spread | 311 | +0.026 (+0.005 to +0.047) | +0.001 (-0.001 to +0.003) | -0.09 (-0.29 to +0.09) | 15-12-0, +2.45u | not supported |
| Game total | 312 | +0.025 (+0.008 to +0.043) | +0.001 (-0.000 to +0.003) | +0.06 (-0.11 to +0.24) | 3-5-0, -2.16u | not supported |
| Assists | 314 | +0.013 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +1.09 (+0.94 to +1.24) | 211-242-0, +1.95u | not supported |
| Blocks | 197 | +0.006 (-0.010 to +0.020) | -0.001 (-0.002 to +0.001) | +0.64 (+0.30 to +1.00) | 1-4-0, -3.07u | not supported |
| Points | 314 | +0.008 (+0.003 to +0.013) | -0.000 (-0.001 to +0.000) | +0.96 (+0.80 to +1.12) | 250-267-0, +2.67u | not supported |
| Points + assists | 314 | +0.010 (+0.004 to +0.016) | -0.000 (-0.001 to +0.000) | +0.98 (+0.83 to +1.13) | 82-92-0, -7.06u | not supported |
| Points + rebounds | 314 | +0.007 (+0.001 to +0.012) | -0.001 (-0.001 to -0.000) | +1.00 (+0.87 to +1.12) | 150-170-0, -11.85u | supported |
| Points + rebounds + assists | 314 | +0.013 (+0.006 to +0.020) | -0.000 (-0.001 to +0.000) | +0.93 (+0.77 to +1.08) | 171-199-0, -20.58u | not supported |
| Rebounds | 314 | +0.012 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +1.03 (+0.89 to +1.15) | 234-257-0, -5.25u | not supported |
| Rebounds + assists | 314 | +0.016 (+0.009 to +0.024) | -0.000 (-0.001 to +0.001) | +1.00 (+0.84 to +1.16) | 172-185-0, -8.62u | not supported |
| Steals | 258 | -0.000 (-0.009 to +0.010) | -0.001 (-0.002 to -0.000) | +0.43 (+0.19 to +0.69) | 5-3-0, +2.43u | supported |
| Threes made | 314 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.001) | +0.54 (+0.43 to +0.64) | 177-254-0, -11.71u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1507 bets, 654-853-0, -87.29u (ROI -0.06 (-0.12 to -0.00))
- Props, model: 1619 bets, 799-820-0, +26.19u (ROI +0.02 (-0.04 to +0.08))
- Game lines, price: 39 bets, 8-31-0, -8.56u (ROI -0.22 (-0.69 to +0.35))
- Game lines, model: 99 bets, 38-61-0, -8.21u (ROI -0.08 (-0.36 to +0.20))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
