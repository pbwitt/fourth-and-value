# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Thu, Dec 3, 2026, 6:51 AM EST. 307 of 307 tipped games graded through Dec 2; 29104 main-line and 60909 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 307 | +0.011 (+0.007 to +0.014) | -0.000 (-0.001 to +0.000) | +0.92 (+0.84 to +1.02) | 1419-1635-0, -60.56u | not supported |
| **All game lines** | 307 | +0.027 (+0.013 to +0.041) | +0.001 (-0.000 to +0.003) | +0.34 (+0.10 to +0.60) | 45-86-0, -11.77u | not supported |
| Moneyline | 307 | +0.031 (+0.011 to +0.052) | +0.002 (-0.001 to +0.004) | +0.67 (+0.24 to +1.08) | 27-72-0, -15.06u | not supported |
| Spread | 304 | +0.025 (+0.002 to +0.049) | +0.001 (-0.001 to +0.003) | -0.09 (-0.28 to +0.10) | 15-11-0, +3.45u | not supported |
| Game total | 305 | +0.025 (+0.009 to +0.044) | +0.001 (-0.000 to +0.003) | +0.06 (-0.11 to +0.24) | 3-3-0, -0.16u | not supported |
| Assists | 307 | +0.013 (+0.006 to +0.020) | -0.000 (-0.001 to +0.000) | +1.09 (+0.92 to +1.25) | 201-238-0, -5.50u | not supported |
| Blocks | 190 | +0.006 (-0.010 to +0.022) | -0.001 (-0.002 to +0.001) | +0.70 (+0.32 to +1.14) | 1-4-0, -3.07u | not supported |
| Points | 307 | +0.008 (+0.003 to +0.013) | -0.000 (-0.001 to +0.000) | +0.94 (+0.78 to +1.11) | 246-259-0, +6.29u | not supported |
| Points + assists | 307 | +0.010 (+0.004 to +0.017) | -0.000 (-0.001 to +0.000) | +0.96 (+0.82 to +1.11) | 80-89-0, -5.94u | not supported |
| Points + rebounds | 307 | +0.007 (+0.001 to +0.012) | -0.001 (-0.001 to -0.000) | +0.98 (+0.85 to +1.11) | 149-167-0, -9.85u | supported |
| Points + rebounds + assists | 307 | +0.013 (+0.006 to +0.020) | -0.000 (-0.001 to +0.000) | +0.91 (+0.74 to +1.06) | 170-198-0, -20.63u | not supported |
| Rebounds | 307 | +0.012 (+0.006 to +0.018) | -0.000 (-0.001 to +0.000) | +1.04 (+0.90 to +1.17) | 227-250-0, -5.32u | not supported |
| Rebounds + assists | 307 | +0.017 (+0.009 to +0.025) | -0.000 (-0.001 to +0.001) | +1.00 (+0.84 to +1.16) | 168-184-0, -11.34u | not supported |
| Steals | 251 | +0.001 (-0.008 to +0.011) | -0.001 (-0.002 to +0.000) | +0.44 (+0.18 to +0.69) | 5-3-0, +2.43u | not supported |
| Threes made | 307 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.001) | +0.54 (+0.44 to +0.65) | 172-243-0, -7.63u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1469 bets, 638-831-0, -83.37u (ROI -0.06 (-0.11 to -0.00))
- Props, model: 1585 bets, 781-804-0, +22.81u (ROI +0.01 (-0.04 to +0.08))
- Game lines, price: 38 bets, 8-30-0, -7.57u (ROI -0.20 (-0.69 to +0.39))
- Game lines, model: 93 bets, 37-56-0, -4.21u (ROI -0.05 (-0.30 to +0.21))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
