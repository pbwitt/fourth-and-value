# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Wed, Dec 16, 2026, 5:08 PM EST. 368 of 368 tipped games graded through Dec 15; 35148 main-line and 74364 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 368 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to -0.000) | +0.90 (+0.82 to +0.99) | 1645-1898-0, -72.71u | not supported |
| **All game lines** | 368 | +0.026 (+0.014 to +0.041) | +0.001 (-0.000 to +0.003) | +0.30 (+0.08 to +0.50) | 54-108-0, -19.62u | not supported |
| Moneyline | 368 | +0.028 (+0.009 to +0.046) | +0.001 (-0.000 to +0.003) | +0.60 (+0.21 to +0.98) | 32-84-0, -16.88u | not supported |
| Spread | 365 | +0.026 (+0.009 to +0.046) | +0.001 (-0.001 to +0.003) | -0.10 (-0.27 to +0.08) | 16-14-0, +1.47u | not supported |
| Game total | 366 | +0.025 (+0.008 to +0.042) | +0.001 (-0.000 to +0.003) | +0.05 (-0.10 to +0.20) | 6-10-0, -4.21u | not supported |
| Assists | 368 | +0.014 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +1.05 (+0.91 to +1.18) | 235-274-0, -1.58u | not supported |
| Blocks | 232 | +0.004 (-0.009 to +0.018) | -0.001 (-0.002 to +0.001) | +0.56 (+0.26 to +0.90) | 1-4-0, -3.07u | not supported |
| Points | 368 | +0.007 (+0.002 to +0.011) | -0.000 (-0.001 to +0.000) | +0.92 (+0.78 to +1.07) | 284-307-0, -1.22u | not supported |
| Points + assists | 368 | +0.010 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.95 (+0.83 to +1.08) | 101-110-0, -6.44u | not supported |
| Points + rebounds | 368 | +0.006 (+0.001 to +0.010) | -0.001 (-0.001 to -0.000) | +0.97 (+0.85 to +1.09) | 171-190-0, -10.44u | supported |
| Points + rebounds + assists | 368 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +0.87 (+0.72 to +1.00) | 194-218-0, -15.57u | not supported |
| Rebounds | 368 | +0.010 (+0.005 to +0.015) | -0.000 (-0.001 to +0.000) | +1.02 (+0.90 to +1.14) | 257-292-0, -12.68u | not supported |
| Rebounds + assists | 368 | +0.015 (+0.009 to +0.023) | -0.000 (-0.001 to +0.000) | +0.99 (+0.84 to +1.13) | 194-207-0, -7.90u | not supported |
| Steals | 310 | -0.000 (-0.009 to +0.008) | -0.001 (-0.002 to -0.000) | +0.42 (+0.19 to +0.64) | 6-3-0, +4.37u | supported |
| Threes made | 368 | +0.010 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.52 (+0.43 to +0.62) | 202-293-0, -18.17u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1739 bets, 754-985-0, -103.11u (ROI -0.06 (-0.12 to -0.01))
- Props, model: 1804 bets, 891-913-0, +30.39u (ROI +0.02 (-0.04 to +0.08))
- Game lines, price: 44 bets, 9-35-0, -9.06u (ROI -0.21 (-0.69 to +0.34))
- Game lines, model: 118 bets, 45-73-0, -10.56u (ROI -0.09 (-0.32 to +0.18))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
