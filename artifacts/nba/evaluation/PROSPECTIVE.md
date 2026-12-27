# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sun, Dec 27, 2026, 6:53 AM EST. 451 of 451 tipped games graded through Dec 26; 43232 main-line and 91778 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 451 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to -0.000) | +0.88 (+0.81 to +0.96) | 2059-2285-0, +8.18u | supported |
| **All game lines** | 451 | +0.022 (+0.011 to +0.034) | +0.001 (-0.000 to +0.002) | +0.27 (+0.07 to +0.47) | 68-135-0, -18.56u | not supported |
| Moneyline | 451 | +0.023 (+0.006 to +0.042) | +0.001 (-0.001 to +0.002) | +0.52 (+0.17 to +0.87) | 42-108-0, -16.67u | not supported |
| Spread | 447 | +0.019 (+0.003 to +0.037) | +0.000 (-0.002 to +0.002) | -0.04 (-0.19 to +0.12) | 20-17-0, +2.31u | not supported |
| Game total | 449 | +0.022 (+0.007 to +0.037) | +0.001 (-0.001 to +0.003) | +0.05 (-0.08 to +0.17) | 6-10-0, -4.21u | not supported |
| Assists | 451 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +0.99 (+0.87 to +1.12) | 287-321-0, +14.15u | not supported |
| Blocks | 294 | +0.003 (-0.009 to +0.016) | -0.001 (-0.002 to +0.000) | +0.67 (+0.40 to +0.98) | 1-4-0, -3.07u | not supported |
| Points | 451 | +0.007 (+0.003 to +0.011) | -0.000 (-0.001 to +0.000) | +0.92 (+0.78 to +1.06) | 354-380-0, +1.97u | not supported |
| Points + assists | 451 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +0.89 (+0.77 to +1.01) | 133-131-0, +6.09u | not supported |
| Points + rebounds | 451 | +0.007 (+0.002 to +0.011) | -0.001 (-0.001 to -0.000) | +0.95 (+0.84 to +1.06) | 219-223-0, +6.07u | supported |
| Points + rebounds + assists | 451 | +0.012 (+0.008 to +0.018) | -0.000 (-0.001 to +0.000) | +0.83 (+0.70 to +0.95) | 251-263-0, -0.75u | not supported |
| Rebounds | 451 | +0.008 (+0.003 to +0.013) | -0.000 (-0.001 to +0.000) | +1.06 (+0.96 to +1.17) | 328-356-0, +4.44u | not supported |
| Rebounds + assists | 451 | +0.013 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +0.97 (+0.84 to +1.10) | 222-242-0, -15.06u | not supported |
| Steals | 388 | -0.001 (-0.009 to +0.005) | -0.001 (-0.002 to -0.000) | +0.40 (+0.23 to +0.58) | 6-3-0, +4.37u | supported |
| Threes made | 451 | +0.009 (+0.005 to +0.013) | -0.000 (-0.000 to +0.000) | +0.50 (+0.41 to +0.59) | 258-362-0, -10.02u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2171 bets, 980-1191-0, -41.35u (ROI -0.02 (-0.07 to +0.03))
- Props, model: 2173 bets, 1079-1094-0, +49.53u (ROI +0.02 (-0.03 to +0.08))
- Game lines, price: 56 bets, 13-43-0, -4.76u (ROI -0.09 (-0.52 to +0.44))
- Game lines, model: 147 bets, 55-92-0, -13.80u (ROI -0.09 (-0.31 to +0.13))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
