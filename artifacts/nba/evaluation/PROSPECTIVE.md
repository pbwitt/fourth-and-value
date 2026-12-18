# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Fri, Dec 18, 2026, 6:53 AM EST. 384 of 384 tipped games graded through Dec 17; 36675 main-line and 77809 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 384 | +0.010 (+0.006 to +0.013) | -0.000 (-0.001 to +0.000) | +0.92 (+0.84 to +1.00) | 1696-1964-0, -83.18u | not supported |
| **All game lines** | 384 | +0.026 (+0.013 to +0.039) | +0.001 (-0.000 to +0.002) | +0.28 (+0.06 to +0.48) | 57-112-0, -20.20u | not supported |
| Moneyline | 384 | +0.029 (+0.010 to +0.048) | +0.001 (-0.000 to +0.003) | +0.57 (+0.20 to +0.98) | 33-88-0, -19.38u | not supported |
| Spread | 381 | +0.026 (+0.007 to +0.047) | +0.001 (-0.001 to +0.003) | -0.10 (-0.26 to +0.07) | 18-14-0, +3.39u | not supported |
| Game total | 382 | +0.025 (+0.009 to +0.041) | +0.001 (-0.001 to +0.003) | +0.05 (-0.09 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 384 | +0.013 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +1.05 (+0.92 to +1.19) | 244-282-0, +0.78u | not supported |
| Blocks | 246 | +0.003 (-0.011 to +0.017) | -0.001 (-0.002 to +0.001) | +0.56 (+0.26 to +0.89) | 1-4-0, -3.07u | not supported |
| Points | 384 | +0.007 (+0.003 to +0.012) | -0.000 (-0.001 to +0.000) | +0.95 (+0.80 to +1.10) | 289-323-0, -11.52u | not supported |
| Points + assists | 384 | +0.011 (+0.006 to +0.016) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.09) | 104-114-0, -7.26u | not supported |
| Points + rebounds | 384 | +0.007 (+0.001 to +0.011) | -0.001 (-0.001 to -0.000) | +0.97 (+0.86 to +1.08) | 176-195-0, -10.45u | supported |
| Points + rebounds + assists | 384 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +0.88 (+0.75 to +1.03) | 201-225-0, -14.99u | not supported |
| Rebounds | 384 | +0.010 (+0.005 to +0.014) | -0.000 (-0.001 to +0.000) | +1.04 (+0.92 to +1.16) | 271-298-0, -3.51u | not supported |
| Rebounds + assists | 384 | +0.015 (+0.008 to +0.022) | -0.000 (-0.001 to +0.000) | +1.01 (+0.86 to +1.16) | 198-213-0, -9.74u | not supported |
| Steals | 325 | -0.000 (-0.008 to +0.008) | -0.001 (-0.002 to -0.000) | +0.43 (+0.22 to +0.65) | 6-3-0, +4.37u | supported |
| Threes made | 384 | +0.010 (+0.006 to +0.014) | -0.000 (-0.000 to +0.000) | +0.53 (+0.43 to +0.61) | 206-307-0, -27.78u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1806 bets, 786-1020-0, -102.27u (ROI -0.06 (-0.11 to -0.01))
- Props, model: 1854 bets, 910-944-0, +19.09u (ROI +0.01 (-0.04 to +0.07))
- Game lines, price: 46 bets, 9-37-0, -11.06u (ROI -0.24 (-0.70 to +0.29))
- Game lines, model: 123 bets, 48-75-0, -9.13u (ROI -0.07 (-0.33 to +0.17))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
