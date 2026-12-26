# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sat, Dec 26, 2026, 5:08 PM EST. 444 of 445 tipped games graded through Dec 26; 42604 main-line and 90440 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 444 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to -0.000) | +0.89 (+0.80 to +0.96) | 2021-2257-0, -6.42u | supported |
| **All game lines** | 444 | +0.023 (+0.011 to +0.035) | +0.001 (-0.000 to +0.002) | +0.28 (+0.08 to +0.50) | 67-134-0, -19.36u | not supported |
| Moneyline | 444 | +0.025 (+0.008 to +0.042) | +0.001 (-0.001 to +0.003) | +0.55 (+0.19 to +0.90) | 41-107-0, -17.47u | not supported |
| Spread | 440 | +0.020 (+0.002 to +0.038) | +0.000 (-0.001 to +0.002) | -0.04 (-0.21 to +0.12) | 20-17-0, +2.31u | not supported |
| Game total | 442 | +0.023 (+0.007 to +0.038) | +0.001 (-0.000 to +0.003) | +0.04 (-0.08 to +0.18) | 6-10-0, -4.21u | not supported |
| Assists | 444 | +0.014 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +0.99 (+0.86 to +1.11) | 284-320-0, +11.41u | not supported |
| Blocks | 290 | +0.002 (-0.009 to +0.015) | -0.001 (-0.002 to +0.000) | +0.67 (+0.39 to +0.95) | 1-4-0, -3.07u | not supported |
| Points | 444 | +0.008 (+0.003 to +0.012) | -0.000 (-0.001 to +0.000) | +0.93 (+0.79 to +1.07) | 347-373-0, +1.49u | not supported |
| Points + assists | 444 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +0.90 (+0.77 to +1.02) | 131-128-0, +6.94u | not supported |
| Points + rebounds | 444 | +0.007 (+0.003 to +0.011) | -0.000 (-0.001 to -0.000) | +0.95 (+0.84 to +1.06) | 211-221-0, +0.20u | supported |
| Points + rebounds + assists | 444 | +0.012 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +0.83 (+0.70 to +0.95) | 245-263-0, -7.02u | not supported |
| Rebounds | 444 | +0.008 (+0.004 to +0.013) | -0.000 (-0.001 to +0.000) | +1.07 (+0.96 to +1.18) | 322-347-0, +5.92u | not supported |
| Rebounds + assists | 444 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +0.97 (+0.84 to +1.09) | 221-240-0, -14.36u | not supported |
| Steals | 382 | -0.001 (-0.008 to +0.006) | -0.001 (-0.002 to -0.000) | +0.40 (+0.21 to +0.60) | 6-3-0, +4.37u | supported |
| Threes made | 444 | +0.009 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.50 (+0.41 to +0.58) | 253-358-0, -12.30u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2139 bets, 963-1176-0, -46.61u (ROI -0.02 (-0.07 to +0.03))
- Props, model: 2139 bets, 1058-1081-0, +40.19u (ROI +0.02 (-0.04 to +0.07))
- Game lines, price: 56 bets, 13-43-0, -4.76u (ROI -0.09 (-0.55 to +0.39))
- Game lines, model: 145 bets, 54-91-0, -14.60u (ROI -0.10 (-0.33 to +0.11))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
