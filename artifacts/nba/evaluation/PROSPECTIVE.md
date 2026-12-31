# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Thu, Dec 31, 2026, 6:55 AM EST. 482 of 482 tipped games graded through Dec 30; 46188 main-line and 98057 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 482 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.86 (+0.78 to +0.94) | 2191-2444-0, -0.91u | not supported |
| **All game lines** | 482 | +0.021 (+0.009 to +0.033) | +0.001 (-0.001 to +0.002) | +0.24 (+0.04 to +0.46) | 77-149-0, -11.72u | not supported |
| Moneyline | 482 | +0.022 (+0.005 to +0.039) | +0.001 (-0.001 to +0.002) | +0.47 (+0.12 to +0.84) | 47-120-0, -11.62u | not supported |
| Spread | 478 | +0.017 (-0.000 to +0.037) | +0.000 (-0.002 to +0.002) | -0.05 (-0.20 to +0.10) | 24-19-0, +4.11u | not supported |
| Game total | 480 | +0.023 (+0.008 to +0.037) | +0.001 (-0.000 to +0.002) | +0.04 (-0.08 to +0.17) | 6-10-0, -4.21u | not supported |
| Assists | 482 | +0.015 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.09) | 310-341-0, +22.18u | not supported |
| Blocks | 317 | +0.002 (-0.009 to +0.014) | -0.001 (-0.002 to +0.000) | +0.68 (+0.41 to +0.97) | 1-4-0, -3.07u | not supported |
| Points | 482 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.91 (+0.78 to +1.05) | 375-414-0, -8.88u | not supported |
| Points + assists | 482 | +0.012 (+0.007 to +0.017) | -0.000 (-0.000 to +0.000) | +0.88 (+0.76 to +0.99) | 142-142-0, +4.19u | not supported |
| Points + rebounds | 482 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to -0.000) | +0.92 (+0.82 to +1.02) | 232-236-0, +6.37u | supported |
| Points + rebounds + assists | 482 | +0.013 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +0.80 (+0.68 to +0.91) | 261-284-0, -11.25u | not supported |
| Rebounds | 482 | +0.008 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +1.03 (+0.91 to +1.15) | 354-378-0, +10.25u | supported |
| Rebounds + assists | 482 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +0.94 (+0.81 to +1.06) | 236-252-0, -10.86u | not supported |
| Steals | 417 | -0.001 (-0.008 to +0.006) | -0.001 (-0.002 to -0.000) | +0.40 (+0.22 to +0.57) | 6-3-0, +4.37u | supported |
| Threes made | 482 | +0.010 (+0.006 to +0.014) | +0.000 (-0.000 to +0.000) | +0.49 (+0.41 to +0.58) | 274-390-0, -14.20u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2324 bets, 1056-1268-0, -28.22u (ROI -0.01 (-0.06 to +0.03))
- Props, model: 2311 bets, 1135-1176-0, +27.31u (ROI +0.01 (-0.04 to +0.06))
- Game lines, price: 66 bets, 16-50-0, +2.23u (ROI +0.03 (-0.47 to +0.63))
- Game lines, model: 160 bets, 61-99-0, -13.95u (ROI -0.09 (-0.30 to +0.14))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
