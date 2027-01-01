# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Fri, Jan 1, 2027, 5:09 PM EST. 491 of 491 tipped games graded through Dec 31; 47034 main-line and 99623 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 491 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.86 (+0.78 to +0.94) | 2224-2462-0, +19.30u | not supported |
| **All game lines** | 491 | +0.021 (+0.010 to +0.034) | +0.001 (-0.001 to +0.002) | +0.26 (+0.06 to +0.47) | 77-154-0, -16.72u | not supported |
| Moneyline | 491 | +0.022 (+0.005 to +0.039) | +0.001 (-0.001 to +0.002) | +0.50 (+0.16 to +0.85) | 47-125-0, -16.62u | not supported |
| Spread | 487 | +0.018 (-0.001 to +0.034) | +0.000 (-0.002 to +0.002) | -0.05 (-0.19 to +0.09) | 24-19-0, +4.11u | not supported |
| Game total | 489 | +0.023 (+0.009 to +0.037) | +0.001 (-0.000 to +0.002) | +0.04 (-0.07 to +0.17) | 6-10-0, -4.21u | not supported |
| Assists | 491 | +0.014 (+0.009 to +0.019) | -0.000 (-0.001 to +0.000) | +0.96 (+0.84 to +1.07) | 314-344-0, +24.13u | not supported |
| Blocks | 322 | +0.003 (-0.007 to +0.015) | -0.001 (-0.002 to +0.000) | +0.66 (+0.40 to +0.97) | 1-5-0, -4.07u | not supported |
| Points | 491 | +0.008 (+0.004 to +0.011) | -0.000 (-0.001 to +0.000) | +0.93 (+0.80 to +1.07) | 383-417-0, -2.38u | not supported |
| Points + assists | 491 | +0.012 (+0.008 to +0.017) | -0.000 (-0.000 to +0.000) | +0.87 (+0.76 to +0.99) | 143-143-0, +4.21u | not supported |
| Points + rebounds | 491 | +0.008 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +0.92 (+0.82 to +1.02) | 235-236-0, +9.62u | supported |
| Points + rebounds + assists | 491 | +0.013 (+0.008 to +0.018) | -0.000 (-0.001 to +0.000) | +0.80 (+0.67 to +0.92) | 262-285-0, -11.32u | not supported |
| Rebounds | 491 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +1.03 (+0.93 to +1.14) | 362-382-0, +14.91u | not supported |
| Rebounds + assists | 491 | +0.014 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +0.94 (+0.82 to +1.06) | 238-254-0, -10.64u | not supported |
| Steals | 426 | -0.001 (-0.007 to +0.006) | -0.001 (-0.002 to -0.000) | +0.39 (+0.22 to +0.57) | 6-3-0, +4.37u | supported |
| Threes made | 491 | +0.010 (+0.006 to +0.014) | +0.000 (-0.000 to +0.000) | +0.49 (+0.40 to +0.58) | 280-393-0, -9.52u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2352 bets, 1075-1277-0, -14.88u (ROI -0.01 (-0.05 to +0.04))
- Props, model: 2334 bets, 1149-1185-0, +34.17u (ROI +0.01 (-0.04 to +0.07))
- Game lines, price: 69 bets, 16-53-0, -0.77u (ROI -0.01 (-0.41 to +0.50))
- Game lines, model: 162 bets, 61-101-0, -15.95u (ROI -0.10 (-0.31 to +0.11))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
