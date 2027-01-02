# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sat, Jan 2, 2027, 6:55 AM EST. 497 of 497 tipped games graded through Jan 1; 47593 main-line and 100733 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 497 | +0.010 (+0.008 to +0.013) | -0.000 (-0.001 to +0.000) | +0.86 (+0.79 to +0.94) | 2257-2496-0, +19.81u | not supported |
| **All game lines** | 497 | +0.020 (+0.009 to +0.031) | +0.000 (-0.001 to +0.002) | +0.26 (+0.06 to +0.46) | 79-159-0, -15.31u | not supported |
| Moneyline | 497 | +0.020 (+0.003 to +0.036) | +0.000 (-0.002 to +0.002) | +0.51 (+0.16 to +0.87) | 48-129-0, -15.12u | not supported |
| Spread | 493 | +0.017 (+0.000 to +0.034) | +0.000 (-0.002 to +0.002) | -0.05 (-0.19 to +0.10) | 25-19-0, +5.02u | not supported |
| Game total | 495 | +0.023 (+0.009 to +0.038) | +0.001 (-0.000 to +0.002) | +0.04 (-0.08 to +0.17) | 6-11-0, -5.21u | not supported |
| Assists | 497 | +0.014 (+0.009 to +0.019) | -0.000 (-0.001 to +0.000) | +0.96 (+0.84 to +1.08) | 319-349-0, +25.23u | not supported |
| Blocks | 325 | +0.003 (-0.008 to +0.014) | -0.001 (-0.002 to +0.000) | +0.66 (+0.39 to +0.91) | 1-5-0, -4.07u | not supported |
| Points | 497 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.93 (+0.79 to +1.05) | 390-425-0, -3.35u | not supported |
| Points + assists | 497 | +0.012 (+0.007 to +0.017) | -0.000 (-0.000 to +0.000) | +0.88 (+0.76 to +0.99) | 145-146-0, +3.17u | not supported |
| Points + rebounds | 497 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to -0.000) | +0.93 (+0.82 to +1.03) | 238-240-0, +8.87u | supported |
| Points + rebounds + assists | 497 | +0.013 (+0.008 to +0.018) | -0.000 (-0.001 to +0.000) | +0.79 (+0.68 to +0.91) | 267-289-0, -10.65u | not supported |
| Rebounds | 497 | +0.008 (+0.004 to +0.013) | -0.000 (-0.001 to +0.000) | +1.03 (+0.91 to +1.14) | 365-387-0, +13.32u | not supported |
| Rebounds + assists | 497 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +0.94 (+0.81 to +1.07) | 239-254-0, -9.77u | not supported |
| Steals | 432 | -0.001 (-0.008 to +0.006) | -0.001 (-0.002 to -0.000) | +0.38 (+0.21 to +0.56) | 6-4-0, +3.37u | supported |
| Threes made | 497 | +0.010 (+0.006 to +0.014) | -0.000 (-0.000 to +0.000) | +0.49 (+0.41 to +0.57) | 287-397-0, -6.31u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2367 bets, 1081-1286-0, -15.76u (ROI -0.01 (-0.06 to +0.04))
- Props, model: 2386 bets, 1176-1210-0, +35.56u (ROI +0.01 (-0.04 to +0.07))
- Game lines, price: 72 bets, 17-55-0, +2.73u (ROI +0.04 (-0.40 to +0.59))
- Game lines, model: 166 bets, 62-104-0, -18.04u (ROI -0.11 (-0.29 to +0.09))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
