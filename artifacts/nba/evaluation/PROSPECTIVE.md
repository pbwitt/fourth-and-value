# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Thu, Dec 31, 2026, 5:08 PM EST. 483 of 487 tipped games graded through Dec 31; 46288 main-line and 98273 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 483 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.86 (+0.78 to +0.94) | 2197-2450-0, -0.05u | not supported |
| **All game lines** | 483 | +0.021 (+0.009 to +0.034) | +0.001 (-0.000 to +0.002) | +0.24 (+0.04 to +0.46) | 77-150-0, -12.72u | not supported |
| Moneyline | 483 | +0.022 (+0.005 to +0.039) | +0.001 (-0.001 to +0.002) | +0.47 (+0.12 to +0.84) | 47-121-0, -12.62u | not supported |
| Spread | 479 | +0.018 (+0.001 to +0.035) | +0.000 (-0.002 to +0.002) | -0.05 (-0.20 to +0.10) | 24-19-0, +4.11u | not supported |
| Game total | 481 | +0.022 (+0.008 to +0.038) | +0.001 (-0.000 to +0.002) | +0.04 (-0.08 to +0.17) | 6-10-0, -4.21u | not supported |
| Assists | 483 | +0.014 (+0.010 to +0.020) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.10) | 311-342-0, +22.38u | not supported |
| Blocks | 318 | +0.003 (-0.009 to +0.015) | -0.001 (-0.002 to +0.000) | +0.68 (+0.40 to +0.97) | 1-5-0, -4.07u | not supported |
| Points | 483 | +0.008 (+0.004 to +0.011) | -0.000 (-0.001 to +0.000) | +0.91 (+0.78 to +1.05) | 376-415-0, -8.83u | not supported |
| Points + assists | 483 | +0.012 (+0.007 to +0.017) | -0.000 (-0.000 to +0.000) | +0.88 (+0.75 to +0.98) | 142-142-0, +4.19u | not supported |
| Points + rebounds | 483 | +0.007 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +0.92 (+0.81 to +1.02) | 232-236-0, +6.37u | supported |
| Points + rebounds + assists | 483 | +0.013 (+0.008 to +0.018) | -0.000 (-0.001 to +0.000) | +0.80 (+0.68 to +0.92) | 262-284-0, -10.32u | not supported |
| Rebounds | 483 | +0.008 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +1.03 (+0.92 to +1.15) | 356-380-0, +10.78u | supported |
| Rebounds + assists | 483 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +0.94 (+0.82 to +1.07) | 236-253-0, -11.86u | not supported |
| Steals | 418 | -0.001 (-0.007 to +0.006) | -0.001 (-0.002 to -0.000) | +0.40 (+0.23 to +0.58) | 6-3-0, +4.37u | supported |
| Threes made | 483 | +0.010 (+0.005 to +0.013) | +0.000 (-0.000 to +0.000) | +0.49 (+0.41 to +0.57) | 275-390-0, -13.05u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2329 bets, 1059-1270-0, -26.62u (ROI -0.01 (-0.06 to +0.03))
- Props, model: 2318 bets, 1138-1180-0, +26.57u (ROI +0.01 (-0.04 to +0.06))
- Game lines, price: 67 bets, 16-51-0, +1.24u (ROI +0.02 (-0.44 to +0.55))
- Game lines, model: 160 bets, 61-99-0, -13.95u (ROI -0.09 (-0.30 to +0.14))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
