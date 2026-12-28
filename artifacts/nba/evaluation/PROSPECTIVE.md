# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Mon, Dec 28, 2026, 5:09 PM EST. 463 of 463 tipped games graded through Dec 27; 44261 main-line and 94055 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 463 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to -0.000) | +0.87 (+0.80 to +0.95) | 2112-2347-0, +4.25u | supported |
| **All game lines** | 463 | +0.020 (+0.008 to +0.032) | +0.001 (-0.001 to +0.002) | +0.24 (+0.03 to +0.44) | 74-140-0, -7.42u | not supported |
| Moneyline | 463 | +0.021 (+0.004 to +0.038) | +0.001 (-0.001 to +0.002) | +0.47 (+0.11 to +0.81) | 44-112-0, -8.32u | not supported |
| Spread | 459 | +0.018 (-0.000 to +0.035) | +0.000 (-0.002 to +0.002) | -0.04 (-0.20 to +0.11) | 24-18-0, +5.11u | not supported |
| Game total | 461 | +0.021 (+0.006 to +0.035) | +0.001 (-0.001 to +0.002) | +0.03 (-0.09 to +0.16) | 6-10-0, -4.21u | not supported |
| Assists | 463 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +0.99 (+0.88 to +1.11) | 295-331-0, +12.67u | not supported |
| Blocks | 301 | +0.003 (-0.010 to +0.015) | -0.001 (-0.002 to +0.000) | +0.68 (+0.42 to +0.97) | 1-4-0, -3.07u | not supported |
| Points | 463 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.91 (+0.78 to +1.05) | 363-394-0, -2.29u | not supported |
| Points + assists | 463 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +0.88 (+0.76 to +0.99) | 137-135-0, +6.16u | not supported |
| Points + rebounds | 463 | +0.007 (+0.003 to +0.011) | -0.001 (-0.001 to -0.000) | +0.94 (+0.83 to +1.04) | 226-228-0, +8.28u | supported |
| Points + rebounds + assists | 463 | +0.013 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +0.81 (+0.69 to +0.94) | 258-271-0, -1.52u | not supported |
| Rebounds | 463 | +0.008 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +1.05 (+0.94 to +1.15) | 336-364-0, +4.72u | supported |
| Rebounds + assists | 463 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +0.97 (+0.84 to +1.11) | 227-246-0, -14.12u | not supported |
| Steals | 399 | -0.002 (-0.009 to +0.006) | -0.001 (-0.002 to -0.000) | +0.40 (+0.22 to +0.57) | 6-3-0, +4.37u | supported |
| Threes made | 463 | +0.009 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.50 (+0.41 to +0.59) | 263-371-0, -10.92u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2219 bets, 1002-1217-0, -42.09u (ROI -0.02 (-0.07 to +0.03))
- Props, model: 2240 bets, 1110-1130-0, +46.33u (ROI +0.02 (-0.04 to +0.08))
- Game lines, price: 61 bets, 15-46-0, +4.58u (ROI +0.08 (-0.40 to +0.65))
- Game lines, model: 153 bets, 59-94-0, -12.00u (ROI -0.08 (-0.30 to +0.14))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
