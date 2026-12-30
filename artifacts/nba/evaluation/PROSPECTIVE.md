# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Wed, Dec 30, 2026, 6:54 AM EST. 476 of 476 tipped games graded through Dec 29; 45602 main-line and 96842 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 476 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.87 (+0.80 to +0.95) | 2165-2416-0, -3.16u | not supported |
| **All game lines** | 476 | +0.020 (+0.008 to +0.033) | +0.001 (-0.001 to +0.002) | +0.23 (+0.03 to +0.43) | 76-145-0, -9.37u | not supported |
| Moneyline | 476 | +0.021 (+0.005 to +0.038) | +0.001 (-0.001 to +0.002) | +0.45 (+0.07 to +0.79) | 46-116-0, -9.27u | not supported |
| Spread | 472 | +0.017 (-0.001 to +0.035) | +0.000 (-0.002 to +0.002) | -0.04 (-0.20 to +0.10) | 24-19-0, +4.11u | not supported |
| Game total | 474 | +0.022 (+0.008 to +0.036) | +0.001 (-0.000 to +0.002) | +0.04 (-0.08 to +0.17) | 6-10-0, -4.21u | not supported |
| Assists | 476 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +0.98 (+0.85 to +1.11) | 307-340-0, +19.27u | not supported |
| Blocks | 314 | +0.003 (-0.010 to +0.014) | -0.001 (-0.002 to +0.000) | +0.68 (+0.41 to +0.96) | 1-4-0, -3.07u | not supported |
| Points | 476 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.91 (+0.77 to +1.06) | 375-407-0, -1.88u | not supported |
| Points + assists | 476 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +0.88 (+0.76 to +0.98) | 139-141-0, +2.25u | not supported |
| Points + rebounds | 476 | +0.007 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +0.93 (+0.83 to +1.03) | 230-235-0, +5.25u | supported |
| Points + rebounds + assists | 476 | +0.013 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +0.80 (+0.68 to +0.93) | 261-282-0, -9.25u | not supported |
| Rebounds | 476 | +0.008 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +1.04 (+0.93 to +1.15) | 346-373-0, +6.73u | supported |
| Rebounds + assists | 476 | +0.014 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +0.95 (+0.83 to +1.08) | 233-250-0, -12.10u | not supported |
| Steals | 411 | -0.001 (-0.007 to +0.006) | -0.001 (-0.002 to -0.000) | +0.40 (+0.22 to +0.58) | 6-3-0, +4.37u | supported |
| Threes made | 476 | +0.010 (+0.006 to +0.014) | +0.000 (-0.000 to +0.000) | +0.50 (+0.41 to +0.58) | 267-381-0, -14.72u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2293 bets, 1039-1254-0, -34.36u (ROI -0.01 (-0.06 to +0.03))
- Props, model: 2288 bets, 1126-1162-0, +31.20u (ROI +0.01 (-0.04 to +0.07))
- Game lines, price: 63 bets, 15-48-0, +2.58u (ROI +0.04 (-0.46 to +0.54))
- Game lines, model: 158 bets, 61-97-0, -11.95u (ROI -0.08 (-0.29 to +0.14))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
