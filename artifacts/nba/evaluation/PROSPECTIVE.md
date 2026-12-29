# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Tue, Dec 29, 2026, 6:54 AM EST. 467 of 467 tipped games graded through Dec 28; 44699 main-line and 94976 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 467 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to -0.000) | +0.87 (+0.80 to +0.95) | 2139-2371-0, +10.52u | supported |
| **All game lines** | 467 | +0.019 (+0.008 to +0.032) | +0.000 (-0.001 to +0.002) | +0.24 (+0.03 to +0.45) | 75-141-0, -6.47u | not supported |
| Moneyline | 467 | +0.021 (+0.004 to +0.039) | +0.000 (-0.001 to +0.002) | +0.47 (+0.13 to +0.81) | 45-113-0, -7.37u | not supported |
| Spread | 463 | +0.016 (-0.001 to +0.034) | -0.000 (-0.002 to +0.002) | -0.04 (-0.20 to +0.11) | 24-18-0, +5.11u | not supported |
| Game total | 465 | +0.020 (+0.007 to +0.036) | +0.001 (-0.001 to +0.002) | +0.04 (-0.07 to +0.16) | 6-10-0, -4.21u | not supported |
| Assists | 467 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +0.99 (+0.86 to +1.11) | 302-335-0, +17.40u | not supported |
| Blocks | 305 | +0.003 (-0.009 to +0.014) | -0.001 (-0.002 to +0.000) | +0.68 (+0.42 to +0.95) | 1-4-0, -3.07u | not supported |
| Points | 467 | +0.007 (+0.003 to +0.012) | -0.000 (-0.001 to +0.000) | +0.91 (+0.77 to +1.04) | 371-398-0, +2.65u | not supported |
| Points + assists | 467 | +0.012 (+0.007 to +0.016) | -0.000 (-0.001 to +0.000) | +0.88 (+0.76 to +0.99) | 137-136-0, +5.16u | not supported |
| Points + rebounds | 467 | +0.007 (+0.003 to +0.012) | -0.001 (-0.001 to -0.000) | +0.93 (+0.83 to +1.04) | 228-231-0, +7.33u | supported |
| Points + rebounds + assists | 467 | +0.012 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +0.81 (+0.68 to +0.94) | 259-271-0, -0.37u | not supported |
| Rebounds | 467 | +0.008 (+0.003 to +0.012) | -0.000 (-0.001 to -0.000) | +1.05 (+0.93 to +1.15) | 340-369-0, +3.78u | supported |
| Rebounds + assists | 467 | +0.014 (+0.008 to +0.020) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.09) | 230-247-0, -12.33u | not supported |
| Steals | 403 | -0.001 (-0.008 to +0.005) | -0.001 (-0.002 to -0.000) | +0.40 (+0.23 to +0.58) | 6-3-0, +4.37u | supported |
| Threes made | 467 | +0.009 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.50 (+0.41 to +0.58) | 265-377-0, -14.37u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2254 bets, 1021-1233-0, -36.18u (ROI -0.02 (-0.06 to +0.03))
- Props, model: 2256 bets, 1118-1138-0, +46.70u (ROI +0.02 (-0.03 to +0.07))
- Game lines, price: 61 bets, 15-46-0, +4.58u (ROI +0.08 (-0.43 to +0.67))
- Game lines, model: 155 bets, 60-95-0, -11.05u (ROI -0.07 (-0.30 to +0.15))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
