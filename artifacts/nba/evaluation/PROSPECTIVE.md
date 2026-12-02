# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Wed, Dec 2, 2026, 5:07 PM EST. 296 of 296 tipped games graded through Dec 1; 28074 main-line and 58756 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 296 | +0.011 (+0.007 to +0.015) | -0.000 (-0.001 to +0.000) | +0.93 (+0.84 to +1.03) | 1391-1606-0, -62.41u | not supported |
| **All game lines** | 296 | +0.029 (+0.013 to +0.045) | +0.001 (+0.000 to +0.003) | +0.33 (+0.07 to +0.60) | 42-82-0, -13.68u | not supported |
| Moneyline | 296 | +0.035 (+0.015 to +0.056) | +0.002 (-0.000 to +0.004) | +0.66 (+0.23 to +1.10) | 25-69-0, -17.01u | not supported |
| Spread | 293 | +0.028 (+0.004 to +0.049) | +0.001 (-0.001 to +0.003) | -0.08 (-0.27 to +0.12) | 14-11-0, +2.50u | not supported |
| Game total | 294 | +0.025 (+0.007 to +0.044) | +0.001 (-0.000 to +0.003) | +0.06 (-0.12 to +0.24) | 3-2-0, +0.84u | not supported |
| Assists | 296 | +0.014 (+0.007 to +0.020) | -0.000 (-0.001 to +0.000) | +1.08 (+0.92 to +1.25) | 195-236-0, -10.18u | not supported |
| Blocks | 184 | +0.007 (-0.009 to +0.022) | -0.000 (-0.002 to +0.001) | +0.74 (+0.40 to +1.13) | 1-4-0, -3.07u | not supported |
| Points | 296 | +0.007 (+0.001 to +0.012) | -0.000 (-0.001 to +0.000) | +0.94 (+0.78 to +1.11) | 240-256-0, +2.58u | not supported |
| Points + assists | 296 | +0.010 (+0.004 to +0.017) | -0.000 (-0.001 to +0.000) | +0.97 (+0.83 to +1.11) | 80-86-0, -2.94u | not supported |
| Points + rebounds | 296 | +0.006 (+0.000 to +0.012) | -0.001 (-0.001 to -0.000) | +0.97 (+0.84 to +1.11) | 148-162-0, -5.95u | supported |
| Points + rebounds + assists | 296 | +0.013 (+0.006 to +0.020) | -0.000 (-0.001 to +0.000) | +0.92 (+0.77 to +1.07) | 164-194-0, -23.04u | not supported |
| Rebounds | 296 | +0.011 (+0.006 to +0.017) | -0.000 (-0.001 to +0.000) | +1.06 (+0.92 to +1.20) | 222-247-0, -7.32u | not supported |
| Rebounds + assists | 296 | +0.018 (+0.010 to +0.026) | -0.000 (-0.001 to +0.001) | +1.00 (+0.84 to +1.16) | 166-180-0, -9.29u | not supported |
| Steals | 241 | +0.001 (-0.008 to +0.011) | -0.001 (-0.002 to +0.000) | +0.41 (+0.15 to +0.69) | 5-3-0, +2.43u | not supported |
| Threes made | 296 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.000) | +0.54 (+0.43 to +0.66) | 170-238-0, -5.63u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1444 bets, 627-817-0, -81.76u (ROI -0.06 (-0.12 to +0.00))
- Props, model: 1553 bets, 764-789-0, +19.35u (ROI +0.01 (-0.05 to +0.07))
- Game lines, price: 35 bets, 8-27-0, -4.57u (ROI -0.13 (-0.66 to +0.47))
- Game lines, model: 89 bets, 34-55-0, -9.11u (ROI -0.10 (-0.38 to +0.18))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
