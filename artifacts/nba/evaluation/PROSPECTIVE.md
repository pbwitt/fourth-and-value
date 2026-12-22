# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Tue, Dec 22, 2026, 6:54 AM EST. 420 of 420 tipped games graded through Dec 21; 40230 main-line and 85406 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 420 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.90 (+0.83 to +0.99) | 1881-2144-0, -51.52u | not supported |
| **All game lines** | 420 | +0.022 (+0.010 to +0.035) | +0.001 (-0.000 to +0.002) | +0.23 (+0.01 to +0.43) | 66-127-0, -13.96u | not supported |
| Moneyline | 420 | +0.023 (+0.006 to +0.042) | +0.001 (-0.001 to +0.003) | +0.47 (+0.08 to +0.82) | 40-101-0, -13.07u | not supported |
| Spread | 416 | +0.020 (+0.000 to +0.038) | +0.000 (-0.001 to +0.002) | -0.06 (-0.23 to +0.11) | 20-16-0, +3.31u | not supported |
| Game total | 418 | +0.024 (+0.008 to +0.039) | +0.001 (-0.000 to +0.003) | +0.06 (-0.07 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 420 | +0.013 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +1.02 (+0.88 to +1.14) | 266-305-0, +4.83u | not supported |
| Blocks | 273 | +0.002 (-0.010 to +0.016) | -0.001 (-0.002 to +0.000) | +0.58 (+0.29 to +0.87) | 1-4-0, -3.07u | not supported |
| Points | 420 | +0.008 (+0.004 to +0.013) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.10) | 321-356-0, -10.06u | not supported |
| Points + assists | 420 | +0.011 (+0.007 to +0.017) | -0.000 (-0.001 to +0.000) | +0.93 (+0.81 to +1.05) | 117-123-0, -3.15u | not supported |
| Points + rebounds | 420 | +0.007 (+0.002 to +0.011) | -0.000 (-0.001 to -0.000) | +0.96 (+0.86 to +1.07) | 192-213-0, -11.19u | supported |
| Points + rebounds + assists | 420 | +0.013 (+0.007 to +0.019) | -0.000 (-0.001 to +0.000) | +0.86 (+0.73 to +1.00) | 226-250-0, -13.93u | not supported |
| Rebounds | 420 | +0.009 (+0.004 to +0.013) | -0.000 (-0.001 to +0.000) | +1.05 (+0.94 to +1.16) | 304-330-0, +3.94u | not supported |
| Rebounds + assists | 420 | +0.014 (+0.008 to +0.021) | -0.000 (-0.001 to +0.000) | +1.00 (+0.87 to +1.13) | 211-228-0, -12.09u | not supported |
| Steals | 359 | -0.001 (-0.008 to +0.007) | -0.001 (-0.002 to -0.000) | +0.40 (+0.22 to +0.60) | 6-3-0, +4.37u | supported |
| Threes made | 420 | +0.010 (+0.006 to +0.014) | +0.000 (-0.000 to +0.000) | +0.51 (+0.42 to +0.60) | 237-332-0, -11.16u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1998 bets, 890-1108-0, -63.65u (ROI -0.03 (-0.08 to +0.02))
- Props, model: 2027 bets, 991-1036-0, +12.14u (ROI +0.01 (-0.05 to +0.06))
- Game lines, price: 55 bets, 13-42-0, -3.77u (ROI -0.07 (-0.52 to +0.41))
- Game lines, model: 138 bets, 53-85-0, -10.20u (ROI -0.07 (-0.30 to +0.15))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
