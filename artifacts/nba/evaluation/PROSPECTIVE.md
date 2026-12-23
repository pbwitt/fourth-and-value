# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Wed, Dec 23, 2026, 6:54 AM EST. 423 of 423 tipped games graded through Dec 22; 40534 main-line and 86052 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 423 | +0.010 (+0.007 to +0.013) | -0.000 (-0.001 to +0.000) | +0.90 (+0.81 to +0.98) | 1887-2160-0, -59.97u | not supported |
| **All game lines** | 423 | +0.023 (+0.010 to +0.035) | +0.001 (-0.000 to +0.002) | +0.26 (+0.06 to +0.46) | 66-127-0, -13.96u | not supported |
| Moneyline | 423 | +0.024 (+0.007 to +0.042) | +0.001 (-0.001 to +0.003) | +0.51 (+0.09 to +0.91) | 40-101-0, -13.07u | not supported |
| Spread | 419 | +0.021 (+0.002 to +0.040) | +0.000 (-0.001 to +0.002) | -0.06 (-0.22 to +0.10) | 20-16-0, +3.31u | not supported |
| Game total | 421 | +0.023 (+0.007 to +0.038) | +0.001 (-0.000 to +0.003) | +0.06 (-0.06 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 423 | +0.014 (+0.008 to +0.019) | -0.000 (-0.001 to +0.000) | +1.02 (+0.89 to +1.14) | 268-308-0, +4.41u | not supported |
| Blocks | 276 | +0.002 (-0.010 to +0.017) | -0.001 (-0.002 to +0.000) | +0.57 (+0.28 to +0.87) | 1-4-0, -3.07u | not supported |
| Points | 423 | +0.008 (+0.004 to +0.012) | -0.000 (-0.001 to +0.000) | +0.95 (+0.82 to +1.09) | 322-359-0, -12.01u | not supported |
| Points + assists | 423 | +0.011 (+0.007 to +0.016) | -0.000 (-0.001 to +0.000) | +0.93 (+0.80 to +1.04) | 118-123-0, -2.23u | not supported |
| Points + rebounds | 423 | +0.007 (+0.002 to +0.011) | -0.000 (-0.001 to -0.000) | +0.95 (+0.85 to +1.07) | 192-213-0, -11.19u | supported |
| Points + rebounds + assists | 423 | +0.013 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +0.85 (+0.71 to +0.97) | 226-252-0, -15.93u | not supported |
| Rebounds | 423 | +0.008 (+0.004 to +0.014) | -0.000 (-0.001 to +0.000) | +1.06 (+0.95 to +1.18) | 305-333-0, +1.89u | not supported |
| Rebounds + assists | 423 | +0.014 (+0.008 to +0.021) | -0.000 (-0.001 to +0.000) | +0.98 (+0.85 to +1.12) | 211-229-0, -13.09u | not supported |
| Steals | 362 | -0.001 (-0.009 to +0.007) | -0.001 (-0.002 to -0.000) | +0.40 (+0.22 to +0.61) | 6-3-0, +4.37u | supported |
| Threes made | 423 | +0.010 (+0.006 to +0.014) | +0.000 (-0.000 to +0.000) | +0.50 (+0.41 to +0.60) | 238-336-0, -13.11u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 2010 bets, 893-1117-0, -69.17u (ROI -0.03 (-0.08 to +0.01))
- Props, model: 2037 bets, 994-1043-0, +9.21u (ROI +0.00 (-0.05 to +0.06))
- Game lines, price: 55 bets, 13-42-0, -3.77u (ROI -0.07 (-0.50 to +0.44))
- Game lines, model: 138 bets, 53-85-0, -10.20u (ROI -0.07 (-0.30 to +0.17))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
