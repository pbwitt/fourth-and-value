# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Sun, Dec 20, 2026, 6:53 AM EST. 400 of 400 tipped games graded through Dec 19; 38343 main-line and 81361 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 400 | +0.010 (+0.006 to +0.013) | -0.000 (-0.001 to +0.000) | +0.91 (+0.83 to +1.00) | 1792-2041-0, -52.56u | not supported |
| **All game lines** | 400 | +0.024 (+0.010 to +0.037) | +0.001 (-0.000 to +0.002) | +0.24 (+0.05 to +0.44) | 63-117-0, -12.22u | not supported |
| Moneyline | 400 | +0.025 (+0.006 to +0.043) | +0.001 (-0.001 to +0.003) | +0.50 (+0.12 to +0.91) | 37-93-0, -13.33u | not supported |
| Spread | 397 | +0.023 (+0.004 to +0.040) | +0.001 (-0.001 to +0.002) | -0.09 (-0.26 to +0.07) | 20-14-0, +5.32u | not supported |
| Game total | 398 | +0.025 (+0.009 to +0.042) | +0.001 (-0.000 to +0.003) | +0.05 (-0.09 to +0.19) | 6-10-0, -4.21u | not supported |
| Assists | 400 | +0.014 (+0.009 to +0.020) | -0.000 (-0.001 to +0.000) | +1.03 (+0.90 to +1.16) | 251-292-0, -0.96u | not supported |
| Blocks | 262 | +0.003 (-0.011 to +0.016) | -0.001 (-0.002 to +0.000) | +0.57 (+0.28 to +0.89) | 1-4-0, -3.07u | not supported |
| Points | 400 | +0.007 (+0.003 to +0.011) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.10) | 306-338-0, -8.43u | not supported |
| Points + assists | 400 | +0.010 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.96 (+0.83 to +1.08) | 111-117-0, -3.16u | not supported |
| Points + rebounds | 400 | +0.006 (+0.002 to +0.011) | -0.001 (-0.001 to -0.000) | +0.97 (+0.86 to +1.08) | 186-199-0, -3.50u | supported |
| Points + rebounds + assists | 400 | +0.013 (+0.007 to +0.018) | -0.000 (-0.001 to +0.000) | +0.88 (+0.73 to +1.01) | 216-233-0, -6.80u | not supported |
| Rebounds | 400 | +0.009 (+0.004 to +0.014) | -0.000 (-0.001 to +0.000) | +1.04 (+0.91 to +1.15) | 284-315-0, -5.46u | not supported |
| Rebounds + assists | 400 | +0.015 (+0.009 to +0.022) | -0.000 (-0.001 to +0.000) | +1.00 (+0.87 to +1.13) | 207-219-0, -7.22u | not supported |
| Steals | 340 | -0.001 (-0.009 to +0.007) | -0.001 (-0.002 to -0.000) | +0.41 (+0.20 to +0.61) | 6-3-0, +4.37u | supported |
| Threes made | 400 | +0.009 (+0.005 to +0.014) | -0.000 (-0.000 to +0.000) | +0.53 (+0.44 to +0.62) | 224-321-0, -18.32u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1905 bets, 845-1060-0, -73.29u (ROI -0.04 (-0.09 to +0.01))
- Props, model: 1928 bets, 947-981-0, +20.73u (ROI +0.01 (-0.05 to +0.07))
- Game lines, price: 52 bets, 12-40-0, -4.32u (ROI -0.08 (-0.53 to +0.45))
- Game lines, model: 128 bets, 51-77-0, -7.91u (ROI -0.06 (-0.30 to +0.18))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
