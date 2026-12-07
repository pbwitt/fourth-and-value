# NBA v1 shadow model: prospective grading

Model `nba-v1.0`, generated Mon, Dec 7, 2026, 6:51 AM EST. 321 of 321 tipped games graded through Dec 6; 30547 main-line and 64182 alternate-line forecasts.

Log loss is lower-is-better; negative differences favor the model or blend. Movement is in probability points toward the model's earlier lean (positive means the market came to the model). The card pool is every offer that would have passed the NHL card's price rule, before research review and card caps.

| Market | Games | Model − market | 10% blend − market | Market moved toward model | Card pool | Readiness |
|---|---|---|---|---|---|---|
| **All props** | 321 | +0.010 (+0.007 to +0.014) | -0.000 (-0.001 to +0.000) | +0.92 (+0.83 to +1.01) | 1468-1702-0, -74.26u | not supported |
| **All game lines** | 321 | +0.027 (+0.013 to +0.041) | +0.001 (-0.000 to +0.003) | +0.32 (+0.11 to +0.57) | 46-93-0, -17.77u | not supported |
| Moneyline | 321 | +0.031 (+0.012 to +0.051) | +0.002 (-0.000 to +0.004) | +0.65 (+0.21 to +1.09) | 28-76-0, -18.06u | not supported |
| Spread | 318 | +0.026 (+0.006 to +0.047) | +0.001 (-0.001 to +0.003) | -0.09 (-0.29 to +0.09) | 15-12-0, +2.45u | not supported |
| Game total | 319 | +0.023 (+0.006 to +0.042) | +0.001 (-0.000 to +0.003) | +0.04 (-0.12 to +0.20) | 3-5-0, -2.16u | not supported |
| Assists | 321 | +0.012 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +1.09 (+0.94 to +1.24) | 214-244-0, +2.84u | not supported |
| Blocks | 201 | +0.006 (-0.008 to +0.021) | -0.000 (-0.002 to +0.001) | +0.61 (+0.28 to +0.98) | 1-4-0, -3.07u | not supported |
| Points | 321 | +0.008 (+0.003 to +0.013) | -0.000 (-0.001 to +0.000) | +0.95 (+0.80 to +1.10) | 252-274-0, -2.21u | not supported |
| Points + assists | 321 | +0.010 (+0.005 to +0.016) | -0.000 (-0.001 to +0.000) | +0.97 (+0.83 to +1.11) | 84-95-0, -8.08u | not supported |
| Points + rebounds | 321 | +0.006 (+0.001 to +0.012) | -0.001 (-0.001 to -0.000) | +0.98 (+0.87 to +1.11) | 151-173-0, -13.90u | supported |
| Points + rebounds + assists | 321 | +0.013 (+0.006 to +0.019) | -0.000 (-0.001 to +0.000) | +0.91 (+0.75 to +1.06) | 171-200-0, -21.58u | not supported |
| Rebounds | 321 | +0.012 (+0.006 to +0.017) | -0.000 (-0.001 to +0.000) | +1.02 (+0.88 to +1.16) | 235-262-0, -9.29u | not supported |
| Rebounds + assists | 321 | +0.016 (+0.008 to +0.025) | -0.000 (-0.001 to +0.001) | +1.00 (+0.84 to +1.15) | 173-191-0, -13.73u | not supported |
| Steals | 265 | -0.000 (-0.009 to +0.009) | -0.001 (-0.002 to -0.000) | +0.43 (+0.19 to +0.67) | 5-3-0, +2.43u | supported |
| Threes made | 321 | +0.011 (+0.006 to +0.016) | +0.000 (-0.000 to +0.001) | +0.53 (+0.42 to +0.64) | 182-256-0, -7.68u | not supported |

**Card pool by source.** *Price*: one book is far enough off the other books that the consensus alone clears the floor (no model needed). *Model*: the value rests on the model disagreeing with the market.

- Props, price: 1534 bets, 660-874-0, -101.06u (ROI -0.07 (-0.12 to -0.01))
- Props, model: 1636 bets, 808-828-0, +26.80u (ROI +0.02 (-0.04 to +0.08))
- Game lines, price: 40 bets, 8-32-0, -9.56u (ROI -0.24 (-0.74 to +0.28))
- Game lines, model: 99 bets, 38-61-0, -8.21u (ROI -0.08 (-0.35 to +0.17))

Proposed, not automatic: at least 150 graded games, the 10% blend beating the market on log loss with the whole 95% interval below zero, and the market moving toward the model with the whole interval above zero.

Caveats: snapshots are taken at 6:45 AM and 5 PM ET, hours before tipoff, so movement is a proxy for closing-line value, not CLV. The in-sample best blend weight in the JSON is chosen on the same games it scores and is optimistic. Card-pool results are flat one-unit bets at the offered price; a few weeks of them say little about edge.
