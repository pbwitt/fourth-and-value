# NFL spread shadow, 2026

Version `nfl-spread-shadow-1`. Generated Wed, Dec 30, 2026, 7:22 AM EST.

A logged-only adjustment to passing and receiving prop projections for the team spread. It never changes published projections, probabilities or picks. See `config/nfl_spread_shadow.json`.

Log loss uses raw (uncalibrated) probabilities at the consensus line with pushes excluded; lower is better. Weeks before 8 trained the coefficients and are shown for reference only.

| Week | Sample | Props | Current | Shadow | Shadow − current | Market | Side hit (current → shadow) |
|---|---|---:|---:|---:|---:|---:|---|
| 5 | in-sample | 237 | 0.7725 | 0.7740 | +0.0015 | 0.6852 | 49.8% → 48.5% |
| 6 | in-sample | 212 | 0.7241 | 0.7242 | +0.0002 | 0.6958 | 52.8% → 56.1% |
| 7 | in-sample | 231 | 0.8136 | 0.8008 | -0.0128 | 0.6893 | 42.9% → 44.6% |
| 8 | prospective | 172 | 0.7443 | 0.7491 | +0.0048 | 0.6907 | 50.0% → 53.5% |
| 9 | prospective | 205 | 0.7365 | 0.7505 | +0.0139 | 0.6922 | 44.9% → 46.8% |
| 10 | prospective | 232 | 0.7290 | 0.7309 | +0.0019 | 0.6915 | 46.6% → 48.3% |
| 11 | prospective | 257 | 0.7195 | 0.7343 | +0.0148 | 0.6945 | 50.2% → 49.4% |
| 12 | prospective | 273 | 0.7777 | 0.7845 | +0.0068 | 0.6827 | 47.6% → 44.0% |
| 13 | prospective | 301 | 0.7165 | 0.7235 | +0.0069 | 0.6935 | 50.2% → 53.8% |
| 14 | prospective | 296 | 0.6893 | 0.6797 | -0.0097 | 0.6826 | 57.4% → 56.8% |
| 15 | prospective | 314 | 0.6876 | 0.6744 | -0.0132 | 0.6851 | 57.3% → 58.3% |
| 16 | prospective | 340 | 0.6997 | 0.6991 | -0.0006 | 0.6790 | 53.5% → 55.6% |

**Prospective total:** 2390 props, log loss 0.7192 current vs 0.7211 shadow (+0.0020).
