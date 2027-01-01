# Daily candidate research

The current reader-facing description is `/research/daily-process.html`, linked
from Research and Today's Picks. `scripts/build_daily_process.py` generates its
schedule and policy fields. After changing a workflow or selection policy,
review `scripts/research/daily_process.html`, regenerate the page, and run
`python scripts/build_daily_process.py --check`. PR checks detect drift.

## Time zone

All analysis and reader-facing times use U.S. Eastern Time (`America/New_York`),
including snapshot, quote, game, source and review times. Convert the date as well
as the clock; label specific times EST or EDT as applicable, and recurring
schedules ET. Never publish UTC clocks or raw ISO timestamps in prose. Original
machine-readable timestamps and immutable evidence remain intact; freshness,
ordering, cutoffs and budget windows keep their existing semantics. Discovery
and review prompts share the presentation rule in `scripts/display_time.py`.

## Flow and contracts

1. Sport refreshes publish statistics, forecasts and exact sportsbook offers.
2. Independent discovery receives games/market types, without model ranks or
   probabilities. It searches current reporting and returns research directions.
3. Directions must match real current offers by exact game, player, market and
   side; the actual offer supplies its line, book, price and timestamp. Models
   can supply contrary evidence at the subsequent review stage.
   `docs/briefing/discovery.json` keeps every matched offer, at every line and book.
4. `docs/assets/briefing-picks.js` owns the quantitative screen in the browser and
   Node adapter. Union both discovery routes. Prefer the best book for an
   identical outcome, line and settlement. No four-candidate or one-game quota.
   Since October 19, 2026 (`researchLeads`), a discovery lead is one bet: its
   market's main line, the line the most books post (the larger of the books
   among matched offers and the feed's own count: NFL `book_count`, MLB/NHL
   `other_books` + 1; ties go to the price nearest even), and at least two books
   must post it, the blend's two-book rule. Lone alternate lines are dropped, as
   are `settlement_verified: false` quotes when a verified book posts that line.
   Leads on both sides of one game/player/market cancel and neither enters the
   pool or review queue (two outlets' opposite spread picks, for example). Coverage
   reports "research market withheld (leads on both sides)" and "research lead
   withheld (no line two books post)". Before this, every matching line and both
   sides entered, and discovery's review priority let alternate rungs crowd out
   model candidates (October 13: 21 of 67 NHL discovery rows reviewed, 0 of 86
   model; October 18: 20 of 20 NFL discovery rows, 4 of 15 model). A research
   lead opposing a model candidate is resolved by the next rule.
   Then each sport's pool keeps one offer per market (`leadKey`: game, player,
   market): never both sides, never several lines or settlement terms of one bet.
   The highest-ranked offer stays; coverage reports the rest as "withheld as
   another side or line of a listed market". Leans skip markets already listed.
   Replaying October 2-19 with the same feeds, every card is unchanged; the pool
   shrinks (October 19: 13 to 6 rows; October 13: 115 to 57).
5. Source collection, targeted retrieval and review batches rotate across sports.
   Independent discovery ideas are researched early so a large model pool cannot
   consume the allowance before those ideas are assessed. Within each priority
   group the highest blended-EV score (`score`) is reviewed first and kickoff
   only breaks ties, so the batch limit cannot skip a strong late game for a
   weaker early one. The lower-reliability tier still follows.
   Targeted verification (`scripts/research_verify.py`) runs just before a
   batch is reviewed, for the first `verification_candidates` (6) in queue
   order, at most `verification_per_batch` (2) per batch so each sport's
   leaders are covered. Each is one isolated web search about that exact bet,
   contrary evidence first (injury/practice status of player, teammates and
   opponents, role and lineup changes, weather, published analyst picks and
   projections). It returns at most three links that the search itself found;
   `evidence.targeted` fetches each trusted, dated page and the review must
   quote that text. The model's notes and other outlets' picks are never
   evidence. One search is reserved like discovery (131,072 search-context
   tokens, request bytes twice, output ceiling 4,000, $0.01) and settled on the
   shared daily ledger; a candidate searched earlier that day reuses its saved
   links instead of paying again. Discovery's single search now starts with
   published expert picks and best bets; each lead records `lead_type`,
   `outlet` and `published_line` so outlets can be graded later.
   Consider/wait/pass assessments precede reliability and numerical ordering.
   Changed evidence gets rechecked; unchanged price, forecast and evidence can
   reuse a review for three hours with the original timestamp preserved.
6. Publish a focused daily card of **up to 10 reviewed ideas**, aiming for a
   manageable five to ten when supported, with no required minimum. Only current
   consider assessments no older than three hours, or explicit analyst
   selections, qualify. From December 14, 2026 (`morning-edition-8`,
   `afternoon-edition-4`) a review stays current when a later
   refresh quotes the same bet (book, line, side, game) at the same price from the same
   model version, with the model, push and market probabilities each within one
   percentage point of the reviewed ones (`sameOffer`, `REVIEW_DRIFT` in
   `docs/assets/briefing-picks.js`; `review_match` is `exact` or `same_offer`). Only
   the quote and forecast times differ; any other change needs a new review. Explicit analyst selections take priority. Wait/pass/unreviewed and changed-price reviews never fill
   empty slots. Consolidate alternate thresholds for the same subject/market, never
   both sides (`ideaKey` has no side), and take at most one prop per player in a
   game (which also covers equivalent outcomes such as a 0.5 hit and a 0.5 total
   base, or an NHL point and assist), preserving original forecasts.
   The research pool remains separate in a collapsed section, initially showing
   20 additional offers with a Show all control. It retains one eligible offer per
   market, including additional consider decisions beyond the card limit, for audit,
   and never the opposite side of a card pick.
   From policy `morning-edition-6` (after the October 20, 2026 morning edition) the
   card holds at most two bets per game; that edition carried four overs on two Tampa Bay–Vegas
   defensemen (points and assists for each), which were two correlated positions,
   not four ideas. There is no per-game or per-sport quota (no minimum). Remaining
   shared game exposure is labeled on the card; the limits are a reader workflow
   choice, not a validated betting policy.
   From policy `morning-edition-7` (from the November 2, 2026 morning edition) NBA
   player props are a fourth sport; see "NBA on the card" below.

Existing sport routes and JSON contracts remain supported. Additive feeds are
`/briefing/discovery.json` and `/nfl/data/quotes.json`; `/briefing/reviews.json`
retains schema version 1 with additive budget, audit and coverage metadata.
NFL moneylines/spreads/totals in the quote feed have no invented win probability.
Available fresh NFL game quantity forecasts are separate review context. The
existing authorized game-odds fetch now requests h2h alongside spreads/totals;
this uses one additional market credit per requested region, no subscription
upgrade. Raw responses retain source quote times and separate ingestion time.

The table still shows the offered book's actual threshold and price, timestamp,
model and market comparison, sourced assessment and Bet Tracker. Research-only
rows without an eligible model say Not established and cannot create a tracker
model probability/edge. Original forecasts remain archived and may be supplied
as explicitly unqualified diagnostic context. Numerical estimates are never
invented or adjusted by the language model. Market Watch and daily-article
selection/writing remain separate. MLB no longer has automatic early editorial
refreshes; article writing follows the coordinated 7:05 a.m. sports feeds,
with an 8:30 a.m. delivery target.

## Quantitative policy and ranking

### Prediction-market observations

The separate `/prediction-markets/` board observes Kalshi NFL game contracts
through public GET endpoints. Operator refreshes fetch series fees, contract
metadata, event fee overrides and order books before publishing a dated snapshot;
there is no scheduled start or promised publication time in this initial release.
Public observations older than 15 minutes are historical. Private paper execution
requires quotes, snapshots and fees no older than 30 seconds, a verified future
game start and matching contract rules. Market close is not kickoff. Paper-only
limits are $10/order, $100 gross purchases per Eastern day, $25 open cost/event
and $100 total open cost; these do not authorize real spending or consume the
research allowance. See `PREDICTION_MARKETS.md` for simulation and fee limitations.

These contracts do not enter the shared Top Picks selector or Market Watch.
Exact sportsbook comparisons require independently verified matching settlement
rules; NFL ties paying 50 cents are not automatically equivalent to pushes.

### Arbitrage scans

From October 22, 2026, each NFL, NBA, NHL and MLB refresh scans its saved quotes
with `scripts/arbitrage/scan.cjs` after saving them and before publishing, so
results go out with that refresh. The scan makes no requests. Editors' Scan now
presses on `/arbitrage/` go through the `live-odds` function and share its credit
reserve and 60-second reuse. Arbitrage pairs do not enter the shared Top Picks
selector or Market Watch, and the one-time history replay is a paper exercise,
not evidence for any pick policy. See `ARBITRAGE.md`.
Missing forecasts remain unknown. The private paper ledger is not Bet Tracker
and cannot establish live returns; historical research keeps its original policy.

NFL props require outcome calibration, a known push probability, fresh quotes,
and at least 3% EV under the smaller of raw and calibrated probabilities where
both exist. This is a sensitivity heuristic, not a confidence interval. Matching
calibration extrapolation and possible partial-game workload distortion are
withheld from model ranking. Missing raw provenance lowers reliability; apparent
returns above 30% are placed in a lower-priority research tier. These thresholds
are operating rules, not a profitable subset learned from historical returns.

MLB keeps applicable predictive validation, supported lines, fresh inputs, two
paired books and best same-line price. Its 3% EV hurdle remains; the additional
3-percentage-point gap hurdle is removed. Apparent EV over 30% remains research
only. NHL retains its coherent scoring/opportunity forecasts, verified settlement,
2% EV and adverse-scenario minimum-price rule. NHL ranking still uses worst-case
fixed-fraction log growth; the fraction is not stake advice.

**Market blend (since October 5, 2026; confidence tiers from edition policy
`morning-edition-3`; weights by sport and the market-agreement rule from
`morning-edition-5`).** After each sport's screen above, every model candidate is
blended with the market: `f = sigmoid(w * logit(model) + (1 - w) * logit(market))`,
where `market` is the median no-vig probability at the exact line (NFL consensus may
include the offered book; MLB/NHL use other books). `w` is `BLEND.weights` in
`docs/assets/briefing-picks.js`: 0.10 for NHL, NFL props and MLB h2h/spreads/totals,
0.25 for MLB player props (every sport used 0.25 from `morning-edition-2` through
`morning-edition-4`). The October 14, 2026 fit on graded recap lines put the best
weight near zero for NHL (5,112 lines, 86 games; 90% game-bootstrap range 0-0.21,
0-0.11 on 10-point disagreements) and NFL props (567 lines, weeks 3-5; 0-0.18); MLB
props favored the model over only six games. The candidate's model probability must
be at least the market's (`model_below_market` otherwise, withheld and never a lean):
a better price alone is Market Watch's signal. At least two books must post
that line, counting the offered book: NFL `book_count >= 2`, MLB/NHL
`other_books >= 1`, so an MLB/NHL consensus can rest on a single other book. NHL pools
only books with a settlement profile in `config/nhl_settlement.json`: DraftKings and
FanDuel player-prop rules were read; BetMGM, Caesars, BetRivers, BetOnline and Bovada
player props are marked `assumed` (owner decision, October 6, 2026) and carry
`settlement_basis: assumed_standard` until their published rules are checked. A
candidate needs `(1 - push) * (f * decimal - 1) >= 1%` at its own price. At 3% or
more it is labeled high confidence, from 1% to 3% moderate confidence; high ranks
before moderate on the card. The label describes the size of the blended EV, not a
win probability, and research never changes it. Above 30% a candidate drops to the
research tier. NFL uses the smaller of raw and calibrated model probability, and
withholds a calibrated 50% (the curve's flat centre, no information). The 1% and
3% bars are starting values from `docs/model-improvement-plan.md`; the weights are
refit as recaps accumulate (Step 2c there). Pinnacle no-vig prices are recorded each
morning by `scripts/pinnacle_snapshot.py` for that refit; they do not enter
`market` or any pick. From October 24, 2026, `docs/briefing/pinnacle.json` carries
Pinnacle's no-vig chance for our feed lines, shown beside morning picks as a sharp
reference only (a line reads as not posted only when Pinnacle was asked for that game).

NHL and NBA game lines are the exception from January 1, 2027 (`morning-edition-9`,
`afternoon-edition-5`, `pinnacleBlend` in `docs/assets/briefing-picks.js`). Just before
candidates are selected, `scripts/game_lines.py` buys Pinnacle's game lines (3 credits per
sport with current prices, at most 12) and writes `docs/briefing/game-lines.json`. Pinnacle's
no-vig chance at the exact line is both `market` and `final` (`blend_weight` 0), the offered
price must clear the same 1% and 3% bars against it, anything above 10% is excluded as a
probable price error, and the model must give the side at
least that chance. A missing, other-line or over-90-minute Pinnacle price excludes the
offer. The NHL board's own 2% and adverse-scenario screens still apply first. The same file
feeds the Today's totals table: one row per game for NFL, NBA, NHL and MLB, never a pick by
itself. NFL totals have a projection but no validated win probability, so none is shown.

The best
positive offer below 1% per sport is shown as a lean (not a pick, not tracked).
Tickets record `market_prob`, `final_prob`, `blend_weight`, `expected_value` (at
the price taken) and `decision_at` beside `model_prob`
(`supabase/bet_blend_fields.sql`); the tier follows from `expected_value`.
`morning-edition-2` (October 5-6) used a single 3% bar and required two books
besides the offered one for MLB/NHL, which left the October 6 card empty. Earlier
editions keep their policy and are not regraded as evidence for a later one.

The NBA, NHL and MLB Player Props and Game Lines boards default to a Best value sort
that applies this same blend (`boardOrder` in `docs/assets/briefing-picks.js`) as an
ordering only: qualifying offers by blended EV, then the research tier above 30%, then
offers below the 1% floor, then offers it cannot score (no model, one book, model below
market) in game order. The card's freshness, forecast-health, review and exposure rules
do not apply, and nothing enters Today's Picks. NHL scores only forecasts the board
shows (model data under 36 hours old) at books with known settlement rules. NBA uses
0.10 for every market, the rule `scripts/nba/grade_shadow.py` scores; these boards still blend with the
US median, so NBA and NHL game lines there can rank differently from the card's Pinnacle rule.

A current consider assessment ranks before pending/wait/pass across all sports,
so a reviewed MLB/NHL offer appears before unreviewed NFL rows in the initial table.
The research pool retains each sport's numerical order. The main ten-idea card
sorts across sports by explicit analyst selection, forecast reliability, then
high- before moderate-confidence picks, then expected log growth at a fixed 0.0025
fraction, computed from the blended
probability for every sport (unconditional, refunds contribute zero).
This common scale prevents feed order or incomparable source ranks from filling
the card with one sport. It is an operational ordering heuristic, not a stake
recommendation, confidence score or validated cross-sport performance claim.
Missing independent forecasts receive no numerical score and rank after eligible
models, unless explicitly selected by an analyst. Each sport's best eligible bet is
taken first, then the rest in order, with at most four per sport, two per sport
and market, two per game and one per player in a game (policy `morning-edition-6`;
earlier editions had no game or player cap); a sport appears only when one of its
bets qualifies. Later review batches
prioritize previously reviewed offers needing new context/price assessment.
Two bets in the same game remain possible and are not assumed independent.
The fixed model/market blend above is the only weighting; no qualitative weight is added.

All displayed comparison probabilities condition on no push. NFL already emits
that quantity; MLB/NHL win mass is divided by one minus push mass. Missing push
mass stays unknown. NHL/MLB other-book references exclude the offered book; the
inherited NFL prop consensus can include it and is labeled accordingly. A market
median threshold is not a mean forecast. `EV = p_win * decimal_odds + p_push - 1`;
fair decimal odds are `(1 - p_push) / p_win`. No model means no model EV claim.

### NBA on the card (policy `morning-edition-7`, from November 2, 2026)

The owner added NBA player props before the proposed 150-game bar in
`NBA_LAUNCH_PLAN.md`. Through October 31, 2026 the shadow grade
(`artifacts/nba/evaluation/PROSPECTIVE.md`) covered 88 games: the model alone trailed
the market in every market; the 10% blend beat the market on props by about 0.001 log
loss (95% interval just below zero), and the market moved toward the model's lean.
Game lines did not, so they stay out.

- **Feed:** `/nba/data/latest.json` from `nba-daily.yml`, started by Supabase at
  6:45 a.m. (before the 7:05 morning pipeline) and 5 p.m. `collect()` requires
  `status` `ready`, no `model_error`, and `last_success_at`, `model_predicted_at` and
  each `quoted_at` within 150 minutes (`NBA_EXPIRY`; two hours before December 14,
  2026, which expired the 6:45 a.m. prices before the 8:35 start published). A
  recovery start refreshes NBA once its prices are over an hour old (above).
- **Rows:** player props only (not `h2h`, `spreads`, `totals`), the feed's
  `model_version`, no `model_unsupported_reason`, not listed out, `model_probability`
  strictly between 0 and 1 and `model_ev_pct` above 0. Fields follow MLB
  (`model_probability`, `model_push_probability`, `other_book_probability`,
  `other_books`); the blend weight is 0.10 and the card caps apply unchanged (at most
  four NBA picks).
- **Research:** `config/analyst_review.json` lists NBA, so it gets its own board and
  round-robin turn within the same daily allowance. NBA boards add
  `analyst_review.NBA_INSTRUCTIONS` (minutes, status, rest, usage, blowout risk; an
  unresolved player status is a blocker); other sports' requests are unchanged and the
  prompt version stays `sports-research-8`. Evidence uses the ESPN and CBS NBA RSS
  feeds, the `nba.com/news/` index and CBS's live NBA injury table. Independent discovery
  does not search NBA yet.
- **Edition health:** `morning_card.OPTIONAL_SPORTS` is `('NBA',)`. A stale NBA feed or
  unreviewed NBA candidates become `research.notes`, never an incomplete edition, so NBA
  cannot trigger a paid recovery run.
- **Not yet done:** NBA in independent discovery, and an NBA refresh before the 4:30 p.m.
  afternoon edition (moving the Supabase 5 p.m. slot is an owner action).

## Evidence and analyst review

The source policy admits league/team reporting, ESPN and CBS. Independent search
also admits Action Network, Covers and VSiN as leads; professional recommendations
are labeled opinion and never establish an edge by themselves. Results must be
retrieved as actual dated articles before they can support published findings.
Allowed HTTPS hosts, redirect limits, response-size limits, full player/team
matching, publication/update/retrieval order and source-excerpt validation remain.
No access restriction is bypassed. Article excerpts and HTML are untrusted data.

Articles must be published within seven days and published/updated within 72
hours, before retrieval/review. Direct MLB/NHL injury tables have unknown original
publication time and retain `published_at: null`; they are live-only snapshots,
usable for 90 minutes. Full matched injury rows stay archived and expandable;
request excerpts may contain a labeled subset. Absence never proves health.
NFL injury-table parsing preserves actual rows instead of JSON-LD legends.
NHL rows carry projected starting goalies in `goalie_assumption`: each team's start
chances from recency-weighted official box-score starts (last night's starter discounted
on a back-to-back) and a save rate shrunk toward league average, computed only from box
scores available at decision time (`scripts/nhl/v2/goalies.py`). They are labeled
"Projected, not confirmed", are context for review only and change no forecast, price or
eligibility. The snapshot keeps them, with their as-of time, in `goalie_projections`.

Free source collection remains bounded (16 articles, up to eight NFL team indexes,
and direct injury tables); targeted search leads allow up to 24 additional
retrievals. Batch prompts select compact excerpts; they do not claim every fact
in an archived table was read. Search coverage counts games submitted, not games
exhaustively researched. Missing, blocked, stale and mismatched sources remain
explicit. Positive/adverse source statuses require verified excerpts. Numeric
confidence, unsupported fields and fabricated excerpts are rejected locally.
Since October 13, 2026 (`astra.parse_reviews`), each candidate's review is checked
separately: a review that breaks a rule is dropped and its candidate gets
`review_rejected` (reason naming the field and limit, such as
`assessment.model_case: 371 characters; allowed 1-350`, request ID and time), and
the job log prints a warning. The batch's other reviews stand, and its status is
`completed_with_rejections`. A reply that is unreadable or does not return every
candidate exactly once is still rejected whole, as is a batch whose every review
fails; those batches are `review_unavailable`, and `batch_failures` on the sport
board keeps the error and detail. Cards report `rejected_count` per sport;
dropped reviews alone do not make an edition `research_incomplete`.
The certainty check excuses only negated cautions: "not guaranteed" and "not a
guaranteed" (as in "the listed date is not a guaranteed return"); any affirmative
"guaranteed", "lock" or "sure bet" still fails. Because reviewers echoed NHL's
supplied "Team rates ±10%" into prose even when told not to, the reviewer packet
states that sensitivity assumption as "scaled up and down by a tenth"; `win_min`
and `win_max`, the archived board and the public pages keep the original values.
All bets should be reviewed before deciding. Missing news alone is not a veto.

## Schedule, budget and failures

`Morning Picks Edition` is scheduled for **07:05 America/New_York**, with recovery
starts at **07:35, 08:05 and 08:35**. A gate reads current main before any sport
pull: a completed same-day morning edition skips all three feeds and paid research, then
verifies delivery. A missing or incomplete edition calls NFL, MLB and NHL reusable
workflows, waits for all three, then calls research. A recovery start reuses an NFL
refresh at most 45 minutes old instead of paying for it again (its result travels as
`reused_fresh`); NHL and MLB refresh on every start. From December 14, 2026 the gate
also calls `nba-daily.yml` (`force_refresh`) once the published NBA refresh is more
than 60 minutes old (`NBA_REUSE`), normally from the 8:05 start, so the last start
does not publish with the 6:45 a.m. NBA prices; a reused NBA refresh travels as
`reused_fresh`, and NBA results are notes, never issues (`OPTIONAL_SPORTS`). A separate short handoff
dispatches editorial with scheduled recovery semantics; writing does not block
Top Picks research or its recovery starts. Explicit test editions skip the
automatic editorial handoff.
Parent job results travel with the card. A failed sport or expired feed marks
the run incomplete; completed assessments from healthy boards remain visible.
NHL/MLB afternoon refreshes start at **16:30 Eastern** through `Afternoon Market
Refresh`, dispatched by the Supabase timer in `supabase/afternoon_scheduler.sql`.
Its 16:45 GitHub schedule is only a backup: the gate (`scripts/afternoon_gate.py`)
skips a sport already published since 16:00 and starts nothing after midnight.
Existing NFL game-day updates remain. Neither later updates nor editorial publication trigger paid research.
There is no hourly MLB refresh. The article watchdog uses scheduled recovery
eligibility, not the manual full-refresh path. Automatic articles require
post-7:05 model checks within 90 minutes and remain subject to per-story data
and source validation. Editorial targets 08:30 ET and closes automatic writing
at noon; hourly maintenance and approved-post publication continue. NBA
integration into the coordinated sports refresh remains future work.

### Books requested for player props

`PROP_BOOKS` in `scripts/odds_budget.py` names ten books for every NHL, NBA, NFL and MLB prop
request (owner's decision, January 1, 2027). Ten named books bill as one region, so the cost
is unchanged; an eleventh doubles it. Bally Bet and theScore Bet replaced BetUS, LowVig,
MyBookie and Circa. Game lines, Live Odds and prop closing prices still request `regions=us`.
In the NHL the two new books' player props are `assumed` standard in
`config/nhl_settlement.json` (owner's decision, January 1, 2027): pooled and eligible as
picks, and labeled as assumed. Replace with a source once their hockey rules are read.

### AHL bets and the owner email

- `scripts/ahl/refresh.py` asks for bet links (free). The AHL page's "Prices worth a look"
  have Track bet buttons, each game links to the Bet Tracker form, and
  `docs/ahl/data/schedule.json` supplies that form's games.
- No automatic results: on January 1, 2027 The Odds API listed AHL games in `/scores` but
  no scores, and the league's terms bar automated use of its feed. The grader skips the AHL
  (`no results source`) and the reader settles each bet with Edit.
- `closing-lines` closes AHL bets by naming the AHL books, since most are outside the `us`
  region: one credit per market, only for games with a tracked bet.
- Morning and afternoon owner emails add today's AHL prices worth a look when the AHL feed
  is under three hours old. They are labeled "not picks", suggest no stake and never cause
  an email to be sent. The workflows read the newest feed from `main`, because the AHL
  refresh is its own run.

### Owner morning email

After `Verify this exact edition is live` passes, `scripts/morning_email.py` emails
the owner today's finished morning edition (`published` or `no_reviewed_candidates`).
An incomplete edition waits for the recovery start that finishes it, until the last
one (see "Research that does not finish" below). Picks are
grouped by sportsbook so each book's bets can be placed in one sitting (December 3,
2026): a "By book" summary under the totals, then a heading per book with its pick
count, total stake and first start. The book with the most picks comes first, then the
earliest start; picks keep card order and their card numbers ("Pick 3 of 4") within a
book. The afternoon email groups its new picks the same way. Each pick shows:

- the exact card quote and its Eastern quote time, and the game's start time
- the worst price at which it still clears the 1% blend floor, from the card's own
  blend fields
- a suggested stake from `config/morning_email.json`: risk at most $5 and try to win
  at most about $5, in $0.50 steps, at least $1
- review status and up to three open checks
- a link to the book's site and an "I placed this" link

The layout is the site's brand in table-based HTML with inline styles (the FV
monogram and wordmark are text, so they show with images off), with a plain-text
version, an inbox preview line, the U.S. gambling support line and an unsubscribe
link in the footer and the `List-Unsubscribe` header.

"I placed this" opens Today's Picks with Track bet filled in for that pick of the same
edition (`?edition=&pick=&stake=`, handled once by `briefing-picks.js`). A link from
another edition opens nothing. The email never places a bet and changes nothing.

Book buttons use the book's own links (October 18, 2026). Every odds request in the
NHL, MLB and NBA refreshes (`nba/pipeline.py` `OddsClient`) and the NFL props fetch
asks for `includeLinks=true`; links do not change a request's credit cost. Each
offer row keeps the most specific link the book sent, as `bet_link` with
`bet_link_level`: `bet` (the outcome; it should add the bet to the slip), `market`
or `event` (the game). Rows without a link carry neither field. Links are stored as
sent, including any `{state}` placeholder for state-specific sites
(`scripts/odds_links.py`). The NFL link rides on the shortlist feed
(`docs/props/top-picks.json`) only, not the full props page. The email fills the
state in per reader: `config/morning_email.json` `states` gives the owner's by the
card's Eastern date (`dc` then `md` on weekdays, `md` then `dc` on weekends; a plain
list also works), and a state-specific link also offers the other state.
Without a link, or without a state for a state-specific one, the button opens the
book's site from `books`. The run log reports how far the buttons go ("Book buttons:
bet slip 2, game page 1"); which books send slip links is checked against real
mornings, not assumed.

**More readers (planned, not built).** The email has one reader today. To open it to
subscribers:

- Move each reader's states (and preferred books) from `config/morning_email.json`
  to columns on `public.email_subscriptions`; `picks(card, config, states)` already
  takes states per reader.
- Show only books licensed in the reader's state. A dated, sourced map of legal
  books by state would supply this and could also be a public page.
- Send per reader with an idempotency key per edition and reader. Resend's batch
  endpoint takes up to 100 messages, and its free tier has daily and monthly caps.
- Add double opt-in sign-up and a verified sending domain (SPF, DKIM, DMARC).
  Commercial email also needs the sender's postal address in the footer and one-click
  `List-Unsubscribe-Post`, which needs a POST endpoint such as an Edge Function. Add
  age and jurisdiction terms, and disclose any affiliate links.

**Research that does not finish (from December 3, 2026).** Until then an incomplete
edition was never emailed, so a lasting failure (a feed outage, the daily allowance
running out) cost the whole morning. On September 27 to December 2 data, reviewed bets
the research marked consider returned +3.6% at their offered prices (663 bets), wait
-0.2% (525) and pass -10.2% (390), against -1.1% for all 1,578 together, while the
model expected about +5% for each group. Resampling by game, consider beat pass in about
96% of samples: suggestive, not proven, and not evidence for this fallback policy. So the
review stays the card's gate and failures no longer cost the email:

- `morning_card.unfinished_research(board)` flags a sport with candidates and no
  completed assessment, or a failed review batch (`research_unfinished` per sport in the
  card's `research.sports`). For a morning or test edition the Node adapter
  (`analyst_shortlist.cjs`, input `unreviewed_sports`) returns
  `unreviewedShortlist` from `docs/assets/briefing-picks.js`: offers in those sports with
  no assessment at all (no wait, pass, stale review or analyst decision), a healthy
  forecast (`cardTier` 1) and a blend between the 1% floor and the 30% research tier, in
  card order under the card's caps and 10-pick limit counted together with the reviewed
  rows. An edition that ends `research_incomplete` stores them as `unreviewed`, each with
  `unreviewed: true`, in the immutable archive. They are never `rows`; Today's Picks,
  the home page, the afternoon price check, closing-price registration and recaps read
  `rows` only and are unchanged.
- The email sends an incomplete morning edition only when it runs at or after
  `incomplete_after_et` (`config/morning_email.json`, 08:35, the last recovery start), so
  the 7:35 and 8:05 starts still get to finish research. Earlier starts report
  `awaiting_recovery`. Its Resend key is `morning-card-incomplete-<date>`, so a later start
  that also ends incomplete sends nothing more; a start that finishes research still sends
  that finished edition under its own key. The afternoon email is unchanged.
- The email opens with an amber "Research incomplete" banner listing the edition's
  `research.issues`. Unreviewed picks are grouped by book with the reviewed ones (after
  them within a book), numbered `U1`, `U2`..., marked "Unreviewed" with an amber border
  and no review or open checks, and staked at `unreviewed_stake_fraction` (0.5) of the
  usual rule. Their "I placed this" link (`?edition=&unreviewed=&stake=`) opens Track bet
  from the stored quote (`editionUnreviewed`), since they have no table row.
- The workflow still fails visibly for an incomplete edition.
- **Recovery keeps published picks (from December 18, 2026).** Each recovery start
  rebuilds an incomplete edition, and on December 17 a failed NHL refresh let the 8:05
  start replace a card with three reviewed NBA picks by an empty one: the daily
  allowance was nearly spent and the NBA refresh had moved prices, so nothing could be
  re-reviewed, and the 8:35 email sent the empty edition. Now
  `morning_card.published_incomplete_rows` reads today's published `research_incomplete`
  morning card and `keep_published_rows` keeps its `rows` first, unchanged (original
  quotes and reviews), adding only new picks outside the carried markets and games, up
  to 10. The card records `carried_forward` (`edition_id`, `count`). Completed editions
  (only replaced on purpose with `--replace-card`), other days and test editions carry
  nothing. The selector, review rules and `morning-edition-8` policy are unchanged.

**No morning email, November 28 to December 3, 2026.** `nfl_data_py` 0.3.3's
`import_schedules` reads a fixed copy of nflverse's `games.csv` on habitatring.com,
which began redirecting to a 404. The NFL refresh's "Select upcoming week from the
schedule" step failed at every start from the 7:05 a.m. ET morning start on November 28,
and the standalone NFL refreshes failed from November 29, so NFL pages kept the
November 27 Week 12 data. A failed sport refresh marks the edition `research_incomplete`
(`research_health` in `scripts/morning_card.py`), recovery starts failed the same way, and
the email sends only finished editions, so none was sent; the cards themselves were
published with that status. `scripts/nfl_schedule.py` now reads
`raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv`, the file's maintained
home already used by the backtest and calibration scripts, for the week selection, the
totals predictions and the props fetch.

It sends once per edition: the Resend idempotency key is `morning-card-<edition_id>`,
so recovery starts that re-verify a finished card send nothing. The only recipient is
`EDITORIAL_NOTIFY_EMAIL`. Every send first reads that address's row in
`public.email_subscriptions` (`supabase/email_subscriptions.sql`) with the service
role, creating it subscribed on first use. Unsubscribed, or a row that cannot be
read, sends nothing. The footer link carries the row's random token to
`/email/unsubscribe.html`, which shows the current state and unsubscribes or
resubscribes on a click (opening the link changes nothing). It calls
`email_subscription_get` and `email_subscription_set` with the public anon key; the
table itself is closed to the public roles and neither function returns the address.

Setup: apply `supabase/email_subscriptions.sql` once (SQL Editor as postgres, or as a
migration), and add the GitHub Actions secrets `RESEND_API_KEY` and
`EDITORIAL_NOTIFY_FROM`, the same ones editorial notices use. `SUPABASE_URL`, the
service-role key and `EDITORIAL_NOTIFY_EMAIL` are already set. Without them the step
says so and sends nothing, and it never fails the research run. `Morning Card Email
Test` (manual) sends the card currently on main, labeled as a test, and fails if a
setting is missing or the owner unsubscribed.

### Model-history freshness

NHL live inference retrieves current-season final team and skater reports on every
board refresh, before making the prediction. The exclusive game-date boundary is
today in `America/New_York`; a previous-day cache cannot satisfy the new date,
even if it is under 12 hours old. Same-run sidecars may reuse the checked cache.
For a result observed before the reconstructed next-day 12:00 UTC cutoff,
`scripts/nhl/v2/data.py::observed_history` uses the actual report-ingestion time
in a live copy. It retains `reconstructed_available_at`, leaves original publication
time unknown, and does not modify stored history, frozen weights or historical
validation evidence. Later observations cannot support an earlier live decision.
Team form, skater production, ice time and the player forecast ledger all receive
the eligible result. Goalie context refreshes alongside the board and inherits the
same eligible game dates. Published snapshots expose `model_history_through` and
`model_history_policy` separately from the odds and model-check timestamps.
A failed model-history retrieval withholds independent forecasts; it cannot
silently fall back to an older successful check. Scheduled start times above are
unchanged; forecasts publish only after input retrieval and inference finish.

MLB enumerates final games through yesterday Eastern on each training refresh,
requires every enumerated box score, and compares the actual observation hash as
well as the code signature and date before reusing its trained bundle and rolling
history. A final newly reported later that day therefore rebuilds the bundle.
The requested cutoff and the latest actual game date differ on off days. Neither
MLB nor NHL live history includes in-progress or same-calendar-date games.

NFL refreshes current-season player and play-by-play releases, requires the prior
week to be represented, and uses weeks strictly earlier than the forecast week.
Thursday results in the current week do not enter that week's Sunday forecasts;
that is a weekly model boundary, not an 8 a.m. release assumption. This check is
week presence, not proof that every scheduled game or player row has arrived.
NBA has no active independent forecast; saved regular-season game logs are
historical references with their own update and last-game dates. An NBA odds
refresh does not establish fresh player history, and failed stats retrieval may
leave older saved history. The October 10 audit found no NBA player-history rows
in the published snapshot.

Normal research runs 07:00–12:00 ET, after the feeds complete. Publication has no
promised minute. The whole **$2.75 daily** allowance is available to this morning
run; there is no afternoon reserve. All charges share
`artifacts/analyst/daily-budget.json`, including prior/legacy same-day charges.
The afternoon edition (below) reviews only with what the morning left; no other
intraday discovery or reassessment runs. Existing odds-feed and
article-writer costs remain outside this cap. The legacy NHL entry point only
marks the shared queue and cannot spend independently.

## Afternoon edition (from October 19, 2026)

`afternoon-refresh.yml` starts `afternoon-edition.yml` once its NHL and MLB jobs finish
(success or skipped as already done). `scripts/analyst_review.py --astra
--afternoon-edition` runs only in the `afternoon` session (`config/analyst_review.json`,
16:00–19:00 ET; a later start prints `outside_afternoon_window` and exits 0) and only
once per Eastern date unless `--replace-card`. It then:

- Builds `afternoon_input`: today's morning edition (`docs/briefing/morning-card.json`,
  kind `morning`) and every verdict in today's `docs/briefing/reviews.json`.
- Passes it to `scripts/analyst_shortlist.cjs`, which drops every market on the morning
  card (`leadKey`, either side, any line) and every side reviewed `pass` today, marks
  sides reviewed `wait` as `afternoon_recheck`, and records `priceCheck` for each morning
  pick. NFL rows have usually expired by then (90-minute quotes) and drop out on their own.
- Reviews in the `afternoon` session: no discovery (`prepare` skips it outside the
  morning/test sessions), `verification_candidates` 0 (a targeted search reserves about
  $0.83, more than an afternoon usually has left), `afternoon_recheck` rows first, then by
  `score`. Reservations use `run_cap` after noon, the whole daily limit minus what is
  already charged, so the afternoon spends only what the morning left.
- Publishes `docs/briefing/afternoon-card.json` and its dated archive with
  `morning_card.publish_card(kind='afternoon')`: policy `afternoon-edition-4` (from
  December 14, 2026; same-offer quote refreshes keep their review), `afternoon-edition-3`
  (from November 2, 2026; admits NBA props when NBA prices within `NBA_EXPIRY`
  (150 minutes from December 14, 2026; two hours before) are published, which the
  5 p.m. NBA refresh rarely allows), `afternoon-edition-2` before
  it (`afternoon-edition-1`, from October 19, had no game or player cap),
  `morning_edition_id`, `price_check` and the shortlisted `rows` (same caps and
  three-hour review rule). `research_health` checks only NHL and MLB, accepts a refresh
  skipped as already done, and records `budget_exhausted`/`review_limit_reached` as a
  `research.notes` entry rather than an incomplete edition.
- Verifies the public file (`morning_operations.py --kind afternoon --verify-live`) and
  sends `morning_email.py --kind afternoon`: new picks in the morning layout plus a
  "Morning picks at 4:30 p.m." section, keyed `afternoon-picks-<edition_id>`. It is
  skipped (`nothing_new`) when there is no new pick and every morning pick still
  qualifies. It uses the same `morning_card` subscription row, so one unsubscribe stops
  both emails.

`priceCheck` (in `docs/assets/briefing-picks.js`) takes the pick's exact outcome and
line (`outcomeKey`) from rows quoted after the pick, at the best current book, and
applies `blend` (NFL keeps its smaller-of-raw-and-calibrated chance). Statuses:
`qualifies`, `below_threshold` (with `min_price`, the worst price that clears 1% at the
current blend), `model_below_market`, `thin_market`, `no_model`, `line_moved` (with the
lines now offered for that side) and `not_offered`. It returns nothing for a started game,
a research lead or a game with no later prices. Today's Picks shows each check under the
matching morning pick only when the afternoon edition names that morning edition, and lists
afternoon rows in their own table; the research pool leaves out both editions' markets.
Weekly recaps (`sport_weekly_review.published_picks`) count the final morning and
afternoon edition of each date separately.

## Closing prices and the weekly report card

After `Verify this exact edition is live`, both edition workflows run `scripts/pick_closes.py
--kind <morning|afternoon> --edition <id>` (skipped for test editions; without
`SUPABASE_URL`/`SUPABASE_SERVICE_ROLE_KEY` it registers nothing and never fails the
edition). It upserts one `public.pick_closes` row per card row (`edition_id`, `pick_index`)
from `ticketData`, keeps an Odds API `event_id` when the row has one, records the blend's
`market` as `decision_market_prob`, and deletes the same date and kind's still-open rows from
older editions. The closing-lines function closes them like tracked bets; a trigger derives
`clv_ev` and `beat_line` as on `bets`. `scripts/clv_report.weekly(league, start, end)` reads
every registered pick through `end` and returns, by edition kind, for the week and to date:
picks, closes, mean `clv_ev` (value at the close), share with `clv_ev > 0` (beat the close)
and mean `closing_fair_prob - decision_market_prob` (market move). `sport_weekly_review` and
`nfl_weekly_review` render it with `section_html` and store the week's rows as `closes` in the
public recap JSON. Unavailable closes leave the section saying so; they never block a recap.

`scripts/morning_card.py` calls the same Node/browser selector at publication.
Quotes/forecasts must pass the normal sport-specific freshness checks, and
consider reviews must match the offer (exactly, or as a same-offer quote refresh
from December 14, 2026; see step 6 above) and be no older than three hours.
Up to ten distinct ideas are written to `/briefing/morning-card.json` (schema 1)
and an immutable `/briefing/cards/DATE-ID.json` archive. Each row preserves the
original quote, model, market comparison, review and sources. Later updates never
mutate the edition. Started games are labeled historical. Today's Picks and the
home page show only the current Eastern date's edition: before it publishes (or
if none does), they say so instead of showing the previous day's card, which
remains in its dated archive. The separate research pool still expires rows.
A temporary card-fetch failure retains the last dated card in an open browser.

`--publish-card` skips before any paid call if this Eastern date already has a
completed morning edition (including a valid empty edition). A completed test
edition does not satisfy a normal morning run: both the pre-feed gate and research
step proceed without needing `--replace-card`, retaining the test archive and
same-day spending. Explicit `--test-edition` requests still skip if either kind
is already complete, unless `--replace-card` is supplied. Incomplete editions do not
block recovery. Missing/malformed/future-dated editions cannot suppress a run. `--replace-card` is an explicit
operator override; archives and spending remain intact. `--test-edition` permits
an outside-window run and labels it Test edition. Both flags are workflow inputs.
The scheduled parent defaults both to false. A blank card is allowed after
completed research finds no qualifying offers; wait/pass/unreviewed entries never
fill it. Each card stores per-sport candidate/reviewed/pending counts, batch and
refresh statuses, plus publication-time availability. `research_incomplete` is
separate from `no_reviewed_candidates`. Missing credentials, rejected responses,
failed discovery, refresh failures and expired research are not a normal no-pick
day. The workflow publishes available diagnostics, then exits nonzero. A run that
arrives outside 07:00–12:00 without a completed edition also fails before pulling
feeds or spending. Normal bounded coverage (some completed reviews plus the
batch/budget limit) stays explicit and does not imply every candidate was assessed.

Publication uses the same frozen feed/discovery snapshot that was researched;
budget-checkpoint rebases cannot swap in newer offers. Freshness is still checked
at publication. The final workflow polls the public card for the exact edition ID,
date, kind and status, using unique query strings and no-cache requests. It tries
24 times, 20 seconds apart, with a 15-second request timeout, and fails if delivery
cannot be proven. The next recovery start verifies/rebuilds a completed edition
without paid research. Browser/CDN caches can still delay visibility for readers.

The September 28 incident confirmed that GitHub cron can miss the morning
entirely. The independent Supabase trigger in `supabase/morning_scheduler.sql` has
been **active since September 29, 2026** (24 of 24 dispatches accepted through
October 4), with four bounded dispatches to the same workflow and the existing
idempotency/budget gates; GitHub's four scheduled starts remain as backups. From
September 29 to October 4 GitHub's 16:30 schedule started the NHL/MLB afternoon
refresh between 19:11 and 20:27, so `supabase/afternoon_scheduler.sql` starts it
with the same mechanism. See [MORNING_SCHEDULER.md](MORNING_SCHEDULER.md) for the
incident evidence, installation, receipt checks and rollback. Workflow summaries
record the trigger source and gate execution time. GitHub documents timezone
support and delayed/dropped cron events:
https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule

Owner-authorized exceptions use `test_budget_override` with an exact Eastern
date and authorization reason: a **$20 shared ceiling** for release testing on
**September 27, 2026**, and **$6.00** on **October 13, 2026** to re-run research
after the morning's review batches failed validation. The override includes every
charge already recorded that day; it does not reset or create another ledger.
Both discovery and review use the same override, and each reservation records the
effective limit and reason. Only one date can be configured at a time. The
exception expires automatically at Eastern midnight, and the next day resumes
$2.75 without a deployment or manual reset. Increasing `daily_budget_usd` alone
cannot bypass the normal cap. This is a testing allowance, not a spending target.

Use Claude Opus 5.5 (`claude-opus-5-5`) at high effort under policy
`morning-edition-4` and prompt `sports-research-8`. GPT-6 Astra (`gpt-6-astra`,
low reasoning) was used through October 1, 2026, then GPT-6.1 Sol (`gpt-6.1-sol`,
low reasoning); reviews and ledger entries record the model used, and results
stay grouped by policy version. `scripts/model_api.py` sends any `claude-*` model
to Anthropic's Messages API and returns the same response fields the validators
already read; any other model name keeps the original OpenAI request. Switching
back is a model-name change in `astra.MODEL` and the two research configs. The
key reaches the scripts as `ANTHROPIC_API_KEY`, read from the GitHub secret
`ANTHROPIC_API_KEY` or, if that is unset, `CLAUDE_CODE`; the SDK makes no automatic retries.

Rates in `scripts/nhl/v2/astra.py` (`RATES`) are conservative: Opus $5/M input
(list $4 plus the cache-write premium, though no caching is requested) and $20/M
output. Reservations (`astra.bounds`, discovery bounds) and `research_budget.settle`
use the same model's rates, so a normal call cannot trigger the overrun halt.
High effort thinks before answering and thinking counts as output, so output
ceilings rose with the switch. Reviews have no tools, at most 26,000 serialized
request bytes and 12,000 output tokens; Claude's JSON outputs enforce the review
schema's types, enums and required fields, while length and count limits are
removed from the sent schema and still enforced locally by `validate_shape`.
Each removed limit is restated in that field's description (for example "At
most 350 characters."), so the model sees it. The prompt also states the local
prose rule: outside verbatim excerpts, no `%` figure (even a supplied one, such
as the NHL ±10% sensitivity range or a break-even) and no "guaranteed", "lock"
or "sure bet". Before `sports-research-8` and `nhl-context-4` (October 13,
2026), Claude saw neither the length limits nor a firm percent rule (only "without
repeating percentages"): October 13 published no picks after all three NHL review
batches were rejected for writing "±10%" and the remaining NHL candidates hit the
daily allowance.
Discovery uses an isolated request with one basic web search
(`web_search_20250305`, `max_uses: 1`, the trusted domain list), no response
history, at most 12,000 request bytes and 8,000 output tokens. Search citations
cannot be combined with JSON outputs, so discovery states the schema in its
instructions and validates the returned object locally. Since October 28, 2026 each
direction is checked on its own: a malformed reply still fails closed, but a direction
that breaks a field rule is dropped with a job-log warning and the rest are kept (that
morning one 510-character hypothesis, against a 500-character limit, discarded the
whole search). A reply in which every direction breaks a rule still fails. Claude has no
search-context-size setting; conservative search reservations still include
131,072 search-context tokens, twice serialized request bytes, overhead, output
maximum, $0.01 search fee ($10 per 1,000 searches) and margin. Refusals,
truncation (`max_tokens`) and paused turns are incomplete responses and fail
closed. Each Claude research call has a five-minute read timeout and the
research job allows 90 minutes. Bounds can exceed remaining funds even when
expected actual cost is small; skip rather than guess. Before the switch, a morning of discovery plus
eight review batches settled at about $0.24 on Sol.

CI serializes research jobs and checkpoints the reservation and exact packet to
origin before payment. The checkpoint push retries three times, like the publish
steps; if it still fails, no request is sent and the reservation settles at $0
(`not_billed`, error `CheckpointFailed`) so it cannot hold the day's allowance.
Before November 17, 2026 a failed checkpoint left its reservation open: on
November 16 two rejected pushes held $1.32 that was never spent, the morning
edition stayed incomplete and no morning email was sent. Older open
reservations on earlier dates stay in the ledger as recorded. Local runs use a
file lock; standalone ledger mutations
are separately locked and atomic. Never run paid local experiments concurrently
with production or against an isolated test ledger. No API retries follow timeouts.
Unknown usage retains the entire reservation; a request the API refuses with a
4xx status (bad key, no credits, invalid request) bills nothing, so it settles at
$0 with the status line recorded, and the job log shows that line for every
failed research call. Unexpected over-reservation usage
halts further spending for operator investigation. Use actual conservative input
and output usage to settle; do not assume cache discounts. Credentials remain in
environment/GitHub Secrets. No new paid feed or hosting service is purchased.

## Reproduction and evaluation

Python 3.11, Node 22, requests 2.32.5 for review jobs; modeling dependencies remain
in the existing requirements files. Browser CI uses Playwright 1.55.1. No live
API call is part of PR tests.

```sh
node tests/briefing_picks.cjs
python -m unittest discover -s tests -p 'test_research*.py'
python -m unittest discover -s tests -p 'test_analyst_review.py'
python -m unittest discover -s tests -p 'test_nhl*.py'
python -m unittest discover -s tests -p 'test_mlb*.py'
python -m unittest discover -s tests -p 'test_editorial_schedule.py'
python scripts/build_daily_process.py --check
python scripts/replay_top_picks.py
python scripts/analyst_review.py  # no paid requests; writes current status/archive
node tests/research_browser.cjs   # installed Playwright/Chromium required
```

Immutable boards, exact request/source packets, responses, discovery snapshots
and published results live under `artifacts/analyst/`; CI also uploads them for
90 days. The saved-data selection replay is `reports/top-picks/selection-replay.json`.
It proves candidate-policy behavior, not predictive improvement or profitability.
Original dataset hashes are recorded. NHL preseason/empty slates make no picks.

Bet Tracker retains executed price and stake, but does not yet save a structured
review/candidate ID or human intervention timestamp. The Grade Tracked Bets
workflow (`scripts/grade_bets.cjs`, every 30 minutes) settles pending NFL, MLB, NHL
and NBA tracker bets, props and game markets, from final box scores once a game
started 4+ hours ago; unmatched players, unsupported markets and postponed games
stay pending. Do not claim intervention ROI without unambiguous identity joins and
complete outcomes. No private tracker records are read or written by this runner.

Price movement after publication: each MLB and NHL refresh runs
`scripts/line_movement.py`, which keeps, for every pick on a card published in the
last four days, the latest snapshot ingested after publication and before the start
(`docs/{mlb,nhl}/data/line-movement.json`). It records the same book's line and price
and other books' fair probability at the pick's exact line; a changed line is a
separate line move, never a same-line probability change. With refreshes at 7:05 a.m.
and 4:30 p.m. ET this is the latest pregame snapshot held, not the closing line. The
briefing summarizes it; it does not change selection, ranking or review.

## Release, monitoring and rollback

After authorized release, dispatch `Morning Picks Edition` to exercise the full
feed → review → immutable-card sequence. For an afternoon test use:

```sh
gh workflow run morning-picks.yml --ref main -f test_edition=true -f replace_card=true
```

Inspect all three feed jobs, the research result, charged/reserved usage, the
card's edition/date/coverage, original timestamps and live desktop/mobile table.
A rerun with default inputs must not replace a completed same-day edition or spend
again. Scheduled starts are 7:05, 7:35, 8:05 and 8:35 a.m.; publication depends on
feeds and research. Incomplete editions recover within the same daily ledger.
Alerts remain GitHub Actions failures; a completed no-pick day stays distinct
from incomplete research. No external alert subscription or recipient was added. The research pool shows feed coverage.
Run `python -m unittest discover -s tests -p 'test_morning*.py'` for archival
and idempotency tests. Browser tests check missing feeds, expired quotes and
retention through later updates. No tests call paid research APIs.

To stop research, set `astra_enabled` and `discovery_enabled` false; model/feed
updates remain available. For a selection/UI rollback, first disable paid review,
then revert the morning-edition code/workflow commit if required. Preserve
`docs/briefing/cards/` archives and the last card, even during a UI rollback.
Keep the new budget module, serialized workflow and disabled paid entry points.
Do not revert the entire change in a way that re-enables the old weekly-funded
runner. Preserve both daily and legacy ledgers and all archives. Never reset a
ledger to regain spending or retry an unknown billable request.

Anthropic references checked 2026-10-12: [models and pricing](https://platform.claude.com/docs/en/about-claude/pricing),
[structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) and
[web search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool).
OpenAI references checked 2026-09-27 (Sol pricing checked 2026-10-01): [Astra model/pricing](https://developers.openai.com/api/docs/models/gpt-6-astra), [Sol model/pricing](https://developers.openai.com/api/docs/models/gpt-6.1-sol),
[web search](https://developers.openai.com/api/docs/guides/tools-web-search),
and [Responses API](https://developers.openai.com/api/reference/typescript/resources/responses/methods/create).

Each research run attempts at most twelve batches of at most three candidates (eight before policy `morning-edition-4`). The broad candidate pool remains available, but the runner reports `review_limit_reached` when it stops this focused review. This is separate from the shared daily spending ceiling.


## Editorial Desk manual publication — September 30, 2026

All private `editorial_ideas` submissions (reader or editor-origin) stop at
`review` after writing. They never enter the writer's direct public-article
branch, even if legacy `publish_own` / `write_now_publish` flags are true.
Independent daily articles without an idea row retain their existing automation.
The desk uses Save idea → Generate draft (Analysis or Opinion) → review/edit → Save draft
→ Preview → Publish saved article → explicit confirmation. Featuring, changing
kind, and saving are not publication authorization. `approved` means publication
requested; hourly delivery follows, subject to `publish_on`. The publisher
requires an approved/publishing status and a stored approval fingerprint; reader
rows also require `approved_by`, whose current editor role is rechecked.
See `EDITORIAL_OPERATIONS.md` for rollout, regression checks and limitations.


## Uniform Opinion generation — September 30, 2026

Both article types use the same editor-authorized drafting and rewrite controls.
Opinion uses dated reporting from at least two source domains, a source/citation
validator and the separate factual audit. It does not depend on betting-board or
model freshness; its evidence excludes market prices and forecasts. Missing
reporting stops before spending. Unsupported historical or current claims remain
blocked. Drafts preserve article type and the editor's saved byline. Failed
rewrites preserve the previous draft; all successful drafts require manual
publication. The existing model, input/output limits, spending cap, no-paid-retry
rules, reader isolation and publication fingerprint checks still apply.

Explicit Opinion requests skip sports-model and briefing refreshes and go directly
to reporting collection. Editor-origin Opinion ideas and reader ideas accepted for
research can use available daily drafting slots; they never become standalone
public daily articles. Reader submissions alone do not authorize a paid request.
Activation requires `supabase/editorial_opinion_generation.sql` plus redeploying
`editorial-write-now`. See `EDITORIAL_OPERATIONS.md` for the release sequence.

## Player context display

Sport boards and Today’s Picks share `docs/assets/player-context.js` and its stylesheet. On the boards, `FVPlayerContext.name()` makes the player’s name a button that opens a snapshot: a hover preview with a mouse or trackpad, pinned by click or tap, closed by Escape, the close button or a click elsewhere, and a bottom sheet on narrow screens. Today’s Picks keeps the inline panel (`render()`) in each research row. `scripts/player_context.py` records descriptive recent form, the last five games (`games`, `game_columns`, `game_focus`) and the exact selected forecast inputs, without changing probabilities, selection or ranking. NHL shows recent production and ice time; MLB shows recent innings, pitches, strikeout rates or batting opportunity; NBA remains a historical reference. NFL passing panels use the saved projection trace.

Snapshots have three tabs. Form: `trend` (up to ten games, oldest first, `[date, value, model weight, opponent, workload]`) drawn against the offered line. How it works: `build` (the projection's arithmetic), `distribution` (model probabilities per count, trimmed to the central 99% with tails in the end bars; NBA sends `empirical` past values instead), `opponent` (recency-weighted strength with league rank and whether the model uses it), `blend` (share of an estimate from the player's own games versus the prior) and `missing`. Track record: MLB reads `docs/mlb/data/validation.json`; NHL reads `docs/nhl/data/track-record.json`, written by `scripts/nhl/v2/track.py` from the running version's evaluation report and shown only when the row's model version matches. Every explanation piece is optional and built inside `describe()`, so a failure drops that piece, never the forecast. Chart colors were checked with the data-viz palette validator against the dark surface.

Observed averages and prior-adjusted inputs are labeled separately. A field is labeled “Model input” only when the selected model uses it; other available factors are context. MLB innings display in thirds (5⅔ = five innings and two outs) for averages, game logs and season totals alike. MLB history records carry the opponent team id and home flag for game-log labels only; no feature reads them. NHL snapshots link to the player’s page when `/nhl/players/players.json` lists that player. All history windows retain their pregame cutoffs. Saved editions keep their original inputs; missing context is not reconstructed from later results.


## Weekly sport recaps (October 7, 2026)

Cadence: **MLB Monday, NHL Tuesday, NFL Wednesday, NBA Thursday**, Eastern time.
MLB/NHL/NBA cover the seven completed dates ending the day before publication.
NFL retains its football-week recap/preview and immutable weekly archive.

`recap_schedule.py` runs after the dependable morning pipeline, even if today's
card already exists. Daily 10 a.m., noon and 6 p.m. GitHub schedules are backup
checks; jobs can start late. A complete matching HTML+JSON report is the delivery
gate. Waiting checks back off two hours. Published unresolved samples retry once
per Eastern date until three days after the report end; explicit reruns can revise
later official corrections. Complete reports skip automatic regeneration.
`sport-weekly-recaps.yml` and NFL share `weekly-recaps` concurrency with
`queue: max`, so waiting recap jobs queue instead of replacing one another.

`sport_weekly_review.py` grades the canonical `editionRows` view of the final
morning edition per Eastern date. Test editions are excluded and policy versions
stay separate. Board forecasts are not card picks. Board comparisons select
the most-offered paired line from each game's last saved pregame snapshot, with
median tie-breaking and exact quoted prices. Recorded forecast/capture times must
precede kickoff. Missing participation, results and stats stay unresolved.
Pushes return the stake and count as staked units in ROI. Brier compares matched
conditional non-push probabilities, resampling whole games for uncertainty.
Mean errors only use a matching forecast mean actually saved before the game.

Inputs: NHL content-addressed forecast/result archives; MLB compact archives and
StatsAPI final games/boxscores; NBA durable full snapshots and official ESPN
final scoreboards/boxscores (`nba_weekly_results.py`). NBA fixture matching uses
exact normalized home/away identities and Eastern dates; ambiguity is unresolved.
Official MLB/NBA responses are saved under `artifacts/<sport>/results/` for offline
reproduction. No paid odds or model calls are made by the generic recap workflow.

Outputs: dated HTML/JSON/SVG in `docs/blog`, graded rows/source references,
`docs/recaps/status.json`, blog/sitemap discovery and latest-per-sport home links.
The workflow preserves successful sports/status then fails visibly if any sport
throws an error. Generated report/status artifacts are retained for 90 days.
MLB's older-card-only reports explicitly disclose the absent board archive. NBA
waits for saved evidence/results instead of issuing an empty or fabricated recap.

NFL adds Wednesday noon/6 p.m. recovery and limited implementation-push recovery,
with a completion guard, plus missing-review recovery during Wednesday/Thursday
morning data refreshes. No new archive can be frozen after kickoff. The NFL
article generator now emits complete SEO metadata and refreshes current home links.

Manual reproduction: `python scripts/sport_weekly_review.py --sport mlb --end
2026-10-04 --offline`. Omit `--offline` to update official results. A scheduled
catch-up uses `python scripts/recap_schedule.py`. Tests: sport_weekly_review,
recap_schedule, recap_archive, nba_weekly_results, NFL, existing NBA/archive tests
and `node tests/briefing_picks.cjs`. Rebuild/check the process page with every
schedule or grading change.
