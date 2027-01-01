#!/usr/bin/env python3
"""AHL price comparison: one Odds API request, one public page, no model and no picks.

Started after the NHL refresh, morning and afternoon (.github/workflows/ahl-daily.yml). It is
an optional job in the shared credit budget (scripts/odds_budget.py), so it stops before it
could take credits the core refreshes need. An automatic start is skipped when the last
successful refresh is under three hours old, which keeps morning recovery starts and the
backup afternoon schedule from buying the same prices again.
"""
import argparse
import gzip
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median_high, median_low

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from odds_links import LEVELS, STATE
from odds_budget import OPTIONAL, CreditBudget, CreditFloorReached, estimate_cost

UTC = timezone.utc
SPORT = 'icehockey_ahl'
MARKETS = ('h2h', 'spreads', 'totals')
# Ten named books bill as one region: 3 credits for three markets. The last four posted no AHL
# prices through January 1, 2027; they are listed so they appear if that changes. Keep in step
# with supabase/functions/ahl-closes/handler.mjs.
REFERENCE = 'pinnacle'   # sharp reference; not a US book, so never counted or marked best
BOOKS = ('espnbet', 'ballybet', 'betparx', 'betrivers', 'betwhale', REFERENCE,
         'draftkings', 'fanduel', 'betmgm', 'williamhill_us')
REUSE = timedelta(hours=3)
QUOTE_MAX = timedelta(hours=24)
# Implied-probability distance from the other books that marks a probable data error. The
# widest ordinary moneyline gap on December 19 and 30, 2026 was 6 points; a price carried
# over from another game between the same teams was about 40 points away.
OUTLIER = 0.15
FEED = ROOT / 'docs/ahl/data/latest.json'
ARCHIVE = ROOT / 'artifacts/ahl/snapshots'


class FeedError(RuntimeError):
    """Safe to print: never contains a request URL or key."""


def iso(value):
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def timestamp(value):
    try:
        stamp = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else None


def probability(price):
    """Break-even chance of an American price, or None when it is not one."""
    try:
        price = float(price)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or abs(price) < 100:
        return None
    return 100 / (price + 100) if price > 0 else -price / (100 - price)


class Client:
    def __init__(self, key, budget=None, session=requests):
        if not key:
            raise FeedError('ODDS_API_KEY is missing')
        self.key, self.session = key, session
        self.budget = budget or CreditBudget(label='AHL refresh', tier=OPTIONAL)

    def get(self, suffix, **params):
        try:
            self.budget.ensure(estimate_cost(f'sports/{SPORT}/{suffix}', params))
            response = self.session.get(f'https://api.the-odds-api.com/v4/sports/{SPORT}/{suffix}',
                                        params=dict(params, apiKey=self.key), timeout=25)
            self.budget.observe(response.headers)
            if not response.ok:
                raise FeedError(f'Odds provider returned HTTP {response.status_code}')
            payload = response.json()
        except CreditFloorReached as error:
            raise FeedError(str(error)) from None
        except (requests.RequestException, ValueError) as error:
            raise FeedError(f'Odds provider request failed ({type(error).__name__})') from None
        if not isinstance(payload, list):
            raise FeedError('AHL odds response has an unexpected format')
        return payload


def link(book, market, outcome):
    """{'url', 'level'} for the book's most specific link we can fill in (only a {state}), or None."""
    for level, source in zip(LEVELS, (outcome, market, book)):
        url = source.get('link')
        if isinstance(url, str) and url.startswith('https://') and '{' not in STATE.sub('', url):
            return dict(url=url, level=level)
    return None


def quotes(event, now):
    """Two-sided quotes, one per book and market: {book, market, line, a, b, quoted_at}.

    ``a`` is the away team or Over and ``b`` the home team or Under; a spread's ``line`` is
    the away team's. A market missing a side, or with sides that do not match, is dropped."""
    found = []
    for book in event.get('bookmakers') or []:
        for market in book.get('markets') or []:
            kind = market.get('key')
            updated = timestamp(market.get('last_update') or book.get('last_update'))
            if kind not in MARKETS or not updated or not timedelta(minutes=-5) <= now - updated <= QUOTE_MAX:
                continue
            names = ('Over', 'Under') if kind == 'totals' else (event['away_team'], event['home_team'])
            sides = {o.get('name'): o for o in market.get('outcomes') or []}
            if any(n not in sides or probability(sides[n].get('price')) is None for n in names):
                continue
            a, b = (sides[n] for n in names)
            line = None
            if kind != 'h2h':
                try:
                    line, other = float(a['point']), float(b['point'])
                except (KeyError, TypeError, ValueError):
                    continue
                if other != (line if kind == 'totals' else -line):
                    continue
            found.append(dict(book=book['key'], label=book['title'], reference=book['key'] == REFERENCE, market=kind, line=line,
                              a=int(a['price']), b=int(b['price']), quoted_at=iso(updated),
                              **{f'link_{k}': found_link for k, o in (('a', a), ('b', b)) if (found_link := link(book, market, o))}))
    return found


def flags(rows):
    """US prices worth at least 1% against Pinnacle's no-vig chance at the same line, best first.
    Skips suspect quotes, pairs quoted over 90 minutes apart, and anything above 10%
    (more likely a stale or mistaken price)."""
    sharp = {(r['market'], r['line']): r for r in rows if r.get('reference') and not r['suspect']}
    best = {}
    for r in rows:
        ref = sharp.get((r['market'], r['line']))
        if not ref or r.get('reference') or r['suspect'] or abs(timestamp(r['quoted_at']) - timestamp(ref['quoted_at'])) > timedelta(minutes=90):
            continue
        a, b = probability(ref['a']), probability(ref['b'])
        for side, fair in (('a', a / (a + b)), ('b', b / (a + b))):
            ev = fair / probability(r[side]) - 1
            if .01 <= ev <= .10 and ev > best.get((r['market'], side), {'ev': 0})['ev']:
                best[r['market'], side] = dict(market=r['market'], side=side, line=r['line'], price=r[side], book=r['book'], label=r['label'],
                                                 quoted_at=r['quoted_at'], link=r.get(f'link_{side}'), fair=round(fair, 4), ev=round(ev, 4))
    return sorted(best.values(), key=lambda f: -f['ev'])


def compare(rows):
    """Mark suspect quotes and the best price on each side among books at the same line.

    A quote is suspect when either side is more than OUTLIER from the middle of the books
    posting that line. Using both middle values of an even count means that when books split
    evenly, neither half is trusted. One book alone cannot be checked, so it gets no 'best'.
    The reference book helps judge the others but is never best."""
    groups = {}
    for row in rows:
        row.update(suspect=False, best=[])
        groups.setdefault((row['market'], row['line']), []).append(row)
    for group in groups.values():
        for side in 'ab':
            chances = [probability(r[side]) for r in group]
            low, high = median_low(chances), median_high(chances)
            for row, chance in zip(group, chances):
                if max(abs(chance - low), abs(chance - high)) > OUTLIER:
                    row['suspect'] = True
        usable = [r for r in group if not r['suspect'] and not r.get('reference')]
        if len(usable) < 2:
            continue
        for side in 'ab':
            top = min(probability(r[side]) for r in usable)
            for row in usable:
                if probability(row[side]) == top:
                    row['best'].append(side)
    return rows


def games(payload, now):
    """Games that have not started, in start order, each with its compared quotes."""
    result = []
    for event in payload:
        start = timestamp(event.get('commence_time'))
        if not start or start <= now or event.get('sport_key', SPORT) != SPORT:
            continue
        result.append(dict(id=event['id'], start=iso(start), away=event['away_team'], home=event['home_team'],
                           quotes=compare(quotes(event, now))))
    result.sort(key=lambda g: (g['start'], g['away']))
    for game in result:
        game['rematches'] = [g['start'] for g in result
                             if g is not game and {g['away'], g['home']} == {game['away'], game['home']}]
    return result


def snapshot(payload, now):
    listed = games(payload, now)
    return dict(sport=SPORT, status='ready' if any(g['quotes'] for g in listed) else 'waiting_for_markets',
                checked_at=iso(now), last_success_at=iso(now), error=None, games=listed)


def refresh(client, now):
    """The free event list first: no upcoming games means no paid request."""
    upcoming = [e for e in client.get('events', dateFormat='iso')
                if (timestamp(e.get('commence_time')) or now) > now]
    payload = client.get('odds', bookmakers=','.join(BOOKS), markets=','.join(MARKETS), oddsFormat='american', includeLinks='true') if upcoming else []
    return snapshot(payload, now), payload


def recently_refreshed(state, now):
    last = timestamp(state.get('last_success_at'))
    return bool(last and timedelta(0) <= now - last < REUSE)


def read_state():
    try:
        return json.loads(FEED.read_text())
    except (OSError, ValueError):
        return dict(sport=SPORT, status='not_checked', checked_at=None, last_success_at=None, error=None, games=[])


def save_state(state):
    FEED.parent.mkdir(parents=True, exist_ok=True)
    FEED.write_text(json.dumps(state, separators=(',', ':')) + '\n')


def archive(payload, now):
    """Keep each paid response, so prices can later be studied against results."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    path = ARCHIVE / f'{now:%Y%m%dT%H%M%SZ}.json.gz'
    body = json.dumps(dict(captured_at=iso(now), payload=payload), separators=(',', ':')).encode()
    path.write_bytes(gzip.compress(body, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--offline', action='store_true', help='Rebuild the page from the saved feed; no requests')
    parser.add_argument('--force', action='store_true', help='Refresh even if the saved prices are under three hours old')
    args = parser.parse_args()
    now, state, code = datetime.now(UTC), read_state(), 0
    if not args.offline:
        if recently_refreshed(state, now) and not args.force:
            print('AHL: prices are under three hours old; nothing requested')
            return 0
        try:
            client = Client(os.getenv('ODDS_API_KEY'))
            state, payload = refresh(client, now)
            if payload:
                archive(payload, now)
            print(f'AHL: {client.budget.spent:.0f} credits used; {client.budget.remaining} left')
        except Exception as error:
            # Keep the last prices, labeled with their own time, and say the check failed.
            message = str(error) if isinstance(error, FeedError) else f'AHL refresh failed ({type(error).__name__})'
            state.update(status='feed_error', error=message, checked_at=iso(now))
            print(message, file=sys.stderr)
            code = 1
        save_state(state)
    from ahl import lines
    from ahl.site import build
    if args.offline:
        ledger = lines.load()
    else:
        ledger, problem = lines.update(now)
        if problem:
            print(f'::warning::AHL openings saved; {problem}')
    build(state, ledger)
    print(f"AHL: {state['status']}; {len(state['games'])} games, {sum(bool(g['quotes']) for g in state['games'])} priced")
    return code


if __name__ == '__main__':
    raise SystemExit(main())
