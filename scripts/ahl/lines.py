"""Opening versus closing AHL prices for every game, kept in artifacts/ahl/lines.json.

Opening: the first saved refresh that carried the market (artifacts/ahl/snapshots). Refreshes
run twice a day, so a book may have posted earlier. It is never overwritten.
Closing: the price taken in the final 6 minutes before the scheduled start by the ahl-closes
Edge Function (public.odds_snapshots). A game without one has no close; a refresh is never
passed off as a close.

Pinnacle is kept apart from the US books, in ``open_pinnacle`` and ``close_pinnacle``: its own
no-vig chance at its own line. Pinnacle was added January 1, 2027.

Each side is summarized as the site's closing-line value does elsewhere: the median across
US books of the no-vig chance at the line most books post, leaving out suspect quotes. Value at
the close = closing no-vig chance x decimal(best opening price) - 1, only at an unchanged line.
"""
import gzip
import json
import os
from datetime import timedelta
from statistics import median

import requests

from ahl import refresh

LEDGER = refresh.ROOT / 'artifacts/ahl/lines.json'
LOOKBACK = timedelta(days=10)


def decimal(price):
    return 1 + (price / 100 if price > 0 else -100 / price)


def summarize(event, at):
    """{market: {at, line, fair, books, best}}; ``fair`` and best[0] are the away team or Over."""
    groups = {}
    for quote in refresh.compare(refresh.quotes(event, at)):
        if not quote['suspect'] and not quote['reference']:
            groups.setdefault(quote['market'], {}).setdefault(quote['line'], []).append(quote)
    found = {}
    for market, lines in groups.items():
        middle = median(line or 0 for line, rows in lines.items() for _ in rows)
        line, rows = min(lines.items(), key=lambda kv: (-len(kv[1]), abs((kv[0] or 0) - middle), kv[0] or 0))
        chances = [(refresh.probability(r['a']), refresh.probability(r['b'])) for r in rows]
        found[market] = dict(at=refresh.iso(at), line=line, books=len(rows),
                             fair=round(median(a / (a + b) for a, b in chances), 4),
                             best=[max((r[s] for r in rows), key=decimal) for s in 'ab'])
    return found


def pinnacle(event, at):
    """{market: {at, line, fair}} from Pinnacle's own two-sided prices, leaving out suspect quotes."""
    found = {}
    for quote in refresh.compare(refresh.quotes(event, at)):
        if quote['reference'] and not quote['suspect']:
            a, b = refresh.probability(quote['a']), refresh.probability(quote['b'])
            found[quote['market']] = dict(at=refresh.iso(at), line=quote['line'], fair=round(a / (a + b), 4))
    return found


def add_openings(ledger, event, at):
    start = refresh.timestamp(event.get('commence_time'))
    if not start or start <= at:
        return
    game = ledger.setdefault(event['id'], dict(open={}, close={}))
    game.update(start=refresh.iso(start), away=event['away_team'], home=event['home_team'])
    for field, found in (('open', summarize(event, at)), ('open_pinnacle', pinnacle(event, at))):
        openings = game.setdefault(field, {})
        for market, summary in found.items():
            if market not in openings or refresh.timestamp(openings[market]['at']) > at:
                openings[market] = summary


def add_close(ledger, event, at):
    """Attach a closing snapshot; ignored for games never seen or snapshots after the start."""
    game, start = ledger.get(event.get('id')), refresh.timestamp(event.get('commence_time'))
    if not game or not start or not at or not timedelta(0) < start - at <= timedelta(minutes=10):
        return
    game['start'] = refresh.iso(start)
    game['close'], game['close_pinnacle'] = summarize(event, at), pinnacle(event, at)


def value(game, market, close='close'):
    """(away/Over, home/Under) value of the best US opening price at the close, or None if the line
    moved. close='close_pinnacle' measures it against Pinnacle instead of the US books."""
    opened, closed = game['open'].get(market), game.get(close, {}).get(market)
    if not opened or not closed or opened['line'] != closed['line']:
        return None
    return closed['fair'] * decimal(opened['best'][0]) - 1, (1 - closed['fair']) * decimal(opened['best'][1]) - 1


def fetch_closes(now, env, http=requests):
    base, key = env.get('SUPABASE_URL'), env.get('SUPABASE_SERVICE_ROLE_KEY')
    if not base or not key:
        raise refresh.FeedError('closing-price settings are not configured')
    try:
        response = http.get(base.rstrip('/') + '/rest/v1/odds_snapshots', timeout=30,
                            headers={'apikey': key, 'Authorization': 'Bearer ' + key},
                            params={'select': 'snapshot_at,payload', 'sport_key': 'eq.' + refresh.SPORT, 'source': 'eq.live',
                                    'snapshot_at': 'gte.' + refresh.iso(now - LOOKBACK), 'order': 'snapshot_at', 'limit': '1000'})
        if not response.ok:
            raise refresh.FeedError(f'closing prices returned HTTP {response.status_code}')
        return response.json()
    except (requests.RequestException, ValueError) as error:
        raise refresh.FeedError(f'closing prices unavailable ({type(error).__name__})') from None


def load():
    try:
        return json.loads(LEDGER.read_text())
    except FileNotFoundError:
        return {}


def update(now, env=os.environ, http=requests):
    """Rebuild openings from the saved refreshes, then attach new closes. Openings are saved
    even when closes cannot be read. Returns the ledger and a printable problem, if any."""
    ledger, problem = load(), None
    for path in sorted(refresh.ARCHIVE.glob('*.json.gz')):
        saved = json.loads(gzip.decompress(path.read_bytes()))
        for event in saved['payload']:
            add_openings(ledger, event, refresh.timestamp(saved['captured_at']))
    try:
        for row in fetch_closes(now, env, http):
            add_close(ledger, row['payload'], refresh.timestamp(row['snapshot_at']))
    except refresh.FeedError as error:
        problem = str(error)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, sort_keys=True, indent=0) + '\n')
    return ledger, problem
