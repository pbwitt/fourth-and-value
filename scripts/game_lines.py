"""Pinnacle game lines and the daily totals table, built just before each picks edition.

Writes docs/briefing/game-lines.json, which has two readers:

- ``lines``: Pinnacle's no-vig chance per game-line outcome, in the same shape as
  docs/briefing/pinnacle.json. docs/assets/briefing-picks.js prices NHL and NBA game-line
  picks against it (policy morning-edition-9).
- ``totals``: one row per game today in the NFL, NBA, NHL and MLB feeds, whether or not any
  price looks good. Comparing prices is not a pick; the card's own rules decide picks.

One request per sport with current prices (3 credits), so at most 12 credits an edition. The
card depends on it, so it uses the core credit tier. If Pinnacle is unavailable the table falls
back to the US median and game lines cannot qualify as picks.
"""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

from display_time import EASTERN
from morning_card import existing_today
from odds_budget import CORE, CreditBudget
from pinnacle_snapshot import GAME, SPORTS, Client, flatten, identity, no_vig, window

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('docs/briefing/game-lines.json')
FEEDS = {'NFL': 'docs/nfl/data/quotes.json', 'NBA': 'docs/nba/data/latest.json',
         'NHL': 'docs/nhl/data/latest.json', 'MLB': 'docs/mlb/data/latest.json'}
FRESH = timedelta(minutes=150)   # a US price older than this is shown, never compared with Pinnacle
MIN_VALUE, MAX_VALUE = .01, .10  # above 10% is more likely a stale or wrong price than value


def stamp(value):
    try:
        found = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        return None
    return found if found.tzinfo else None


def decimal(price):
    return 1 + (price / 100 if price > 0 else 100 / -price)


def read(root, path):
    try:
        found = json.loads((Path(root) / path).read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def todays_totals(feed, now):
    """{event: [quote rows]} for games still to start on this Eastern date."""
    games = {}
    for r in feed.get('rows') or []:
        start = stamp(r.get('commence_time'))
        if (r.get('market') == 'totals' and r.get('event_id') and r.get('side') in ('Over', 'Under') and start and start > now
                and start.astimezone(EASTERN).date() == now.astimezone(EASTERN).date() and r.get('settlement_verified') is not False
                and isinstance(r.get('price'), (int, float)) and abs(r['price']) >= 100 and isinstance(r.get('line'), (int, float))):
            games.setdefault(r['event_id'], []).append(r)
    return games


def fresh(row, now):
    quoted = stamp(row.get('quoted_at'))
    return bool(quoted) and timedelta(0) <= now - quoted <= FRESH


def model_over(rows):
    """The model's chance of the over at this line, leaving out pushes, and its push chance."""
    for r in rows:
        win = r.get('final_probability') if r.get('final_probability') is not None else r.get('model_probability')
        push = r.get('push_probability') if r.get('push_probability') is not None else r.get('model_push_probability')
        if r['side'] == 'Over' and win is not None and push is not None and push < 1 and not r.get('model_unsupported_reason'):
            return win / (1 - push), push
    return None, 0


def totals_row(sport, event_id, rows, sharp, estimate, now):
    """One game's total. ``sharp`` is {(line, side): Pinnacle no-vig chance} for the game."""
    books = {}
    for r in rows:
        books.setdefault(r['line'], {}).setdefault(r['book'], {})[r['side']] = r
    paired = {line: [b for b in by.values() if len(b) == 2] for line, by in books.items()}
    sharp_line = next((line for line, _ in sharp if len(paired.get(line, [])) >= 2), None)
    middle = median(r['line'] for r in rows)
    line = sharp_line if sharp_line is not None else min(paired, key=lambda x: (-len(paired[x]), abs(x - middle), x))
    at = [r for r in rows if r['line'] == line]
    chances = [(1 / decimal(b['Over']['price'])) / (1 / decimal(b['Over']['price']) + 1 / decimal(b['Under']['price'])) for b in paired[line]]
    model, push = model_over(at)
    first = rows[0]
    row = dict(sport=sport, event_id=event_id, game=first['game'], commence_time=first['commence_time'], line=line, books=len(paired[line]),
               market_over=round(median(chances), 4) if chances else None, pinnacle_over=None,
               pinnacle_line=next((x for x, _ in sharp), None),
               model_over=None if model is None else round(model, 4), projection=estimate, best={}, value=None)
    if sharp_line is not None:
        row['pinnacle_over'] = round(sharp[line, 'Over'], 4)
    for side in ('Over', 'Under'):
        offers = [r for r in at if r['side'] == side]
        if not offers:
            continue
        best = max(offers, key=lambda r: (decimal(r['price']), r['quoted_at']))
        row['best'][side.lower()] = dict(price=best['price'], book=best.get('book_label') or best['book'], quoted_at=best['quoted_at'])
        # One book alone is never compared: a lone outlier is usually an error.
        recent = [r for r in offers if fresh(r, now)]
        if sharp_line is None or len({r['book'] for r in recent}) < 2:
            continue
        top = max(recent, key=lambda r: decimal(r['price']))
        worth = (1 - push) * (sharp[line, side] * decimal(top['price']) - 1)
        if MIN_VALUE <= worth <= MAX_VALUE and (row['value'] is None or worth > row['value']['ev']):
            row['value'] = dict(side=side, ev=round(worth, 4), price=top['price'], book=top.get('book_label') or top['book'])
    return row


def projections(root, sport, feed):
    """{event: projected combined score} where the sport's feed states one."""
    if sport == 'NFL':
        return {r['event_id']: r.get('model_mean') for r in read(root, 'docs/nfl/data/latest.json').get('rows') or [] if r.get('market') == 'totals'}
    return {r['event_id']: r['model_mean'] for r in feed.get('rows') or []
            if r.get('market') == 'totals' and r.get('model_mean') is not None and not r.get('model_unsupported_reason')}


def build(root, now, client, kind):
    previous = read(root, OUT)
    today = now.astimezone(EASTERN).date().isoformat()
    earlier = previous.get('totals') or [] if previous.get('decision_date') == today else []
    lines, totals, checked = [], [], []
    for sport, path in FEEDS.items():
        feed = read(root, path)
        games = todays_totals(feed, now)
        current = any(r.get('market') in GAME and fresh(r, now) and (stamp(r.get('commence_time')) or now) > now for r in feed.get('rows') or [])
        # A sport not refreshed since this morning keeps this morning's rows and comparison.
        kept = [r for r in earlier if r['sport'] == sport and stamp(r['commence_time']) > now]
        if not current and kept:
            totals += kept
            continue
        quotes = []
        if current and client:
            found = client.get(f"{SPORTS[sport]['key']}/odds", bookmakers='pinnacle', markets=','.join(GAME), oddsFormat='american', **window(now))
            if isinstance(found, list):
                checked.append(sport)
                quotes = [q for event in found for q in flatten(event, sport)]
        fair = no_vig(quotes)
        sharp = {}
        for q in quotes:
            if identity(q) in fair:
                lines.append(dict(sport=sport, event_id=q['event_id'], market=q['market'], market_std=None, player='', side=q['side'],
                                  line=q['line'], price=q['price'], probability=round(fair[identity(q)], 4), last_update=q['last_update']))
                if q['market'] == 'totals':
                    sharp.setdefault(q['event_id'], {})[q['line'], q['side']] = fair[identity(q)]
        estimate = projections(root, sport, feed)
        totals += [totals_row(sport, event, rows, sharp.get(event, {}), estimate.get(event), now) for event, rows in games.items()]
    return dict(schema_version=1, generated_at=now.isoformat(), decision_date=today, kind=kind, status='recorded' if checked else 'unavailable',
                basis='Pinnacle two-sided prices at the same line, vig removed proportionally', checked_games=sorted(checked), checked_events=[],
                lines=lines, totals=sorted(totals, key=lambda r: (list(FEEDS).index(r['sport']), r['commence_time'], r['game'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['morning', 'afternoon'], default='morning')
    parser.add_argument('--force', action='store_true', help='Run even when this edition is already published')
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    if not args.force and existing_today(ROOT, now, kind=args.kind):
        print(f'The {args.kind} edition is already published; game lines left unchanged.')
        return
    key = os.environ.get('ODDS_API_KEY')
    client = Client(key, CreditBudget(run_cap=20, label='Game lines', tier=CORE)) if key else None
    board = build(ROOT, now, client, args.kind)
    (ROOT / OUT).write_text(json.dumps(board, separators=(',', ':')) + '\n')
    for entry in client.log if client else []:
        if entry.get('error'):
            print(f"::warning::Pinnacle game lines missing for {entry['path']}: {entry['error'][:160]}")
    counts = {s: sum(r['sport'] == s for r in board['totals']) for s in FEEDS}
    print(f"Game lines: Pinnacle checked for {', '.join(board['checked_games']) or 'no sport'}; totals {counts}; "
          f"{sum(r['value'] is not None for r in board['totals'])} price(s) beat Pinnacle")


if __name__ == '__main__':
    main()
