"""Owner email for the morning card and the afternoon picks, grouped by sportsbook: each
pick with a suggested stake, the lowest price that still makes the card, a link to the
book and a link that opens Bet Tracker's form. The afternoon email also lists each morning
pick's 4:30 p.m. price check, and is skipped when it has no new pick and every morning pick
still qualifies.

The morning email goes out as soon as the day's first morning edition is live, finished
or not (from December 10, 2026). An edition whose research did not finish adds its labeled
unreviewed model picks at a reduced stake and an amber banner saying what did not finish;
any edition flags its research notes and sports whose research stopped short. A later
recovery start that publishes a new edition sends a short update only if that edition adds
picks the day's earlier editions lacked (it also names picks it dropped); otherwise it
sends nothing.

It reads the published docs/briefing/morning-card.json (or afternoon-card.json) and, for
updates, the same day's archived morning editions beside it in docs/briefing/cards/. It
never places a bet, changes the card or calls a model. Resend idempotency keys keep it to
one full morning email a day (morning-card-<date>) and one update per edition
(morning-card-update-<edition>), so recovery starts that re-verify a card send nothing again.
Every send honors the recipient's row in public.email_subscriptions
(supabase/email_subscriptions.sql): unsubscribed, or a row that cannot be read, sends
nothing. Without the Resend and Supabase settings it does nothing, like the editorial
notices in scripts/editorial_ideas.py.
"""
import argparse
from datetime import date, datetime, timezone
from html import escape
import json
import math
import os
from pathlib import Path
from urllib.parse import urlencode

import requests

from display_time import EASTERN
from odds_links import for_state, is_state_specific

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / 'docs/briefing/morning-card.json'
CONFIG = ROOT / 'config/morning_email.json'
RESEND = 'https://api.resend.com/emails'
# One subscription covers both emails: unsubscribing stops the afternoon picks too.
LIST = 'morning_card'
EDITIONS = {'morning': dict(card=CARD, name='Morning Card', banner='MORNING CARD'),
            'afternoon': dict(card=ROOT / 'docs/briefing/afternoon-card.json', name='Afternoon Picks',
                              banner='AFTERNOON PICKS')}
SETTINGS = ('RESEND_API_KEY', 'EDITORIAL_NOTIFY_FROM', 'EDITORIAL_NOTIFY_EMAIL',
            'SUPABASE_URL', 'SUPABASE_SERVICE_ROLE_KEY')
# A finished edition. A morning edition is also emailed when research_incomplete; the
# afternoon email waits for a finished one.
FINAL = ('published', 'no_reviewed_candidates')
# Sports whose research stopped short after some reviews: flagged, not an incomplete edition.
STOPPED = {'budget_exhausted': 'the daily research allowance ran out',
           'review_limit_reached': 'the per-run review limit was reached'}
CONFIDENCE = {'high': 'High confidence', 'moderate': 'Moderate confidence'}
# Brand (docs/assets/brand): ink, green and the wordmark's blue ampersand. Text colors
# on white keep at least 4.5:1 contrast.
INK, GREEN, BLUE = '#0f1418', '#22c55e', '#4c6fff'
TEXT, MUTED, LINE, PAGE, PANEL = '#1d2433', '#5b6475', '#e3e7ee', '#eef1f5', '#f6f8fb'
ACCENT = {'high': GREEN, 'moderate': BLUE}
# Unreviewed picks: amber, like the site's cautions; the pill's dark text keeps 4.5:1.
AMBER, AMBER_BG, AMBER_TEXT = '#d97706', '#fde68a', '#5c4400'
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def decimal(price):
    return 1 + price / 100 if price > 0 else 1 - 100 / price


def american(price):
    return f'+{price}' if price > 0 else str(price)


def money(value):
    return f'${value:,.2f}'


def clock(value):
    """'6:10 PM EDT': the Eastern time of an ISO timestamp."""
    t = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if t.tzinfo is None:
        raise ValueError('A source time zone is required for Eastern conversion')
    t = t.astimezone(EASTERN)
    return f"{t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'} {t:%Z}"


def day_label(decision_date, long=False):
    """'Sun, Oct 18', or 'Sunday, October 18', for the card's Eastern decision date."""
    d = date.fromisoformat(decision_date)
    return f'{d:%A}, {d:%B} {d.day}' if long else f'{d:%a}, {d:%b} {d.day}'


def lowest_price(row):
    """The worst American price at which this pick still clears the card's blend floor.

    The card keeps the blend's final chance, expected value and floor at the offered
    price, so the no-push share is recovered from them rather than re-deriving push
    rules by sport: ev = (1 - push) * (final * decimal - 1).
    """
    b = row.get('blend') or {}
    final, ev, floor, price = b.get('final'), b.get('ev'), b.get('threshold'), row.get('price')
    if not all(finite(v) for v in (final, ev, floor, price)) or abs(price) < 100 or not 0 < final < 1:
        return None
    edge = final * decimal(price) - 1
    if ev <= 0 or edge <= 0 or not 0 < ev / edge <= 1 + 1e-9:
        return None
    need = (floor / (ev / edge) + 1) / final
    if need > decimal(price) + 1e-9:
        return None
    # Round toward the bettor: the result itself must still clear the floor.
    if need >= 2:
        return max(100, math.ceil(round((need - 1) * 100, 6)))
    return -math.floor(round(100 / (need - 1), 6))


def stake(price, config, fraction=1.0):
    """Risk at most one unit and try to win at most one unit, so long shots stake less.
    `fraction` scales the unit (unreviewed picks)."""
    unit, step = config['unit_usd'] * fraction, config['stake_step_usd']
    raw = unit if price < 100 else unit * 100 / price
    amount = max(config['min_stake_usd'], round(raw / step) * step)
    return amount, amount * (decimal(price) - 1)


def bet_title(row):
    line = row.get('line')
    line = '' if line is None else f'+{line}' if row.get('market') == 'spreads' and line > 0 else str(line)
    side = str(row.get('side') or '')
    return ' '.join(v for v in (row.get('player'), side[:1].upper() + side[1:], line,
                                str(row.get('market_label') or '').lower()) if v)


def review_label(row):
    return str(row.get('review') or '').replace(' · human review needed', '').replace(' · analyst review needed', '')


def book_link(row, config, states):
    """The book button for a reader who bets in `states` (the first is home): the book's
    own link to the bet or the game when the feed has one (scripts/odds_links.py), else
    the book's site. A state-specific link also offers the reader's other states."""
    book = row.get('book_label') or row.get('book')
    raw, level = row.get('bet_link'), row.get('bet_link_level')
    url = for_state(raw, states[0] if states else None)
    if url:
        others = [(s.upper(), for_state(raw, s)) for s in states[1:]] if is_state_specific(raw) else []
        return dict(url=url, level=level, label=f"Open {'bet' if level == 'bet' else 'game'} at {book}",
                    alternates=[(s, u) for s, u in others if u])
    site = config['books'].get(row.get('book'))
    return dict(url=site, level='site' if site else None, label=f'Open {book}', alternates=[])


def reader_states(setting, decision_date):
    """A reader's states for this card, the one they bet from first: a plain list, or
    {'weekdays': [...], 'weekends': [...]} chosen by the card's Eastern date."""
    if isinstance(setting, dict):
        weekend = date.fromisoformat(decision_date).weekday() >= 5
        setting = setting.get('weekends' if weekend else 'weekdays')
    return [s for s in setting or [] if isinstance(s, str)]


def bet_key(row):
    """The bet itself, whatever book or price quotes it: sport, game, market, player, side
    and line. A later edition quoting the same bet elsewhere is not a new pick."""
    line = row.get('line', row.get('point'))
    return (str(row.get('sport') or ''), str(row.get('game_id') or row.get('event_id') or row.get('game') or ''),
            str(row.get('market') or row.get('market_label') or '').lower(), str(row.get('player') or ''),
            str(row.get('side') or '').lower(), float(line) if finite(line) else None)


def incomplete(card):
    """A morning edition whose research did not finish."""
    return card.get('kind') != 'afternoon' and card.get('status') == 'research_incomplete'


def unreviewed_rows(card):
    """An incomplete edition's labeled model-only picks (scripts/morning_card.py)."""
    return [r for r in card.get('unreviewed') or [] if isinstance(r, dict) and r.get('unreviewed') is True] if incomplete(card) else []


def picks(card, config, states=None):
    """What each email entry shows, for a reader who bets in `states`: the card's picks in
    card order, then an incomplete edition's unreviewed picks. Today there is one reader
    and config['states'] holds theirs (DC on weekdays, MD on weekends)."""
    states = reader_states(config.get('states'), card['decision_date']) if states is None else states
    reviewed, extra = card.get('rows') or [], unreviewed_rows(card)
    games = {}
    for row in reviewed + extra:
        group = row.get('exposure_group') or f"{row.get('sport')}:{row.get('game_id')}"
        games[group] = games.get(group, 0) + 1
    out = []
    for unreviewed, rows in ((False, reviewed), (True, extra)):
        for index, row in enumerate(rows):
            out.append(entry(card, config, states, row, index, len(rows), unreviewed, games))
    return out


def entry(card, config, states, row, index, total, unreviewed, games):
    """One pick as the email shows it. An unreviewed pick has no review or open checks,
    a reduced stake, and its "I placed this" link names its place in the unreviewed list."""
    price = row['price']
    amount, win = stake(price, config, config.get('unreviewed_stake_fraction', 0.5) if unreviewed else 1.0)
    group = row.get('exposure_group') or f"{row.get('sport')}:{row.get('game_id')}"
    checks = [] if unreviewed else (row.get('qualitative_review') or {}).get('open_checks') or []
    level = (row.get('blend') or {}).get('confidence')
    link = {'edition': card['edition_id'], 'unreviewed' if unreviewed else 'pick': index, 'stake': f'{amount:.2f}'}
    return dict(
        key=bet_key(row), index=index, unreviewed=unreviewed, number=f'U{index + 1}' if unreviewed else str(index + 1),
        label=f"{'Unreviewed pick' if unreviewed else 'Pick'} {index + 1} of {total}",
        sport=row.get('sport'), game=row.get('game'), starts=clock(row['commence_time']),
        start_at=row['commence_time'], title=bet_title(row), price=american(price),
        book=row.get('book_label') or row.get('book'), book_key=row.get('book') or row.get('book_label'),
        link=book_link(row, config, states),
        lowest=lowest_price(row), stake=amount, to_win=win, level=level, confidence=CONFIDENCE.get(level),
        review='' if unreviewed else review_label(row), quoted=clock(row['quoted_at']),
        checks=[c for c in checks if isinstance(c, str)][:config['open_checks_shown']],
        shared_game=games[group] > 1,
        track_url=config['site'] + '/briefing/?' + urlencode(link) + '#daily-picks')


def by_book(entries):
    """The picks grouped by sportsbook, so each book's bets can be placed in one sitting:
    the book with the most picks first (then the earliest start, then the name), and
    card order within a book, reviewed picks before unreviewed ones. Pick numbers stay
    the card's."""
    groups = {}
    for e in entries:
        groups.setdefault(e['book_key'], []).append(e)
    out = [dict(key=key, book=items[0]['book'], entries=items, stake=sum(e['stake'] for e in items),
                first=min(items, key=lambda e: e['start_at'])) for key, items in groups.items()]
    return sorted(out, key=lambda g: (-len(g['entries']), g['first']['start_at'], str(g['book']).lower()))


def book_line(group):
    """'FanDuel · 2 picks · $8.50 total stake', with '(1 unreviewed)' when there are any."""
    return f"{group['book']} · {count_text(group['entries'])} · {money(group['stake'])} total stake"


def count_text(entries):
    """'3 picks', or '3 picks (1 unreviewed)'."""
    n, u = len(entries), sum(e['unreviewed'] for e in entries)
    return f"{n} pick{'s' if n != 1 else ''}" + (f' ({u} unreviewed)' if u else '')


def edition(card):
    return EDITIONS['afternoon' if card.get('kind') == 'afternoon' else 'morning']


def subject(card, entries, test=False, update=None):
    n, name = len(entries), edition(card)['name']
    if update:
        u = sum(e['unreviewed'] for e in entries)
        parts = ([f"{n - u} new pick{'s' if n - u != 1 else ''}"] if n - u else []) + ([f'{u} unreviewed'] if u else [])
        return ('[Test] ' if test else '') + f"{name} update · {day_label(card['decision_date'])} · " + ' + '.join(parts)
    if incomplete(card):
        u = sum(e['unreviewed'] for e in entries)
        picks_text = f"{n - u} pick{'s' if n - u != 1 else ''}" + (f' + {u} unreviewed' if u else '')
        return ('[Test] ' if test else '') + f"{name} · {day_label(card['decision_date'])} · " + (
            f'{picks_text} · research incomplete' if n else 'Research incomplete, no picks')
    empty = 'Morning price check' if card.get('kind') == 'afternoon' else 'No picks today'
    body = (f"{name} · {day_label(card['decision_date'])} · {n} {'new ' if card.get('kind') == 'afternoon' else ''}pick{'s' if n != 1 else ''}" if n
            else f"{name} · {day_label(card['decision_date'])} · {empty}")
    return ('[Test] ' if test else '') + body


def check_text(c):
    """One morning pick at the afternoon's prices, as the page words it."""
    offer = f"{american(c['price'])} at {c['book_label']}" if finite(c.get('price')) else ''
    ev = f"{100 * c['ev']:+.1f}%" if finite(c.get('ev')) else ''
    return {'qualifies': f'Still a pick at {offer} ({ev} after blending).',
            'below_threshold': f'No longer a pick: {offer} gives {ev} after blending'
                               + (f"; needs {american(c['min_price'])} or better." if finite(c.get('min_price')) else '.'),
            'model_below_market': f'No longer a pick: the market now rates this side above the model. Best {offer}.',
            'thin_market': f'Not rechecked: fewer than two books post this line now. Best {offer}.',
            'no_model': f'Not rechecked: no current model estimate. Best {offer}.',
            'line_moved': 'Line moved: this line is no longer offered (now '
                          + ', '.join(str(v) for v in c.get('lines') or []) + ').',
            'not_offered': 'No longer offered at the books we follow.'}.get(c.get('status'), '')


def checks(card):
    """The afternoon card's price check of each morning pick, for display."""
    return [dict(title=bet_title(c['pick']), sport=c['pick']['sport'], game=c['pick']['game'],
                 ok=c.get('status') == 'qualifies', text=check_text(c))
            for c in card.get('price_check') or [] if isinstance(c.get('pick'), dict)]


def preheader(entries, card=None, update=None):
    """The inbox preview line."""
    if not entries and (card or {}).get('kind') == 'afternoon':
        changed = sum(not c['ok'] for c in checks(card))
        return f"No new picks · {changed} morning pick{'s' if changed != 1 else ''} no longer qualif{'y' if changed != 1 else 'ies'}"
    if not entries:
        return 'Research did not finish; nothing was ready to bet.' if incomplete(card or {}) else 'No reviewed offer cleared today’s card.'
    first = min(entries, key=lambda e: e['start_at'])
    total = sum(e['stake'] for e in entries)
    books = len(by_book(entries))
    return (('Update · ' if update else 'Research incomplete · ' if incomplete(card or {}) else '')
            + f"{count_text(entries)} · first start {first['starts']} · "
            f"{money(total)} total stake · {books} book{'s' if books != 1 else ''}")


def flags(card):
    """Anything about this edition's research worth knowing before betting, as (issues,
    others): what did not finish (research.issues), then the card's research notes and
    sports whose research stopped short after some reviews (the daily allowance or the
    per-run review limit), which leave candidates unreviewed without making the edition
    incomplete."""
    research = card.get('research') or {}
    issues = [i for i in research.get('issues') or [] if isinstance(i, str)]
    others = [n for n in research.get('notes') or [] if isinstance(n, str)]
    for sport, s in sorted((research.get('sports') or {}).items()):
        if not isinstance(s, dict):
            continue
        done, total, pending = (s.get(k) for k in ('reviewed_count', 'candidate_count', 'pending_count'))
        reason = STOPPED.get(s.get('review_status'))
        if reason and all(isinstance(v, int) and not isinstance(v, bool) for v in (done, total, pending)) and done and pending:
            others.append(f'{sport}: {reason} after {done} of {total} candidates; the other {pending} were not reviewed')
    return issues, others


def eastern_label(hhmm):
    """'08:35' -> '8:35 a.m.'"""
    h, m = (int(v) for v in hhmm.split(':'))
    return f"{h % 12 or 12}:{m:02} {'a.m.' if h < 12 else 'p.m.'}"


def banner(card, entries, config=None, update=None):
    """The box above the picks, as (title, lines), or None: an update's changes, an
    incomplete edition's unfinished research, or a finished edition's flags."""
    config = config or {}
    issues, others = flags(card)
    if update:
        n = len(entries)
        lines = [f"A later morning start added {n} pick{'s' if n != 1 else ''} to today's card. "
                 "Picks from your earlier email are not repeated here; the full card is on the site."]
        if update.get('dropped'):
            lines.append('No longer on the card since your earlier email: ' + '; '.join(update['dropped']) + '.')
        if issues:
            lines.append('Research still did not finish: ' + '; '.join(issues) + '.')
        if others:
            lines.append('Heads up: ' + '; '.join(others) + '.')
        return "Update to today's card", lines
    if incomplete(card):
        reviewed = sum(not e['unreviewed'] for e in entries)
        sports = sorted({e['sport'] for e in entries if e['unreviewed']})
        lines = ['Research did not finish, so these are the picks that were ready when the card published.',
                 (f"{reviewed} pick{'s' if reviewed != 1 else ''} passed research as usual. " if reviewed else 'No pick passed research. ')
                 + (f"Unreviewed picks are the model's best bets in {' and '.join(sports)}, where research did not finish: "
                    'no news, injury or price review, so they carry half the usual stake.' if sports else
                    'No unreviewed model picks were available.')]
        if issues:
            lines.append('What did not finish: ' + '; '.join(issues) + '.')
        last = config.get('last_start_et')
        if isinstance(last, str) and clock_et(card['published_at']) < last:
            lines.append(f'Morning retries keep working on it until the {eastern_label(last)} start. '
                         'If one adds picks, you will get a short update email.')
        if others:
            lines.append('Heads up: ' + '; '.join(others) + '.')
        return 'Research incomplete', lines
    if others and card.get('kind') != 'afternoon':
        return 'Heads up', [f + '.' for f in others]
    return None


def clock_et(value):
    """'07:31': the Eastern 24-hour clock of an ISO timestamp, for comparing with config times."""
    return datetime.fromisoformat(str(value).replace('Z', '+00:00')).astimezone(EASTERN).strftime('%H:%M')


def notes(card):
    if card.get('kind') == 'afternoon':
        return ['New picks from the 4:30 p.m. prices; markets already on the morning card are left out. '
                'Bet only at the min price or better.' if card.get('rows') else
                'No new pick cleared this afternoon. The morning picks above were checked at the 4:30 p.m. prices.',
                'Experimental model and research. Analysis, not a guarantee. Bet responsibly.']
    if incomplete(card):
        return (['Prices are from the morning card and move during the day. Bet only at the min price or better.']
                if card.get('rows') or unreviewed_rows(card) else []) + [
                'Experimental model and research. Analysis, not a guarantee. Bet responsibly.']
    if card.get('rows'):
        return ['Prices are from the morning card and move during the day. Bet only at the min price or better; '
                'below it the pick no longer clears the card.',
                'Experimental model and research. Analysis, not a guarantee. Bet responsibly.']
    return ['Research finished and no reviewed offer cleared the card. We would rather show nothing than force a pick.',
            'Analysis, not a guarantee. Bet responsibly.']


def text_body(card, entries, config, unsubscribe, test=False, update=None):
    lines = []
    if test:
        lines += [f"TEST SEND of the {day_label(card['decision_date'])} card.", '']
    lines += [f"FOURTH & VALUE · {edition(card)['banner']}" + (' UPDATE' if update else ''),
              f"{day_label(card['decision_date'], long=True)} · published {clock(card['published_at'])}", '']
    box = banner(card, entries, config, update)
    if box:
        lines += [box[0].upper()] + box[1] + ['']
    groups = by_book(entries)
    if entries:
        lines += [preheader(entries, card, update),
                  'By book: ' + ' · '.join(f"{g['book']} {len(g['entries'])} ({money(g['stake'])})" for g in groups), '']
    if checks(card):
        lines += ['MORNING PICKS AT 4:30 P.M.'] + [f"- {c['title']} ({c['sport']}): {c['text']}" for c in checks(card)] + ['']
    for g in groups:
        lines += [f"== {book_line(g).upper()} ==", '']
        for e in g['entries']:
            lines += [f"{e['number']}. {'UNREVIEWED · ' if e['unreviewed'] else ''}{e['title']}",
                      f"   {e['sport']} · {e['game']} · starts {e['starts']}",
                      f"   {e['price']} at {e['book']} (quoted {e['quoted']})"
                      + (f" · min price {american(e['lowest'])} or better" if e['lowest'] else ''),
                      f"   Suggested stake {money(e['stake'])} to win {money(e['to_win'])}",
                      '   ' + ('Unreviewed model pick: no news, injury or price review' if e['unreviewed']
                               else ' · '.join(v for v in (e['confidence'], e['review']) if v))]
            if e['shared_game']:
                lines.append('   Shares a game with another pick; they are not independent.')
            lines += [f'   Before you bet: {c}' for c in e['checks']]
            if e['link']['url']:
                lines.append(f"   {e['link']['label']}: {e['link']['url']}")
            lines += [f'   {state} link: {url}' for state, url in e['link']['alternates']]
            lines += [f"   I placed this: {e['track_url']}", '']
    lines += notes(card)
    lines += ['', f"Full card and research: {config['site']}/briefing/#daily-picks",
              f"Responsible play: {config['site']}/terms.html#responsible-play",
              'U.S. gambling support: call or text 1-800-MY-RESET.', '',
              'You receive this because this address is subscribed to the Fourth & Value Morning Card and its afternoon picks.',
              f'Unsubscribe: {unsubscribe}']
    return '\n'.join(lines) + '\n'


# ---- HTML: table layout and inline styles, which every major email app renders ----

def p(text, style=''):
    return f'<p style="margin:0;{style}">{text}</p>'


def button(url, label, primary):
    colors = (f'background:{GREEN};color:{INK};border:1px solid {GREEN};' if primary
              else f'background:#ffffff;color:{INK};border:1px solid {INK};')
    # Inline blocks, not table cells, so a long label moves to its own line on a phone.
    return (f'<a href="{escape(url)}" style="{colors}display:inline-block;margin:0 8px 8px 0;'
            f'padding:11px 14px;border-radius:8px;font:700 14px/1 {FONT};white-space:nowrap;text-decoration:none">'
            f'{escape(label)}</a>')


def stat(label, value, detail):
    return (f'<td valign="top" width="33%" style="padding:10px 10px 10px 0">'
            + p(escape(label), f'font:700 11px/1.4 {FONT};letter-spacing:.06em;text-transform:uppercase;color:{MUTED}')
            + p(escape(value), f'font:800 21px/1.3 {FONT};color:{TEXT}')
            + p(escape(detail), f'font:400 13px/1.4 {FONT};color:{MUTED}') + '</td>')


def pick_html(e):
    accent = AMBER if e['unreviewed'] else ACCENT.get(e['level'], LINE)
    pill = (f'<span style="display:inline-block;padding:3px 9px;border-radius:999px;background:{AMBER_BG};'
            f'color:{AMBER_TEXT};font:700 12px/1.4 {FONT}">Unreviewed</span> ' if e['unreviewed'] else
            f'<span style="display:inline-block;padding:3px 9px;border-radius:999px;background:{accent};'
            f'color:{INK if e["level"] == "high" else "#ffffff"};font:700 12px/1.4 {FONT}">{escape(e["confidence"])}</span> '
            if e['confidence'] else '')
    review = 'Model pick only: no news, injury or price review.' if e['unreviewed'] else e['review']
    checks = ''.join(f'<li style="margin:0 0 4px">{escape(c)}</li>' for c in e['checks'])
    return (
        f'<tr><td style="padding:0 24px 14px;background:#ffffff">'
        f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" '
        f'style="border:1px solid {LINE};border-left:4px solid {accent};border-radius:10px;border-collapse:separate">'
        f'<tr><td style="padding:16px 18px">'
        + p(f'<span style="font-weight:700;color:{AMBER_TEXT if e["unreviewed"] else TEXT}">{escape(e["label"])}</span> · '
            f'{escape(e["sport"])} · {escape(e["game"])} · {escape(e["starts"])}',
            f'font:400 13px/1.5 {FONT};color:{MUTED}')
        + p(escape(e['title']), f'padding:4px 0 2px;font:700 19px/1.35 {FONT};color:{TEXT}')
        + '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0"><tr>'
        + stat('Price', e['price'], f"{e['book']} · {e['quoted']}")
        + stat('Min price', american(e['lowest']) if e['lowest'] else '—', 'or better' if e['lowest'] else 'not available')
        + stat('Stake', money(e['stake']), f"to win {money(e['to_win'])}")
        + '</tr></table>'
        + (p(pill + f'<span style="color:{TEXT}">{escape(review)}</span>', f'padding-top:2px;font:400 14px/1.6 {FONT}')
           if pill or review else '')
        + (p('Shares a game with another pick; they are not independent.',
             f'padding-top:8px;font:400 14px/1.5 {FONT};color:#8a5a00') if e['shared_game'] else '')
        + ((p('Before you bet', f'padding-top:12px;font:700 14px/1.5 {FONT};color:{TEXT}')
            + f'<ul style="margin:4px 0 0;padding-left:20px;font:400 14px/1.5 {FONT};color:#3a4252">{checks}</ul>')
           if checks else '')
        + '<div style="padding-top:12px">'
        + (button(e['link']['url'], e['link']['label'], True) if e['link']['url'] else '')
        + button(e['track_url'], 'I placed this', not e['link']['url'])
        + '</div>'
        + (p('Betting from ' + ' or '.join(escape(s) for s, _ in e['link']['alternates']) + '? '
             + ' · '.join(f'<a href="{escape(u)}" style="color:#0b6fa4">Open the {escape(s)} link</a>'
                          for s, u in e['link']['alternates']), f'font:400 13px/1.5 {FONT};color:{MUTED}')
           if e['link']['alternates'] else '')
        + '</td></tr></table></td></tr>')


def book_html(group):
    """The heading above one book's picks."""
    return (f'<tr><td style="padding:6px 24px 12px;background:#ffffff">'
            + p(escape(group['book']), f'padding-bottom:6px;border-bottom:2px solid {INK};font:800 18px/1.3 {FONT};color:{TEXT}')
            + p(f"{escape(count_text(group['entries']))} · {escape(money(group['stake']))} total stake · "
                f"first start {escape(group['first']['starts'])}", f'padding-top:6px;font:400 13px/1.5 {FONT};color:{MUTED}')
            + '</td></tr>')


def html_body(card, entries, config, unsubscribe, test=False, update=None):
    site, e_ = config['site'], escape
    link = 'color:#cfd6e0;text-decoration:underline'
    total = sum(e['stake'] for e in entries)
    first = min(entries, key=lambda e: e['start_at'])['starts'] if entries else None
    summary = ''
    if entries:
        summary = ('<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="margin-top:16px"><tr>'
                   + ''.join(f'<td width="50%" style="padding:0 {pad}px 0 0"><table role="presentation" width="100%" '
                             f'cellpadding="0" cellspacing="0" border="0"><tr><td style="background:{PANEL};border-radius:8px;padding:10px 12px">'
                             + p(e_(label), f'font:700 11px/1.4 {FONT};letter-spacing:.06em;text-transform:uppercase;color:{MUTED}')
                             + p(e_(value), f'font:800 18px/1.3 {FONT};color:{TEXT}') + '</td></tr></table></td>'
                             for label, value, pad in (('Total stake', money(total), 8), ('First start', first, 0)))
                   + '</tr></table>'
                   + '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="margin-top:8px">'
                   f'<tr><td style="background:{PANEL};border-radius:8px;padding:10px 12px">'
                   + p('By book', f'font:700 11px/1.4 {FONT};letter-spacing:.06em;text-transform:uppercase;color:{MUTED}')
                   + ''.join(p(f'<span style="font-weight:700;color:{TEXT}">{e_(g["book"])}</span> · '
                               f'{e_(count_text(g["entries"]))} · {e_(money(g["stake"]))}',
                               f'padding-top:2px;font:400 15px/1.5 {FONT};color:{MUTED}') for g in by_book(entries))
                   + '</td></tr></table>')
    top = (f'<tr><td style="padding:10px 24px;background:#fff4d6;color:#5c4400;font:600 14px/1.5 {FONT}">'
           f'Test send of the {e_(day_label(card["decision_date"]))} card.</td></tr>' if test else '')
    box = banner(card, entries, config, update)
    if box:
        title, notice = box
        top += (f'<tr><td style="padding:14px 24px;background:{AMBER_BG};border-left:4px solid {AMBER}">'
                + p(e_(title), f'font:800 15px/1.4 {FONT};color:{AMBER_TEXT}')
                + ''.join(p(e_(line), f'padding-top:4px;font:400 14px/1.5 {FONT};color:{AMBER_TEXT}') for line in notice)
                + '</td></tr>')
    count = len(entries)
    later = card.get('kind') == 'afternoon'
    headline = ('Update · ' + count_text(entries) if update else count_text(entries) if count and incomplete(card)
                else 'Research incomplete' if incomplete(card)
                else f'{count} {"new " if later else ""}pick{"s" if count != 1 else ""}' if count
                else 'No new picks' if later else 'No picks today')
    morning = ''
    if checks(card):
        morning = (f'<tr><td style="background:#ffffff;padding:0 24px 16px">'
                   + p('Morning picks at 4:30 p.m.', f'font:700 15px/1.5 {FONT};color:{TEXT}')
                   + ''.join(p(f'<span style="font-weight:700;color:{TEXT}">{e_(c["title"])}</span> · {e_(c["sport"])} · '
                               f'<span style="color:{"#1c6b3a" if c["ok"] else "#8a5a00"}">{e_(c["text"])}</span>',
                               f'padding-top:6px;font:400 14px/1.5 {FONT};color:{MUTED}') for c in checks(card))
                   + '</td></tr>')
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light"><meta name="supported-color-schemes" content="light">'
        f'<title>{e_(subject(card, entries, test, update))}</title></head>'
        f'<body style="margin:0;padding:0;background:{PAGE}">'
        f'<div style="display:none;max-height:0;overflow:hidden;opacity:0;color:transparent">{e_(preheader(entries, card, update))}'
        + '&#847;&zwnj;&nbsp;' * 60 + '</div>'
        f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="background:{PAGE}">'
        '<tr><td align="center" style="padding:24px 12px">'
        '<table role="presentation" width="600" cellpadding="0" cellspacing="0" border="0" style="width:100%;max-width:600px">'
        # Header: the FV monogram and wordmark from the site's brand, in text so it shows with images off.
        f'<tr><td style="background:{INK};border-radius:12px 12px 0 0;padding:18px 24px">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0"><tr>'
        f'<td width="44" valign="middle"><table role="presentation" cellpadding="0" cellspacing="0" border="0"><tr>'
        f'<td width="36" height="36" align="center" valign="middle" style="background:{GREEN};border-radius:8px;'
        f'font:800 15px/36px {FONT};color:{INK}">FV</td></tr></table></td>'
        f'<td valign="middle" style="font:700 20px/1.2 {FONT};color:#ffffff">Fourth <span style="color:{BLUE}">&amp;</span> '
        f'<span style="color:{GREEN}">Value</span></td>'
        f'<td align="right" valign="middle" style="padding-left:12px;font:700 11px/1.2 {FONT};letter-spacing:.12em;color:#9aa4b2">{edition(card)["banner"]}'
        + (' UPDATE' if update else '') + '</td>'
        '</tr></table></td></tr>'
        + top
        + f'<tr><td style="background:#ffffff;padding:24px 24px 18px">'
        + p(e_(day_label(card['decision_date'], long=True)), f'font:800 26px/1.25 {FONT};color:{TEXT}')
        + p(f'{e_(headline)} · published {e_(clock(card["published_at"]))}', f'padding-top:4px;font:400 15px/1.5 {FONT};color:{MUTED}')
        + summary + '</td></tr>'
        + morning
        + ''.join(book_html(g) + ''.join(pick_html(e) for e in g['entries']) for g in by_book(entries))
        + f'<tr><td style="background:#ffffff;padding:4px 24px 22px">'
        + ''.join(p(e_(n), f'padding-top:8px;font:400 14px/1.55 {FONT};color:#3a4252') for n in notes(card))
        + '</td></tr>'
        # Footer: links, support line and the unsubscribe link.
        + f'<tr><td style="background:{INK};border-radius:0 0 12px 12px;padding:20px 24px;font:400 13px/1.6 {FONT};color:#cfd6e0">'
        + p(f'<a href="{e_(site)}/briefing/#daily-picks" style="{link}">Full card and research</a> · '
            f'<a href="{e_(site)}/research/daily-process.html" style="{link}">How picks are chosen</a> · '
            f'<a href="{e_(site)}/tracking/" style="{link}">Bet Tracker</a>')
        + p(f'U.S. gambling support: call or text <a href="tel:+18006973738" style="{link}">1-800-MY-RESET</a> · '
            f'<a href="{e_(site)}/terms.html#responsible-play" style="{link}">Responsible play</a>', 'padding-top:10px')
        + p('You receive this because this address is subscribed to the Fourth &amp; Value Morning Card and its afternoon picks. '
            f'<a href="{e_(unsubscribe)}" style="{link}">Unsubscribe</a>', 'padding-top:10px')
        + p(f'Fourth &amp; Value · <a href="{e_(site)}" style="{link}">fourthandvalue.com</a>', 'padding-top:10px;color:#9aa4b2')
        + '</td></tr></table></td></tr></table></body></html>')


def link_summary(entries):
    """For the run log, never the recipient: how far each pick's book button goes."""
    names = dict(bet='bet slip', market='market page', event='game page', site="book's site", none='no link')
    counts = {}
    for e in entries:
        level = e['link']['level'] or 'none'
        counts[level] = counts.get(level, 0) + 1
    return 'Book buttons: ' + (', '.join(f'{names[k]} {n}' for k, n in counts.items()) if counts else 'no picks')


def unsubscribe_url(config, token):
    return f"{config['site']}/email/unsubscribe.html?" + urlencode(dict(token=token))


def message(card, config, unsubscribe, test=False, update=None):
    """The email for this card, or with `update` (from `changes`) only the picks it adds."""
    entries = picks(card, config)
    if update:
        entries = [e for e in entries if e['key'] in update['new']]
    return dict(subject=subject(card, entries, test, update), html=html_body(card, entries, config, unsubscribe, test, update),
                text=text_body(card, entries, config, unsubscribe, test, update),
                headers={'List-Unsubscribe': f'<{unsubscribe}>'})


def when(value):
    return datetime.fromisoformat(str(value).replace('Z', '+00:00'))


def earlier_editions(card, cards):
    """Today's other morning editions published before this one, from the dated archive
    (docs/briefing/cards/), oldest first. Unreadable files are skipped."""
    out = []
    for path in sorted(Path(cards).glob(f"{card['decision_date']}-*.json")):
        try:
            other = json.loads(path.read_text())
            if (other.get('kind') == 'morning' and other.get('decision_date') == card['decision_date']
                    and other.get('edition_id') != card['edition_id'] and when(other['published_at']) < when(card['published_at'])):
                out.append(other)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return sorted(out, key=lambda c: when(c['published_at']))


def emailed(card):
    """The picks an edition's email carries: its rows, plus unreviewed picks when incomplete."""
    return [r for r in (card.get('rows') or []) + unreviewed_rows(card) if isinstance(r, dict)]


def changes(card, earlier):
    """What this edition changes against the day's earlier editions: the bets none of them
    carried (keys), and the titles of earlier bets this one no longer carries."""
    before = {}
    for other in earlier:
        for r in emailed(other):
            before[bet_key(r)] = bet_title(r)
    now = {bet_key(r) for r in emailed(card)}
    return dict(new=now - set(before), dropped=[title for key, title in before.items() if key not in now])


def skip_reason(card, now, expected=None, kind='morning'):
    """Why this card is not today's edition of this kind to send, or None to send it.
    A morning edition is sent even when its research did not finish; an afternoon edition
    only when finished."""
    if expected and card.get('edition_id') != expected:
        return 'edition_mismatch'
    if card.get('schema_version') != 1 or card.get('kind') != kind:
        return 'not_a_morning_edition' if kind == 'morning' else 'not_an_afternoon_edition'
    if not isinstance(card.get('edition_id'), str) or not card['edition_id']:
        return 'no_edition_id'
    if card.get('status') not in FINAL and not (kind == 'morning' and incomplete(card)):
        return 'edition_not_final'
    if card.get('decision_date') != now.astimezone(EASTERN).date().isoformat():
        return 'not_today'
    # The afternoon email is for new picks or a morning pick that stopped qualifying.
    if kind == 'afternoon' and not card.get('rows') and all(c['ok'] for c in checks(card)):
        return 'nothing_new'
    return None


def subscription(env, recipient, http=requests):
    """The recipient's Morning Card row, created subscribed on first use. Service role."""
    base = env['SUPABASE_URL'].rstrip('/') + '/rest/v1/email_subscriptions'
    key = env['SUPABASE_SERVICE_ROLE_KEY']
    headers = {'apikey': key, 'Authorization': 'Bearer ' + key}
    email = recipient.strip().lower()
    for _ in range(2):
        response = http.get(base, headers=headers, timeout=20,
                            params={'list': 'eq.' + LIST, 'email': 'eq.' + email, 'select': 'token,subscribed'})
        if not response.ok:
            raise RuntimeError(f'Subscription check HTTP {response.status_code}')
        rows = response.json()
        if rows:
            return rows[0]
        response = http.post(base, headers={**headers, 'Prefer': 'return=representation'}, timeout=20,
                             json={'list': LIST, 'email': email})
        if response.status_code == 409:
            continue  # created by a concurrent start; read it
        if not response.ok:
            raise RuntimeError(f'Subscription create HTTP {response.status_code}')
        return response.json()[0]
    raise RuntimeError('Subscription row unavailable')


def send(mail, key, env, post=requests.post):
    """Send through Resend once per key. The recipient address is never printed."""
    response = post(RESEND, headers={'Authorization': 'Bearer ' + env['RESEND_API_KEY'], 'Idempotency-Key': key},
                    json={'from': env['EDITORIAL_NOTIFY_FROM'], 'to': [env['EDITORIAL_NOTIFY_EMAIL']], **mail}, timeout=30)
    # 409: this key was already used (sent, or a concurrent send in flight).
    if response.status_code == 409:
        return 'already_sent'
    if not response.ok:
        raise RuntimeError(f'Morning email HTTP {response.status_code}')
    return 'sent'


def run(now, *, card_path=None, config_path=CONFIG, expected=None, test=False, preview=None, env=None,
        post=requests.post, http=requests, kind='morning'):
    env = os.environ if env is None else env
    card_path = Path(card_path or EDITIONS[kind]['card'])
    card = json.loads(card_path.read_text())
    config = json.loads(Path(config_path).read_text())
    reason = None if test else skip_reason(card, now, expected, kind)
    if reason:
        return reason
    if preview:
        Path(preview).write_text(message(card, config, unsubscribe_url(config, 'preview'), test)['html'])
        return 'previewed'
    if not all(env.get(name) for name in SETTINGS):
        return 'not_configured'
    # An unsubscribe must hold: a row that cannot be read sends nothing.
    row = subscription(env, env['EDITORIAL_NOTIFY_EMAIL'], http)
    if row.get('subscribed') is not True:
        return 'unsubscribed'
    unsubscribe = unsubscribe_url(config, row['token'])
    mail = message(card, config, unsubscribe, test)
    print(link_summary(picks(card, config)))
    prefix = 'afternoon-picks' if kind == 'afternoon' else 'morning-card'
    if test:
        return send(mail, f"{prefix}-test-{card.get('edition_id')}-{now:%Y%m%d%H%M}", env, post)
    if kind == 'afternoon':
        return send(mail, f"{prefix}-{card['edition_id']}", env, post)
    # One full morning email a day, from the first edition that goes live, finished or not.
    # Resend answers this key again with 409 once it carried an earlier edition (a
    # different payload); re-verifying the same edition replays it and sends nothing.
    status = send(mail, f"{prefix}-{card['decision_date']}", env, post)
    earlier = earlier_editions(card, card_path.parent / 'cards')
    if status == 'sent' or not earlier:
        return status
    # A later start published a new edition: a short update, only for picks it adds.
    update = changes(card, earlier)
    if not update['new']:
        return 'no_new_picks'
    print(link_summary([e for e in picks(card, config) if e['key'] in update['new']]))
    sent = send(message(card, config, unsubscribe, update=update), f"{prefix}-update-{card['edition_id']}", env, post)
    return 'update_sent' if sent == 'sent' else sent


MESSAGES = {
    # Resend answers a repeat of the same key with the original result and sends nothing.
    'sent': 'Morning card email accepted by Resend (a repeat for this edition is not resent).',
    'already_sent': 'Morning card email for this edition was already sent.',
    'not_configured': 'Morning email not configured (needs ' + ', '.join(SETTINGS) + '); nothing sent.',
    'unsubscribed': 'The recipient unsubscribed from the Morning Card email; nothing sent.',
    'previewed': 'Preview written; nothing sent.',
    'edition_mismatch': 'The card on disk is not the verified edition; nothing sent.',
    'not_a_morning_edition': 'Not a morning edition; nothing sent.',
    'not_an_afternoon_edition': 'Not an afternoon edition; nothing sent.',
    'nothing_new': 'No new afternoon pick and every morning pick still qualifies; nothing sent.',
    'no_edition_id': 'The card has no edition id; nothing sent.',
    'edition_not_final': 'Research is incomplete; the afternoon email waits for a finished edition.',
    'update_sent': 'A later edition added picks; the update email was accepted by Resend (once per edition).',
    'no_new_picks': "Today's morning email already went out and this edition adds no picks; nothing sent.",
    'not_today': "The card is not today's; nothing sent.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', help='only send if the card is this verified edition')
    parser.add_argument('--test', action='store_true', help='send the current card now, labeled as a test')
    parser.add_argument('--preview', metavar='HTML', help='write the email to a file instead of sending it')
    parser.add_argument('--kind', choices=sorted(EDITIONS), default='morning', help='which edition to email')
    args = parser.parse_args()
    try:
        status = run(datetime.now(timezone.utc), expected=args.edition, test=args.test, preview=args.preview, kind=args.kind)
    except (RuntimeError, requests.RequestException, ValueError, KeyError) as error:
        raise SystemExit(f'Morning email failed: {error}. The card is published; nothing else changed.')
    # A test send exists to prove the setup, so anything short of a send fails it.
    if args.test and status in ('not_configured', 'unsubscribed'):
        raise SystemExit(MESSAGES[status])
    print(MESSAGES[status])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
