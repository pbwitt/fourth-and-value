"""Owner email for the morning card and the afternoon picks, grouped by sportsbook: each
pick with a suggested stake, the lowest price that still makes the card, a link to the
book and a link that opens Bet Tracker's form. The afternoon email also lists each morning
pick's 4:30 p.m. price check, and is skipped when it has no new pick and every morning pick
still qualifies.

A morning edition whose research did not finish is emailed once, from the last recovery
start (config 'incomplete_after_et', 8:35 a.m. ET): the reviewed picks as usual, plus the
edition's labeled unreviewed model picks at a reduced stake and a banner saying what did
not finish. Earlier starts leave it for recovery.

It also lists today's AHL prices worth a look (docs/ahl/data/latest.json, when checked in the
last three hours): US prices at least 1% better than Pinnacle's. They are labeled "not
picks", carry no suggested stake and never decide whether an email is sent.

It reads the published docs/briefing/morning-card.json (or afternoon-card.json) and that feed only. It never places a bet,
changes the card or calls a model. One email per edition: the Resend idempotency key is
the edition id, so recovery starts that re-verify a finished card do not send it again.
Every send honors the recipient's row in public.email_subscriptions
(supabase/email_subscriptions.sql): unsubscribed, or a row that cannot be read, sends
nothing. Without the Resend and Supabase settings it does nothing, like the editorial
notices in scripts/editorial_ideas.py.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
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
AHL = ROOT / 'docs/ahl/data/latest.json'
AHL_MAX_AGE = timedelta(hours=3)
EDITIONS = {'morning': dict(card=CARD, name='Morning Card', banner='MORNING CARD'),
            'afternoon': dict(card=ROOT / 'docs/briefing/afternoon-card.json', name='Afternoon Picks',
                              banner='AFTERNOON PICKS')}
SETTINGS = ('RESEND_API_KEY', 'EDITORIAL_NOTIFY_FROM', 'EDITORIAL_NOTIFY_EMAIL',
            'SUPABASE_URL', 'SUPABASE_SERVICE_ROLE_KEY')
# A finished edition. research_incomplete is retried by the next recovery start, which
# publishes a new edition, so only its final version is emailed.
FINAL = ('published', 'no_reviewed_candidates')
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
        index=index, unreviewed=unreviewed, number=f'U{index + 1}' if unreviewed else str(index + 1),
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


def subject(card, entries, test=False):
    n, name = len(entries), edition(card)['name']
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


def preheader(entries, card=None):
    """The inbox preview line."""
    if not entries and (card or {}).get('kind') == 'afternoon':
        changed = sum(not c['ok'] for c in checks(card))
        return f"No new picks · {changed} morning pick{'s' if changed != 1 else ''} no longer qualif{'y' if changed != 1 else 'ies'}"
    if not entries:
        return 'Research did not finish; nothing was ready to bet.' if incomplete(card or {}) else 'No reviewed offer cleared today’s card.'
    first = min(entries, key=lambda e: e['start_at'])
    total = sum(e['stake'] for e in entries)
    books = len(by_book(entries))
    return (('Research incomplete · ' if incomplete(card or {}) else '') + f"{count_text(entries)} · first start {first['starts']} · "
            f"{money(total)} total stake · {books} book{'s' if books != 1 else ''}")


def incomplete_banner(card, entries):
    """What did not finish and what that means for the picks below (incomplete editions)."""
    if not incomplete(card):
        return []
    reviewed = sum(not e['unreviewed'] for e in entries)
    sports = sorted({e['sport'] for e in entries if e['unreviewed']})
    issues = [i for i in (card.get('research') or {}).get('issues') or [] if isinstance(i, str)]
    lines = ['Research did not finish this morning, so this is what was ready at the last recovery start.',
             (f"{reviewed} pick{'s' if reviewed != 1 else ''} passed research as usual. " if reviewed else 'No pick passed research. ')
             + (f"Unreviewed picks are the model's best bets in {' and '.join(sports)}, where research did not finish: "
                'no news, injury or price review, so they carry half the usual stake.' if sports else
                'No unreviewed model picks were available.')]
    if issues:
        lines.append('What did not finish: ' + '; '.join(issues) + '.')
    return lines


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


def ahl_looks(feed, config, now, states):
    """Today's AHL standout prices for games that have not started, best first; [] when the feed is
    old, unreadable or has none. The same rule as the AHL page (ahl/refresh.py flags)."""
    from ahl.refresh import flags
    from ahl.site import MARKET, side_line, side_name
    try:
        checked = datetime.fromisoformat(str(feed['last_success_at']).replace('Z', '+00:00'))
        if not timedelta(minutes=-5) <= now - checked <= AHL_MAX_AGE:
            return []
        today, out = now.astimezone(EASTERN).date(), []
        for game in feed['games']:
            start = datetime.fromisoformat(game['start'].replace('Z', '+00:00'))
            if start <= now or start.astimezone(EASTERN).date() != today:
                continue
            for f in flags(game['quotes']):
                line, side, link = side_line(f), side_name(game, f), f.get('link') or {}
                query = {'bet': game['id'], 'market': f['market'], 'side': side, 'book': f['book'], 'book_label': f['label'],
                         'price': f['price'], 'quoted': f['quoted_at'], **({} if line is None else {'line': f'{line:g}'})}
                need = 1.01 / f['fair']
                shown = '' if line is None else f' {line:+g}' if f['market'] == 'spreads' else f' {line:g}'
                out.append(dict(
                    title=f"{side[:1].upper() + side[1:]}{shown} {MARKET[f['market']]}", game=f"{game['away']} @ {game['home']}",
                    starts=clock(game['start']), price=american(f['price']), book=f['label'], quoted=clock(f['quoted_at']), ev=f['ev'], fair=f['fair'],
                    lowest=american(math.ceil(round((need - 1) * 100, 6)) if need >= 2 else -math.floor(round(100 / (need - 1), 6))),
                    link=book_link(dict(book=f['book'], book_label=f['label'], bet_link=link.get('url'), bet_link_level=link.get('level')), config, states),
                    track_url=config['site'] + '/ahl/?' + urlencode(query) + '#worth-a-look'))
        return sorted(out, key=lambda e: -e['ev'])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return []


AHL_NOTE = ('US prices at least 1% better than Pinnacle’s no-vig price. This method is untested in the AHL, we have no AHL model, '
            'and no stake is suggested. AHL results are not graded automatically: enter yours in Bet Tracker.')


def ahl_reason(e):
    return f"Pinnacle’s chance {100 * e['fair']:.1f}% · estimated value {100 * e['ev']:+.1f}% · min price {e['lowest']} or better"


def ahl_text(looks):
    lines = ['== AHL PRICES WORTH A LOOK · NOT PICKS ==', AHL_NOTE, ''] if looks else []
    for e in looks:
        lines += [f"- {e['title']}", f"   {e['game']} · starts {e['starts']}", f"   {e['price']} at {e['book']} (quoted {e['quoted']})",
                  f"   {ahl_reason(e)}"]
        if e['link']['url']:
            lines.append(f"   {e['link']['label']}: {e['link']['url']}")
        lines += [f'   {state} link: {url}' for state, url in e['link']['alternates']] + [f"   I placed this: {e['track_url']}", '']
    return lines


def ahl_html(looks):
    if not looks:
        return ''
    cards = ''.join(
        f'<div style="margin-top:12px;border:1px solid {LINE};border-radius:10px;padding:14px 16px">'
        + p(f"AHL · {escape(e['game'])} · {escape(e['starts'])}", f'font:400 13px/1.5 {FONT};color:{MUTED}')
        + p(escape(e['title']), f'padding:4px 0 2px;font:700 18px/1.35 {FONT};color:{TEXT}')
        + p(f"<strong>{escape(e['price'])}</strong> at {escape(e['book'])} · quoted {escape(e['quoted'])}", f'font:400 15px/1.5 {FONT};color:{TEXT}')
        + p(escape(ahl_reason(e)), f'font:400 14px/1.5 {FONT};color:{MUTED}') + '<div style="padding-top:10px">'
        + (button(e['link']['url'], e['link']['label'], True) if e['link']['url'] else '') + button(e['track_url'], 'I placed this', not e['link']['url']) + '</div>'
        + (p(' · '.join(f'<a href="{escape(u)}" style="color:#0b6fa4">Open the {escape(s)} link</a>' for s, u in e['link']['alternates']),
             f'font:400 13px/1.5 {FONT}') if e['link']['alternates'] else '') + '</div>' for e in looks)
    return ('<tr><td style="background:#ffffff;padding:14px 24px 18px">'
            + p('AHL prices worth a look · not picks', f'padding-bottom:6px;border-bottom:2px solid {INK};font:800 18px/1.3 {FONT};color:{TEXT}')
            + p(escape(AHL_NOTE), f'padding-top:6px;font:400 13px/1.5 {FONT};color:{MUTED}') + cards + '</td></tr>')


def text_body(card, entries, config, unsubscribe, test=False, looks=()):
    lines = []
    if test:
        lines += [f"TEST SEND of the {day_label(card['decision_date'])} card.", '']
    lines += [f"FOURTH & VALUE · {edition(card)['banner']}",
              f"{day_label(card['decision_date'], long=True)} · published {clock(card['published_at'])}", '']
    if incomplete(card):
        lines += ['RESEARCH INCOMPLETE'] + incomplete_banner(card, entries) + ['']
    groups = by_book(entries)
    if entries:
        lines += [preheader(entries, card),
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
    lines += ahl_text(looks)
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


def html_body(card, entries, config, unsubscribe, test=False, looks=()):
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
    banner = (f'<tr><td style="padding:10px 24px;background:#fff4d6;color:#5c4400;font:600 14px/1.5 {FONT}">'
              f'Test send of the {e_(day_label(card["decision_date"]))} card.</td></tr>' if test else '')
    notice = incomplete_banner(card, entries)
    if notice:
        banner += (f'<tr><td style="padding:14px 24px;background:{AMBER_BG};border-left:4px solid {AMBER}">'
                   + p('Research incomplete', f'font:800 15px/1.4 {FONT};color:{AMBER_TEXT}')
                   + ''.join(p(e_(line), f'padding-top:4px;font:400 14px/1.5 {FONT};color:{AMBER_TEXT}') for line in notice)
                   + '</td></tr>')
    count = len(entries)
    later = card.get('kind') == 'afternoon'
    headline = (count_text(entries) if count and incomplete(card) else 'Research incomplete' if incomplete(card)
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
        f'<title>{e_(subject(card, entries, test))}</title></head>'
        f'<body style="margin:0;padding:0;background:{PAGE}">'
        f'<div style="display:none;max-height:0;overflow:hidden;opacity:0;color:transparent">{e_(preheader(entries, card))}'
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
        f'<td align="right" valign="middle" style="font:700 11px/1.2 {FONT};letter-spacing:.12em;color:#9aa4b2">{edition(card)["banner"]}</td>'
        '</tr></table></td></tr>'
        + banner
        + f'<tr><td style="background:#ffffff;padding:24px 24px 18px">'
        + p(e_(day_label(card['decision_date'], long=True)), f'font:800 26px/1.25 {FONT};color:{TEXT}')
        + p(f'{e_(headline)} · published {e_(clock(card["published_at"]))}', f'padding-top:4px;font:400 15px/1.5 {FONT};color:{MUTED}')
        + summary + '</td></tr>'
        + morning
        + ''.join(book_html(g) + ''.join(pick_html(e) for e in g['entries']) for g in by_book(entries))
        + ahl_html(looks)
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


def message(card, config, unsubscribe, test=False, looks=()):
    entries = picks(card, config)
    return dict(subject=subject(card, entries, test), html=html_body(card, entries, config, unsubscribe, test, looks),
                text=text_body(card, entries, config, unsubscribe, test, looks),
                headers={'List-Unsubscribe': f'<{unsubscribe}>'})


def skip_reason(card, now, expected=None, kind='morning', incomplete_after=None):
    """Why this card is not today's edition of this kind to send, or None to send it.
    A morning edition whose research did not finish is sent only from `incomplete_after`
    ('HH:MM' Eastern, the last recovery start); earlier starts leave it for recovery."""
    if expected and card.get('edition_id') != expected:
        return 'edition_mismatch'
    if card.get('schema_version') != 1 or card.get('kind') != kind:
        return 'not_a_morning_edition' if kind == 'morning' else 'not_an_afternoon_edition'
    if not isinstance(card.get('edition_id'), str) or not card['edition_id']:
        return 'no_edition_id'
    late = kind == 'morning' and card.get('status') == 'research_incomplete' and isinstance(incomplete_after, str)
    if card.get('status') not in FINAL and not late:
        return 'edition_not_final'
    if card.get('decision_date') != now.astimezone(EASTERN).date().isoformat():
        return 'not_today'
    if late and now.astimezone(EASTERN).strftime('%H:%M') < incomplete_after:
        return 'awaiting_recovery'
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
        post=requests.post, http=requests, kind='morning', ahl_path=AHL):
    env = os.environ if env is None else env
    card = json.loads(Path(card_path or EDITIONS[kind]['card']).read_text())
    config = json.loads(Path(config_path).read_text())
    reason = None if test else skip_reason(card, now, expected, kind, config.get('incomplete_after_et'))
    if reason:
        return reason
    try:
        looks = ahl_looks(json.loads(Path(ahl_path).read_text()), config, now, reader_states(config.get('states'), card['decision_date']))
    except (OSError, ValueError):
        looks = []   # the card's email never waits on the AHL
    if preview:
        Path(preview).write_text(message(card, config, unsubscribe_url(config, 'preview'), test, looks)['html'])
        return 'previewed'
    if not all(env.get(name) for name in SETTINGS):
        return 'not_configured'
    # An unsubscribe must hold: a row that cannot be read sends nothing.
    row = subscription(env, env['EDITORIAL_NOTIFY_EMAIL'], http)
    if row.get('subscribed') is not True:
        return 'unsubscribed'
    mail = message(card, config, unsubscribe_url(config, row['token']), test, looks)
    print(link_summary(picks(card, config)) + f'; AHL prices {len(looks)}')
    prefix = 'afternoon-picks' if kind == 'afternoon' else 'morning-card'
    # One incomplete-edition email per day: a later start that also ends incomplete
    # publishes another edition, which is not sent again. A start that finishes research
    # sends that finished edition under its own key.
    key = (f"{prefix}-test-{card.get('edition_id')}-{now:%Y%m%d%H%M}" if test
           else f"{prefix}-incomplete-{card['decision_date']}" if incomplete(card)
           else f"{prefix}-{card['edition_id']}")
    return send(mail, key, env, post)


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
    'edition_not_final': 'Research is incomplete; the recovery start that finishes it sends the email.',
    'awaiting_recovery': ('Research is incomplete and a later recovery start may finish it; '
                          'the last morning start emails what was reviewed.'),
    'not_today': "The card is not today's; nothing sent.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edition', help='only send if the card is this verified edition')
    parser.add_argument('--test', action='store_true', help='send the current card now, labeled as a test')
    parser.add_argument('--preview', metavar='HTML', help='write the email to a file instead of sending it')
    parser.add_argument('--kind', choices=sorted(EDITIONS), default='morning', help='which edition to email')
    parser.add_argument('--ahl', default=AHL, metavar='JSON', help='the AHL feed to read (default: the checked-out copy)')
    args = parser.parse_args()
    try:
        status = run(datetime.now(timezone.utc), ahl_path=args.ahl, expected=args.edition, test=args.test, preview=args.preview, kind=args.kind)
    except (RuntimeError, requests.RequestException, ValueError, KeyError) as error:
        raise SystemExit(f'Morning email failed: {error}. The card is published; nothing else changed.')
    # A test send exists to prove the setup, so anything short of a send fails it.
    if args.test and status in ('not_configured', 'unsubscribed'):
        raise SystemExit(MESSAGES[status])
    print(MESSAGES[status])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
