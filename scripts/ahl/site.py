"""The public AHL odds page, built from docs/ahl/data/latest.json."""
from datetime import datetime
from html import escape
from pathlib import Path

from display_time import EASTERN, eastern_time
from site_metadata import metadata
from site_notices import apply

PAGE = Path(__file__).resolve().parents[2] / 'docs/ahl/index.html'
TITLE = 'AHL Odds Today: Moneylines, Puck Lines & Totals Compared'
DESCRIPTION = ('Compare American Hockey League odds across US sportsbooks: moneylines, puck lines and totals '
               'for upcoming AHL games, with the best price marked.')
STYLE = '''.ahl-game{margin:18px 0}.ahl-game h3{margin:0 0 4px}.ahl-game table{font-variant-numeric:tabular-nums;min-width:680px}
.ahl-game th,.ahl-game td{padding:9px 10px;white-space:nowrap}.ahl-game thead th{font-size:13px;color:var(--muted);font-weight:600}
.ahl-best{color:var(--accent);font-weight:700}.ahl-best::after{content:" ★"}.ahl-check{color:#f3df9e}.ahl-line{color:var(--muted);margin-right:6px}.ahl-started{opacity:.6}'''
# A static page cannot know the reader's clock: mark games that have begun since the refresh.
SCRIPT = '''document.querySelectorAll('[data-start]').forEach(function(g){if(Date.parse(g.dataset.start)<=Date.now()){g.classList.add('ahl-started');g.querySelector('.ahl-state').hidden=false;}});'''


def american(price):
    return f'{price:+d}'


def clock(value):
    return eastern_time(value, '%-I:%M %p %Z')


def day(value):
    return eastern_time(value, '%A, %B %-d')


def point(line, signed):
    return f'{line:+g}' if signed else f'{line:g}'


def cell(quote, side):
    if not quote:
        return '<td>–</td>'
    line = ''
    if quote['market'] == 'spreads':
        line = point(quote['line'] if side == 'a' else -quote['line'], True)
    elif quote['market'] == 'totals':
        line = ('O ' if side == 'a' else 'U ') + point(quote['line'], False)
    shown = f'<span class="ahl-line">{line}</span>' if line else ''
    price = american(quote[side])
    if quote['suspect']:
        return f'<td>{shown}<span class="ahl-check">{price} · check with book</span></td>'
    if side in quote['best']:
        return f'<td>{shown}<span class="ahl-best" title="Best listed price">{price}</span></td>'
    return f'<td>{shown}{price}</td>'


def game_html(game):
    by_book = {}
    for quote in game['quotes']:
        by_book.setdefault(quote['label'], {})[quote['market']] = quote
    count = len(by_book)
    label = f'{count} books' if count > 1 else 'One book only, nothing to compare' if count else 'No prices yet'
    away, home = escape(game['away']), escape(game['home'])
    head = (f'<article class="panel ahl-game" data-start="{game["start"]}"><h3>{away} at {home}</h3>'
            f'<p class="meta">{clock(game["start"])} · {label} <span class="tag ahl-state" hidden>Started: prices are from before the game</span></p>')
    if game['rematches']:
        dates = ' and '.join(day(s) for s in game['rematches'])
        head += f'<p class="meta">These teams also meet on {dates}. Check the date on your bet slip.</p>'
    if not count:
        return head + '</article>'
    rows = ''
    for book in sorted(by_book, key=str.lower):
        offers = by_book[book]
        cells = ''.join(cell(offers.get(market), side) for market in ('h2h', 'spreads', 'totals') for side in 'ab')
        rows += f'<tr><th scope="row">{escape(book)}</th>{cells}<td>{clock(max(q["quoted_at"] for q in offers.values()))}</td></tr>'
    return (head + f'<div class="table-wrap" tabindex="0" role="region" aria-label="{away} at {home} prices"><table><thead>'
            '<tr><th rowspan="2" scope="col">Book</th><th colspan="2" scope="colgroup">Moneyline</th><th colspan="2" scope="colgroup">Puck line</th>'
            '<th colspan="2" scope="colgroup">Total goals</th><th rowspan="2" scope="col">Quoted</th></tr>'
            '<tr><th scope="col">Away</th><th scope="col">Home</th><th scope="col">Away</th><th scope="col">Home</th>'
            f'<th scope="col">Over</th><th scope="col">Under</th></tr></thead><tbody>{rows}</tbody></table></div></article>')


def status_html(state):
    last = state.get('last_success_at')
    updated = f'Prices last updated {eastern_time(last, "%A, %B %-d, %Y at %-I:%M %p %Z")}.' if last else 'Prices have not been collected yet.'
    if state['status'] == 'feed_error':
        extra = ' The latest check failed, so anything below is from that earlier update.'
    elif state['status'] == 'waiting_for_markets':
        extra = ' No sportsbook in our feed had posted AHL prices.'
    else:
        extra = ' Prices move; confirm them at the sportsbook.'
    return f'<div class="notice" role="status"><p>{updated}{extra}</p></div>'


def render(state):
    days = {}
    for game in state['games']:
        date = datetime.fromisoformat(game['start'].replace('Z', '+00:00')).astimezone(EASTERN).date()
        days.setdefault(date, []).append(game)
    board = ''.join(f'<section class="section"><h2>{day(listed[0]["start"])}</h2>{"".join(map(game_html, listed))}</section>'
                    for _, listed in sorted(days.items()))
    board = board or '<div class="empty">No upcoming AHL games are listed right now.</div>'
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(TITLE)}</title>
{metadata(PAGE, TITLE, DESCRIPTION)}
<link rel="stylesheet" href="/assets/site.css"><link rel="icon" href="/assets/logo.svg"><style>{STYLE}</style></head><body><a class="skip-link" href="#main">Skip to content</a><div id="nav-root"></div><script src="/nav.js?v=53"></script>
<main class="wrap" id="main"><p class="eyebrow">American Hockey League</p><h1>AHL odds</h1>
<p class="lead">Compare AHL moneylines, puck lines and totals across the US sportsbooks in our feed. ★ marks the best listed price at the same line.</p>
{status_html(state)}
{board}
<section class="help section"><h2>How to read this page</h2>
<p><strong>No picks or model.</strong> This page only compares prices. AHL games are not part of Today’s Picks.</p>
<p><strong>More books usually appear on game day.</strong> A game showing one book the day before often has several by puck drop. We check after the morning and afternoon NHL refreshes, which start at about 7:05 a.m. and 4:30 p.m. ET.</p>
<p><strong>Several names can share one opinion.</strong> Bally Bet, betPARX and BetRivers often post nearly the same AHL prices, so their agreement counts for less than it seems.</p>
<p><strong>“Check with book”</strong> means a price is more than 15 percentage points of implied probability from the other books at that line. It may be a feed error, such as a live price attached to a rematch, so it is never marked as best.</p>
<p><strong>Small markets.</strong> AHL betting limits can be low and prices can move quickly. Confirm the game date, line and overtime rules at the sportsbook.</p>
<p>Related: <a href="/nhl/totals/">NHL game lines</a> · <a href="/nhl/">NHL overview</a> · <a href="/research/daily-process.html">When our data refreshes</a></p></section>
<footer>Fourth &amp; Value · <a href="/terms.html">Terms &amp; privacy</a></footer></main><script>{SCRIPT}</script></body></html>
'''
    return apply(html, 'ahl/index.html')


def build(state):
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(render(state))
