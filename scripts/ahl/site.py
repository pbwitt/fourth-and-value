"""The public AHL odds page, built from docs/ahl/data/latest.json."""
from datetime import datetime
from html import escape
from pathlib import Path

from ahl.lines import value
from ahl.refresh import flags
from display_time import EASTERN, eastern_time
from site_metadata import metadata
from site_notices import apply

PAGE = Path(__file__).resolve().parents[2] / 'docs/ahl/index.html'
TITLE = 'AHL Odds Today: Moneylines, Puck Lines & Totals Compared'
DESCRIPTION = ('Compare American Hockey League odds across US sportsbooks: moneylines, puck lines and totals '
               'for upcoming AHL games, with the best price marked.')
STYLE = '''.ahl-game{margin:18px 0}.ahl-game h3{margin:0 0 4px}.ahl-game table{font-variant-numeric:tabular-nums;min-width:680px}
.ahl-game th,.ahl-game td{padding:9px 10px;white-space:nowrap}.ahl-game thead th{font-size:13px;color:var(--muted);font-weight:600}
.ahl-best{color:var(--accent);font-weight:700}.ahl-best::after{content:" ★"}.ahl-check{color:#f3df9e}.ahl-line{color:var(--muted);margin-right:6px}.ahl-started{opacity:.6}.ahl-flags{margin:8px 0;padding:8px 14px;border-left:3px solid var(--accent)}.ahl-flags ul{margin:4px 0;padding-left:18px}'''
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
    count = len({q['label'] for q in game['quotes'] if not q.get('reference')})
    label = f'{count} US books' if count > 1 else 'One US book only, nothing to compare' if count else 'No US prices yet'
    if len(by_book) > count:
        label += ', plus Pinnacle for reference'
    away, home = escape(game['away']), escape(game['home'])
    head = (f'<article class="panel ahl-game" data-start="{game["start"]}"><h3>{away} at {home}</h3>'
            f'<p class="meta">{clock(game["start"])} · {label} <span class="tag ahl-state" hidden>Started: prices are from before the game</span></p>')
    if game['rematches']:
        dates = ' and '.join(day(s) for s in game['rematches'])
        head += f'<p class="meta">These teams also meet on {dates}. Check the date on your bet slip.</p>'
    if not by_book:
        return head + '</article>'
    found = flags(game['quotes'])
    if found:
        named = {'h2h': 'moneyline', 'spreads': 'puck line', 'totals': 'total'}
        items = []
        for f in found:
            team = {'a': away, 'b': home}[f['side']] if f['market'] != 'totals' else {'a': 'Over', 'b': 'Under'}[f['side']]
            line = '' if f['market'] == 'h2h' else ' ' + point(f['line'] if f['side'] == 'a' or f['market'] == 'totals' else -f['line'], f['market'] == 'spreads')
            items.append(f'<li><strong>{team}{line} {american(f["price"])} at {escape(f["label"])}</strong> ({named[f["market"]]}): beats Pinnacle’s price by {100 * f["ev"]:.1f}%. Pinnacle’s chance: {percent(f["fair"])}.</li>')
        head += f'<div class="ahl-flags"><p class="meta">Price flags · not picks</p><ul>{"".join(items)}</ul></div>'
    rows = ''
    for book in sorted(by_book, key=lambda b: (any(q.get('reference') for q in by_book[b].values()), b.lower())):
        offers = by_book[book]
        note = ' <span class="tag">Reference</span>' if any(q.get('reference') for q in offers.values()) else ''
        cells = ''.join(cell(offers.get(market), side) for market in ('h2h', 'spreads', 'totals') for side in 'ab')
        rows += f'<tr><th scope="row">{escape(book)}{note}</th>{cells}<td>{clock(max(q["quoted_at"] for q in offers.values()))}</td></tr>'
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


def percent(chance):
    return f'{100 * chance:.1f}%'


def movement_html(ledger):
    """Opening against closing prices for the latest games that have both."""
    closed = sorted((g for g in ledger.values() if g['open'].get('h2h') and g['close'].get('h2h')),
                    key=lambda g: (g['start'], g['away']), reverse=True)
    intro = ('<section class="section" id="opening-closing"><h2>Opening vs. closing prices</h2><p class="muted">Opening is the first price we '
             'saved; we check twice a day, so a book may have posted earlier. Closing is taken in the final minutes before the scheduled start. '
             'Chances have the margin removed. Value is measured against Pinnacle’s closing price, or the US median (marked US) when Pinnacle had none at that line.</p>')
    if not closed:
        return intro + '<div class="empty">Closing prices are being collected. Games appear here after the first refresh that follows their start.</div></section>'
    # Averages over a handful of games would only mislead.
    summary = ''
    if len(closed) >= 20:
        moves = [abs(g['close']['h2h']['fair'] - g['open']['h2h']['fair']) for g in closed]
        values = [v for g in closed for v in value(g, 'h2h', 'close_pinnacle') or value(g, 'h2h')]
        summary = (f'<p>Across {len(closed)} games, the moneyline chance moved {100 * sum(moves) / len(moves):.1f} points on average. Taking the best '
                   f'opening price on every team would have been worth {100 * sum(values) / len(values):+.1f}% against the closing price.</p>')
    rows = ''
    for game in closed[:30]:
        opened, close = game['open'], game['close']
        against = value(game, 'h2h', 'close_pinnacle')
        basis = '' if against else ' US'
        away, home = against or value(game, 'h2h')
        def side(index, worth):
            tone = 'positive' if worth > 0 else 'negative'
            return f'{american(opened["h2h"]["best"][index])} <span class="{tone}">({100 * worth:+.1f}%{basis})</span>'
        totals = [point(t['totals']['line'], False) if t.get('totals') else '–' for t in (opened, close)]
        sharp = [percent(1 - p['h2h']['fair']) if p.get('h2h') else '–' for p in (game.get('open_pinnacle', {}), game.get('close_pinnacle', {}))]
        rows += (f'<tr><th scope="row">{escape(game["away"])} at {escape(game["home"])}<div class="meta">{eastern_time(game["start"], "%b %-d, %-I:%M %p %Z")}</div></th>'
                 f'<td>{sharp[0]} → {sharp[1]}</td><td>{percent(1 - opened["h2h"]["fair"])} → {percent(1 - close["h2h"]["fair"])}</td><td>{side(0, away)}</td><td>{side(1, home)}</td>'
                 f'<td>{totals[0]} → {totals[1]}</td></tr>')
    return (intro + summary + '<div class="table-wrap" tabindex="0" role="region" aria-label="Opening and closing prices"><table class="ahl-moves"><thead><tr>'
            '<th scope="col">Game</th><th scope="col">Pinnacle’s home win chance, open → close</th><th scope="col">US books’ home win chance, open → close</th><th scope="col">Best opening price, away (value at close)</th>'
            f'<th scope="col">Best opening price, home (value at close)</th><th scope="col">Total, open → close</th></tr></thead><tbody>{rows}</tbody></table></div>'
            '<p class="meta">A positive value means the opening price paid more than the closing market justified. It is not a win or a recommendation.</p></section>')


def render(state, ledger=None):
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
<p class="lead">Compare AHL moneylines, puck lines and totals across the US sportsbooks in our feed, with Pinnacle as the fair-price benchmark. ★ marks the best US price at the same line.</p>
{status_html(state)}
{board}
{movement_html(ledger or {})}
<section class="help section"><h2>How to read this page</h2>
<p><strong>No picks or model.</strong> This page only compares prices. AHL games are not part of Today’s Picks.</p>
<p><strong>Price flags.</strong> We use Pinnacle’s price, with its margin removed, as the fair chance. A flag marks a US price at the same line that pays at least 1% more than that chance justifies, when both were quoted within 90 minutes of each other. Flags are untested in the AHL: we are recording openings and closes to find out whether they hold up.</p>
<p><strong>More books usually appear on game day.</strong> A game showing one book the day before often has several by puck drop. We check after the morning and afternoon NHL refreshes, which start at about 7:05 a.m. and 4:30 p.m. ET.</p>
<p><strong>Pinnacle is a reference, not an option.</strong> It is a widely followed sharp sportsbook that does not take US customers, so its price is never marked as best. A US price better than Pinnacle’s is worth a closer look, not proof of value.</p>
<p><strong>Several names can share one opinion.</strong> Bally Bet, betPARX and BetRivers often post nearly the same AHL prices, so their agreement counts for less than it seems.</p>
<p><strong>“Check with book”</strong> means a price is more than 15 percentage points of implied probability from the other books at that line. It may be a feed error, such as a live price attached to a rematch, so it is never marked as best.</p>
<p><strong>Small markets.</strong> AHL betting limits can be low and prices can move quickly. Confirm the game date, line and overtime rules at the sportsbook.</p>
<p>Related: <a href="/nhl/totals/">NHL game lines</a> · <a href="/nhl/">NHL overview</a> · <a href="/research/daily-process.html">When our data refreshes</a></p></section>
<footer>Fourth &amp; Value · <a href="/terms.html">Terms &amp; privacy</a></footer></main><script>{SCRIPT}</script></body></html>
'''
    return apply(html, 'ahl/index.html')


def build(state, ledger=None):
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(render(state, ledger))
