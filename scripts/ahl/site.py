"""The public AHL odds page, built from docs/ahl/data/latest.json."""
import json
import math
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

from ahl.lines import value
from ahl.refresh import flags, probability
from display_time import EASTERN, eastern_time
from site_metadata import metadata
from site_notices import apply

PAGE = Path(__file__).resolve().parents[2] / 'docs/ahl/index.html'
TITLE = 'AHL Odds Today: Moneylines, Puck Lines & Totals Compared'
DESCRIPTION = ('Compare American Hockey League odds across US sportsbooks: moneylines, puck lines and totals '
               'for upcoming AHL games, with the best price marked.')
STYLE = '''.ahl-game{margin:18px 0}.ahl-game h4{margin:0 0 4px;font-size:19px;line-height:1.2;color:#fff}.ahl-game .meta{margin:4px 0}.ahl-game table{font-variant-numeric:tabular-nums}.ahl-all table{min-width:680px}
.ahl-sum{width:100%;table-layout:fixed;border-collapse:collapse;margin-top:10px}.ahl-sum th,.ahl-sum td{padding:8px 10px 8px 0;text-align:left;vertical-align:top;overflow-wrap:anywhere}.ahl-sum th:first-child{width:25%;overflow-wrap:normal}.ahl-sum thead th{font-size:14px;line-height:1.3}.ahl-sum small{display:block;color:var(--muted);font-weight:400;font-size:13px;line-height:1.35}.ahl-sum strong{color:var(--accent)}
.ahl-game .ahl-all{margin:0;padding:0;border:0}.ahl-games{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));align-items:start}.ahl-games .ahl-game{margin:0;min-width:0}.ahl-game:has(.ahl-all[open]){grid-column:1/-1}.ahl-day{margin:20px 0}
@media(max-width:600px){.ahl-game.panel{padding:14px 16px 6px}.ahl-sum th,.ahl-sum td{padding:6px 8px 6px 0;font-size:14px;line-height:1.4}}
.ahl-all summary,.ahl-terms summary{min-height:44px;display:flex;align-items:center;cursor:pointer;color:#94c5ff;text-decoration:underline;text-underline-offset:3px}.ahl-all tbody th,.ahl-all thead tr:first-child th:first-child{position:sticky;left:0;background:var(--card)}.ahl-swipe{display:none}@media(max-width:760px){.ahl-swipe{display:block}}
.ahl-all th,.ahl-all td{padding:9px 10px;white-space:nowrap}.ahl-all thead th{font-size:13px;color:var(--muted);font-weight:600}
.ahl-best{color:var(--accent);font-weight:700}.ahl-best::after{content:" ★"}.ahl-check{color:#f3df9e}.ahl-line{color:var(--muted);margin-right:6px}.ahl-started{opacity:.6}.ahl-flag{margin:8px 0;padding:8px 14px;border-left:3px solid var(--accent)}[hidden]{display:none!important}
.ahl-looks{list-style:none;padding:0;margin:16px 0;display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr))}.ahl-look h3{margin:0 0 4px}.ahl-look p{margin:8px 0}.ahl-best-price{color:var(--accent)}
.ahl-filters{display:flex;flex-wrap:wrap;gap:10px;align-items:center}.ahl-filters button{min-height:44px;padding:8px 16px;border-radius:999px;border:1px solid var(--border);background:transparent;color:inherit;font:inherit;cursor:pointer}.ahl-filters button[aria-pressed=true]{background:var(--accent);color:#08130d;border-color:var(--accent);font-weight:700}
.ahl-filters input{min-height:44px;padding:8px 12px;border-radius:8px;border:1px solid var(--border);background:transparent;color:inherit;font:inherit;font-size:16px;max-width:200px}'''
# A static page cannot know the reader's clock: mark games that have begun since the refresh,
# drop their flags, and run the filters, opening on today's games when any are left to play.
# Without JavaScript every game simply shows.
SCRIPT = '''(function(){var now=Date.now(),begun=function(g){return Date.parse(g.dataset.start)<=now},all=function(s){return Array.prototype.slice.call(document.querySelectorAll(s))};
var games=all('.ahl-game'),looks=all('.ahl-look'),bar=document.querySelector('.ahl-filters');
games.filter(begun).forEach(function(g){g.classList.add('ahl-started');g.querySelector('.ahl-state').hidden=false;g.removeAttribute('data-flagged');var f=g.querySelector('.ahl-flag');if(f)f.hidden=true});
looks.filter(begun).forEach(function(l){l.hidden=true});if(looks.length&&looks.every(begun))document.getElementById('ahl-none').hidden=false;
if(!bar||!games.length)return;bar.hidden=false;var team=document.getElementById('ahl-team'),count=document.getElementById('ahl-count');
var day=function(t){return new Intl.DateTimeFormat('en-CA',{timeZone:'America/New_York'}).format(new Date(t))};
var show=games.some(function(g){return !begun(g)&&day(g.dataset.start)===day(now)})?'today':'all';
function apply(){var q=team.value.trim().toLowerCase(),n=0;games.forEach(function(g){var ok=(show!=='flagged'||g.hasAttribute('data-flagged'))&&(show!=='today'||day(g.dataset.start)===day(now))&&g.querySelector('h4').textContent.toLowerCase().indexOf(q)>-1;g.hidden=!ok;n+=ok});
all('.ahl-day').forEach(function(d){d.hidden=!d.querySelector('.ahl-game:not([hidden])')});all('[data-show]').forEach(function(b){b.setAttribute('aria-pressed',b.dataset.show===show)});
count.textContent=n?'Showing '+n+' of '+games.length+' games':'No games match. Try All games or clear the team box.'}
bar.addEventListener('click',function(e){var b=e.target.closest('[data-show]');if(b){show=b.dataset.show;apply()}});team.addEventListener('input',function(){if(team.value.trim())show='all';apply()});apply()})();'''

# Track bet on a standout price, and the daily email's "I placed this" link
# (scripts/morning_email.py), which carries the offer because this page's prices move on.
TRACK_SCRIPT = '''(function(){var T=window.FVOfferTracker;if(!T)return;
document.addEventListener('click',function(e){var b=e.target.closest('[data-ticket]');if(b)T.open(JSON.parse(b.dataset.ticket))});
var q=new URLSearchParams(location.search);if(!q.has('bet'))return;history.replaceState(null,'',location.pathname+location.hash);
fetch('/ahl/data/schedule.json',{cache:'no-store'}).then(function(r){return r.json()}).then(function(d){
var g=(d.games||[]).find(function(x){return x.id===q.get('bet')}),m={h2h:'moneyline',spreads:'puck line',totals:'total goals'}[q.get('market')],s=q.get('side'),price=Number(q.get('price')),line=q.has('line')?Number(q.get('line')):null;
if(!g||!m||!q.get('book')||!Number.isInteger(price)||Math.abs(price)<100||(q.get('market')==='totals'?['over','under']:[g.away,g.home]).indexOf(s)<0||(q.get('market')!=='h2h'&&!Number.isFinite(line)))return;
T.open({sport:'AHL',event_id:g.id,commence_time:g.start,game:g.away+' @ '+g.home,home_team:g.home,away_team:g.away,player:null,market:q.get('market'),market_label:m,side:s,line:line,book:q.get('book'),book_label:q.get('book_label')||q.get('book'),price:price,quoted_at:q.get('quoted')||null,settlement_scope:'Check the sportsbook’s overtime and shootout rules.'})}).catch(function(){})})();'''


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


MARKET = {'h2h': 'moneyline', 'spreads': 'puck line', 'totals': 'total goals'}


def bet_name(game, flag):
    """'Colorado Eagles', 'Belleville Senators -1.5' or 'Over 5.5', already escaped."""
    away = flag['side'] == 'a'
    if flag['market'] == 'totals':
        return f'{"Over" if away else "Under"} {point(flag["line"], False)}'
    team = escape(game['away'] if away else game['home'])
    return team if flag['market'] == 'h2h' else f'{team} {point(flag["line"] if away else -flag["line"], True)}'


def payout(price, stake=10):
    """'$10 wins $19.50': the profit, not counting the returned stake."""
    won = stake * (price / 100 if price > 0 else 100 / -price)
    return f'${stake} wins ${won:.2f}'.removesuffix('.00')


def outcome(game, flag):
    """What has to happen for this bet to win, already escaped."""
    away = flag['side'] == 'a'
    team = escape(game['away'] if away else game['home'])
    if flag['market'] == 'h2h':
        return f'{team} win the game'
    line = flag['line']
    whole = float(line).is_integer()
    if flag['market'] == 'totals':
        goals = f'{math.floor(line) + 1} or more' if away else f'{math.ceil(line) - 1} or fewer'
        return f'the teams combine for {goals} goals' + (f' (exactly {line:g} returns your bet)' if whole else '')
    handicap = line if away else -line
    refund = f' (a margin of exactly {abs(handicap):g} returns your bet)' if whole and handicap else ''
    if handicap < 0:
        return f'{team} win by {math.floor(-handicap) + 1} or more goals{refund}'
    most = math.ceil(handicap) - 1
    return f'{team} win' + (f', or lose by {"only 1 goal" if most == 1 else f"{most} goals or fewer"}' if most > 0 else '') + refund


def main_line(quotes, market):
    """US quotes at the line most books post; the rest stay in the full table."""
    lines = {}
    for quote in quotes:
        if quote['market'] == market and not quote.get('reference') and not quote['suspect']:
            lines.setdefault(quote['line'], []).append(quote)
    if not lines:
        return [], False
    balance = lambda q: abs(probability(q['a']) - probability(q['b']))
    best = max(lines, key=lambda line: (len(lines[line]), -min(map(balance, lines[line]))))
    return lines[best], len(lines) > 1


def best_offer(quotes, side):
    """Best US price for one side, and who has it: '+100' over 'Bally Bet +1 more'."""
    if not quotes:
        return '<td>–</td>'
    price = min((q[side] for q in quotes), key=probability)
    books = sorted({q['label'] for q in quotes if q[side] == price}, key=str.lower)
    names = escape(books[0]) + (f' +{len(books) - 1} more' if len(books) > 1 else '')
    line = quotes[0]['line']
    market = quotes[0]['market']
    shown = ''
    if market == 'spreads':
        shown = point(line if side == 'a' else -line, True) + ' '
    elif market == 'totals':
        shown = f'{"Over" if side == "a" else "Under"} {point(line, False)} '
    return f'<td>{shown}<strong>{american(price)}</strong><small>{names}</small></td>'


HINTS = {'h2h': ('Moneyline', 'who wins'), 'spreads': ('Puck line', 'win margin'), 'totals': ('Total', 'goals by both')}


def summary_html(game):
    rows, mixed = '', False
    for market, (name, hint) in HINTS.items():
        quotes, several = main_line(game['quotes'], market)
        mixed = mixed or several
        rows += f'<tr><th scope="row">{name}<small>{hint}</small></th>{best_offer(quotes, "a")}{best_offer(quotes, "b")}</tr>'
    note = '<p class="meta">Some books use a different line; see all sportsbooks.</p>' if mixed else ''
    return (f'<table class="ahl-sum"><thead><tr><th scope="col">Best price</th><th scope="col">{escape(game["away"])}</th>'
            f'<th scope="col">{escape(game["home"])}</th></tr></thead><tbody>{rows}</tbody></table>{note}')


def fair_odds(chance):
    return american(round(-100 * chance / (1 - chance)) if chance >= .5 else round(100 * (1 - chance) / chance))


def reason(game, flag):
    """Why this price stands out, in plain words, with what the other US books offer."""
    others = {}
    for quote in game['quotes']:
        if (quote['market'], quote['line']) == (flag['market'], flag['line']) and not quote.get('reference') and not quote['suspect'] and quote['label'] != flag['label']:
            others.setdefault(quote[flag['side']], []).append(escape(quote['label']))
    rest = '; '.join(f'{american(price)} at {" and ".join(sorted(books))}' for price, books in sorted(others.items(), key=lambda kv: probability(kv[0])))
    return (f'Pinnacle’s price gives this bet a {percent(flag["fair"])} chance, which makes {fair_odds(flag["fair"])} a fair price. '
            f'{escape(flag["label"])} pays {american(flag["price"])}, which needs to win only {percent(probability(flag["price"]))} of the time to break even. '
            + (f'Other US books: {rest}.' if rest else 'No other US book posts this line, so double-check it.'))


def side_name(game, flag):
    if flag['market'] == 'totals':
        return 'over' if flag['side'] == 'a' else 'under'
    return game['away'] if flag['side'] == 'a' else game['home']


def side_line(flag):
    """The line from the bettor's side: a spread's saved line is the away team's."""
    if flag['line'] is None:
        return None
    return -flag['line'] if flag['market'] == 'spreads' and flag['side'] == 'b' else flag['line']


def ticket(game, flag):
    """The offer as docs/assets/offer-tracker.js expects it."""
    return dict(sport='AHL', event_id=game['id'], commence_time=game['start'], game=f"{game['away']} @ {game['home']}",
                home_team=game['home'], away_team=game['away'], player=None, market=flag['market'], market_label=MARKET[flag['market']],
                side=side_name(game, flag), line=side_line(flag), book=flag['book'], book_label=flag['label'], price=flag['price'],
                quoted_at=flag['quoted_at'], settlement_scope='Check the sportsbook’s overtime and shootout rules.')


def schedule(ledger, now):
    """Game dates and teams for Bet Tracker's AHL form: the last two weeks and everything ahead."""
    oldest = (now - timedelta(days=15)).isoformat()
    return dict(generated_at=now.isoformat(), games=sorted(
        (dict(id=key, start=g['start'], away=g['away'], home=g['home']) for key, g in ledger.items() if g['start'] >= oldest),
        key=lambda g: (g['start'], g['away'])))


def picks_html(games):
    """Every flagged price in one ranked list: what it is, where, and why."""
    found = sorted(((game, flag) for game in games for flag in flags(game['quotes'])), key=lambda x: -x[1]['ev'])
    top = ('<section class="section" id="worth-a-look"><h2>Prices worth a look</h2><p>US prices that pay at least 1% more than Pinnacle’s odds say they should. '
           'They are <strong>not proven picks</strong>: we have not yet tested whether they win in the AHL.</p>')
    empty = '<div class="empty" id="ahl-none"{}>No US price beats Pinnacle by 1% right now. That is common: it means the books are priced about right.</div></section>'
    cards = ''.join(
        f'<li class="panel ahl-look" data-start="{game["start"]}"><h3>{bet_name(game, flag)} <span class="ahl-best-price">{american(flag["price"])}</span> at {escape(flag["label"])}</h3>'
        f'<p class="meta">{escape(game["away"])} at {escape(game["home"])} · {MARKET[flag["market"]]} · {eastern_time(game["start"], "%a, %b %-d, %-I:%M %p %Z")}</p>'
        f'<p><strong>{payout(flag["price"])}</strong> if {outcome(game, flag)}.</p>'
        f'<p><strong>Why it stands out:</strong> {reason(game, flag)}</p>'
        f'<p><strong>Estimated value: {100 * flag["ev"]:+.1f}%</strong>, or about {1000 * flag["ev"]:.0f} cents for every $10 bet, if Pinnacle is right.</p>'
        f'<div class="actions fv-track-actions"><button type="button" data-ticket="{escape(json.dumps(ticket(game, flag), ensure_ascii=False))}">Track bet</button></div></li>' for game, flag in found)
    return top + (f'<ul class="ahl-looks">{cards}</ul>' if found else '') + empty.format(' hidden' if found else '')


TERMS = ('<details class="ahl-terms"><summary>New to these bets? What the numbers mean</summary><p><strong>Moneyline:</strong> pick the winner.<br>'
         '<strong>Puck line:</strong> a head start in goals. At -1.5 a team must win by 2 or more; at +1.5 it can lose by 1 and the bet still wins.<br>'
         '<strong>Total goals:</strong> whether both teams together score over or under a number.<br>'
         f'<strong>Plus and minus prices:</strong> +195 means {payout(195)}; -150 means {payout(-150)}. You also get your $10 back when you win.</p></details>')
FILTERS = ('<div class="ahl-filters" role="group" aria-label="Filter games" hidden><button type="button" data-show="today" aria-pressed="false">Today</button><button type="button" data-show="all" aria-pressed="true">All games</button>'
           '<button type="button" data-show="flagged" aria-pressed="false">Worth a look</button>'
           '<label>Team <input type="search" id="ahl-team" placeholder="e.g. Hershey" autocomplete="off"></label></div><p class="meta" id="ahl-count" role="status"></p>')


def game_html(game):
    by_book = {}
    for quote in game['quotes']:
        by_book.setdefault(quote['label'], {})[quote['market']] = quote
    count = len({q['label'] for q in game['quotes'] if not q.get('reference')})
    label = f'{count} US books' if count > 1 else 'One US book only, nothing to compare' if count else 'No US prices yet'
    away, home = escape(game['away']), escape(game['home'])
    flagged = ' data-flagged' if flags(game['quotes']) else ''
    head = (f'<article class="panel ahl-game" data-start="{game["start"]}"{flagged}><h4>{away} at {home}</h4>'
            f'<p class="meta">{clock(game["start"])} · {label} <span class="tag ahl-state" hidden>Started: prices are from before the game</span></p>')
    if game['rematches']:
        dates = ' and '.join(day(s) for s in game['rematches'])
        head += f'<p class="meta">These teams also meet on {dates}. Check the date on your bet slip.</p>'
    if not by_book:
        return head + '</article>'
    found = flags(game['quotes'])
    if found:
        names = ', '.join(f'{bet_name(game, f)} {american(f["price"])} at {escape(f["label"])}' for f in found)
        head += f'<p class="ahl-flag"><strong>Worth a look:</strong> {names}. <a href="#worth-a-look">See why</a></p>'
    rows = ''
    for book in sorted(by_book, key=lambda b: (any(q.get('reference') for q in by_book[b].values()), b.lower())):
        offers = by_book[book]
        note = ' <span class="tag">Reference</span>' if any(q.get('reference') for q in offers.values()) else ''
        cells = ''.join(cell(offers.get(market), side) for market in ('h2h', 'spreads', 'totals') for side in 'ab')
        rows += f'<tr><th scope="row">{escape(book)}{note}</th>{cells}<td>{clock(max(q["quoted_at"] for q in offers.values()))}</td></tr>'
    return (head + summary_html(game) + '<details class="ahl-all"><summary>All sportsbooks</summary><p class="meta ahl-swipe">Swipe the table sideways for puck line and totals. ★ marks the best US price.</p>'
            f'<div class="table-wrap" tabindex="0" role="region" aria-label="{away} at {home} prices"><table><thead>'
            '<tr><th rowspan="2" scope="col">Book</th><th colspan="2" scope="colgroup">Moneyline</th><th colspan="2" scope="colgroup">Puck line</th>'
            '<th colspan="2" scope="colgroup">Total goals</th><th rowspan="2" scope="col">Quoted</th></tr>'
            '<tr><th scope="col">Away</th><th scope="col">Home</th><th scope="col">Away</th><th scope="col">Home</th>'
            f'<th scope="col">Over</th><th scope="col">Under</th></tr></thead><tbody>{rows}</tbody></table></div></details>'
            f'<p class="fv-tracker-only"><a href="/tracking/?league=AHL&amp;date={eastern_time(game["start"], "%Y-%m-%d")}&amp;game={escape(game["id"])}">Track a bet on this game</a></p></article>')


def status_html(state):
    last = state.get('last_success_at')
    updated = f'Prices last updated {eastern_time(last, "%A, %B %-d, %Y at %-I:%M %p %Z")}.' if last else 'Prices have not been collected yet.'
    if state['status'] == 'feed_error':
        extra = ' The latest check failed, so anything below is from that earlier update.'
    elif state['status'] == 'waiting_for_markets':
        extra = ' No sportsbook in our feed had posted AHL prices.'
    else:
        extra = ' Prices move; confirm them at the sportsbook.'
        return f'<p class="meta" role="status">{updated}{extra}</p>'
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
    board = ''.join(f'<section class="section ahl-day"><h3 class="ahl-date">{day(listed[0]["start"])}</h3><div class="ahl-games">{"".join(map(game_html, listed))}</div></section>'
                    for _, listed in sorted(days.items()))
    board = board or '<div class="empty">No upcoming AHL games are listed right now.</div>'
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(TITLE)}</title>
{metadata(PAGE, TITLE, DESCRIPTION)}
<link rel="stylesheet" href="/assets/site.css"><link rel="stylesheet" href="/assets/offer-tracker.css?v=1"><link rel="icon" href="/assets/logo.svg"><style>{STYLE}</style></head><body><a class="skip-link" href="#main">Skip to content</a><div id="nav-root"></div><script src="/nav.js?v=54"></script>
<main class="wrap" id="main"><p class="eyebrow">American Hockey League</p><h1>AHL odds</h1>
<p>We compare US sportsbooks with Pinnacle, a book known for accurate odds, and list the US prices that pay more than they should. Every game’s best prices are below.</p>
{status_html(state)}
{picks_html(state['games'])}
<section class="section" id="all-games"><h2>All games and prices</h2>{TERMS + FILTERS if state['games'] else ''}{board}</section>
{movement_html(ledger or {})}
<section class="help section"><h2>How to read this page</h2>
<p><strong>No picks or model.</strong> We have no AHL model, so nothing here predicts a winner. AHL games are not part of Today’s Picks.</p>
<p><strong>How “worth a look” works.</strong> We use Pinnacle’s price, with its margin removed, as the fair chance. We list a US price at the same line that pays at least 1% more than that chance justifies, when both were quoted within 90 minutes of each other. Gaps above 10% are left out, because they are usually pricing errors. The method is untested in the AHL: we are recording opening and closing prices to find out whether it holds up.</p>
<p><strong>More books usually appear on game day.</strong> A game showing one book the day before often has several by puck drop. We check after the morning and afternoon NHL refreshes, which start at about 7:05 a.m. and 4:30 p.m. ET.</p>
<p><strong>Pinnacle is a reference, not an option.</strong> It is a widely followed sharp sportsbook that does not take US customers, so its price is never marked as best. A US price better than Pinnacle’s is worth a closer look, not proof of value.</p>
<p><strong>Several names can share one opinion.</strong> Bally Bet, betPARX and BetRivers often post nearly the same AHL prices, so their agreement counts for less than it seems.</p>
<p><strong>“Check with book”</strong> means a price is more than 15 percentage points of implied probability from the other books at that line. It may be a feed error, such as a live price attached to a rematch, so it is never marked as best.</p>
<p><strong>Small markets.</strong> AHL betting limits can be low and prices can move quickly. Confirm the game date, line and overtime rules at the sportsbook.</p>
<p>Related: <a href="/blog/ahl-picks-january-2-2027.html">The AHL entering 2027, and three prices reviewed</a> · <a href="/nhl/totals/">NHL game lines</a> · <a href="/nhl/">NHL overview</a> · <a href="/research/daily-process.html">When our data refreshes</a></p></section>
<footer>Fourth &amp; Value · <a href="/terms.html">Terms &amp; privacy</a></footer></main><script src="/assets/offer-tracker.js?v=4"></script><script>{SCRIPT}{TRACK_SCRIPT}</script></body></html>
'''
    return apply(html, 'ahl/index.html')


def build(state, ledger=None):
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(render(state, ledger))
    data = PAGE.parent / 'data'
    data.mkdir(exist_ok=True)
    (data / 'schedule.json').write_text(json.dumps(schedule(ledger or {}, datetime.now(timezone.utc)), separators=(',', ':')) + '\n')
