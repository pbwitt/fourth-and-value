"""AHL price comparison: suspect prices, best prices, spending and publishing guards."""
import json
import re
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ahl import lines, refresh, site
from odds_budget import OPTIONAL, CreditBudget
from seo_check import audit

NOW = datetime(2026, 12, 19, 23, 30, tzinfo=timezone.utc)   # 6:30 p.m. EST


def event(books, start='2026-12-20T21:00:00Z', away='Springfield', home='Charlotte', id='e1'):
    return dict(id=id, sport_key=refresh.SPORT, commence_time=start, away_team=away, home_team=home, bookmakers=[
        dict(key=name.lower(), title=name, last_update='2026-12-19T23:29:00Z', markets=markets) for name, markets in books])


def ml(a, b, away='Springfield', home='Charlotte'):
    return dict(key='h2h', outcomes=[dict(name=home, price=b), dict(name=away, price=a)])


def total(line, over, under):
    return dict(key='totals', outcomes=[dict(name='Over', price=over, point=line), dict(name='Under', price=under, point=line)])


def board(*books):
    return {q['label']: q for q in refresh.compare(refresh.quotes(event(books), NOW))}


class Response:
    ok, status_code = True, 200

    def __init__(self, payload, cost=0):
        self.payload, self.headers = payload, {'x-requests-remaining': '19000', 'x-requests-last': str(cost)}

    def json(self):
        return self.payload


class Session:
    def __init__(self, events, odds):
        self.replies, self.calls = dict(events=events, odds=odds), []

    def get(self, url, params, timeout):
        kind = url.rsplit('/', 1)[1]
        self.calls.append((kind, params))
        return Response(self.replies[kind], 3 if kind == 'odds' else 0)


class PriceTests(unittest.TestCase):
    def test_live_price_on_a_rematch_is_suspect_and_never_best(self):
        q = board(('theScore Bet', [ml(1800, -5000)]), ('Bally Bet', [ml(114, -159)]),
                  ('betPARX', [ml(114, -159)]), ('BetRivers', [ml(112, -162)]))
        self.assertTrue(q['theScore Bet']['suspect'])
        self.assertEqual(q['theScore Bet']['best'], [])
        self.assertEqual((q['Bally Bet']['best'], q['betPARX']['best'], q['BetRivers']['best']), (['a', 'b'], ['a', 'b'], []))

    def test_ordinary_gap_is_kept(self):
        q = board(('theScore Bet', [ml(150, -190)]), ('Bally Bet', [ml(120, -165)]), ('BetRivers', [ml(118, -167)]))
        self.assertFalse(any(x['suspect'] for x in q.values()))
        self.assertEqual((q['theScore Bet']['best'], q['Bally Bet']['best']), (['a'], ['b']))

    def test_two_books_or_an_even_split_trusts_neither(self):
        q = board(('A', [ml(1800, -5000)]), ('B', [ml(114, -159)]))
        self.assertTrue(all(x['suspect'] and not x['best'] for x in q.values()))
        q = board(('A', [ml(300, -400)]), ('B', [ml(300, -400)]), ('C', [ml(114, -159)]), ('D', [ml(114, -159)]))
        self.assertTrue(all(x['suspect'] for x in q.values()))

    def test_one_book_and_different_lines_are_not_compared(self):
        q = board(('A', [total(6.5, 105, -135)]), ('B', [total(5.5, -129, -108)]), ('C', [total(5.5, -125, -110)]))
        self.assertEqual((q['A']['best'], q['A']['suspect']), ([], False))
        self.assertEqual((q['B']['best'], q['C']['best']), (['b'], ['a']))

    def test_pinnacle_is_a_reference_and_never_best(self):
        q = board(('Pinnacle', [ml(200, -210)]), ('A', [ml(190, -230)]), ('B', [ml(185, -225)]))
        self.assertEqual((q['Pinnacle']['best'], q['A']['best'], q['B']['best']), ([], ['a'], ['b']))
        q = board(('Pinnacle', [ml(200, -230)]), ('A', [ml(190, -230)]))
        self.assertEqual(q['A']['best'], [], 'one US book still has nothing to compare')
        html = site.render(refresh.snapshot([event([('Pinnacle', [ml(200, -230)]), ('A', [ml(190, -230)])])], NOW))
        self.assertIn('One US book only, nothing to compare', html)
        self.assertLessEqual(len(refresh.BOOKS), 10)

    def test_price_flags_need_pinnacle_at_the_same_line_and_time(self):
        rows = lambda **shift: refresh.compare([dict(dict(market='h2h', line=None, book='x', label='X', reference=False, a=120, b=-150, quoted_at=refresh.iso(NOW)), **shift),
                                                dict(market='h2h', line=None, book='pinnacle', label='Pinnacle', reference=True, a=105, b=-115, quoted_at=refresh.iso(NOW))])
        found = refresh.flags(rows())
        self.assertEqual([(f['side'], f['price']) for f in found], [('a', 120)])
        fair = (100 / 205) / (100 / 205 + 115 / 215)
        self.assertAlmostEqual(found[0]['ev'], fair * 2.2 - 1, 4)
        self.assertEqual(refresh.flags(rows(a=104)), [])
        self.assertEqual(refresh.flags(rows(quoted_at=refresh.iso(NOW - timedelta(hours=2)))), [])
        self.assertEqual(refresh.flags(rows()[:1]), [], 'no Pinnacle, no flag')

    def test_standout_prices_are_explained_and_filterable(self):
        made = event([('Pinnacle', [ml(105, -115)]), ('A', [ml(120, -150)]), ('B', [ml(100, -130)])])
        html = site.render(refresh.snapshot([made], NOW))
        self.assertIn('which makes +110 a fair price', html)
        self.assertIn('A pays +120, which needs to win only 45.5% of the time', html)
        self.assertIn('Other US books: +100 at B.', html)
        self.assertIn('not proven picks', html)
        self.assertIn('data-flagged', html)
        plain = site.render(refresh.snapshot([event([('Pinnacle', [ml(105, -115)]), ('A', [ml(100, -130)])])], NOW))
        self.assertIn('id="ahl-none">No US price beats Pinnacle', plain)
        self.assertNotIn(' data-flagged>', plain)

    def test_plain_words_for_payouts_and_outcomes(self):
        self.assertEqual(['$10 wins $19.50', '$10 wins $10', '$10 wins $6.67'], [site.payout(p) for p in (195, 100, -150)])
        game = {'away': 'Away', 'home': 'Home'}
        says = lambda market, side, line: site.outcome(game, {'market': market, 'side': side, 'line': line})
        self.assertEqual('Home win the game', says('h2h', 'b', None))
        self.assertEqual('Away win by 2 or more goals', says('spreads', 'a', -1.5))
        self.assertEqual('Home win, or lose by only 1 goal', says('spreads', 'b', -1.5))
        self.assertEqual('Home win by 2 or more goals', says('spreads', 'b', 1.5))
        self.assertEqual('the teams combine for 6 or more goals', says('totals', 'a', 5.5))
        self.assertEqual('the teams combine for 5 or fewer goals', says('totals', 'b', 5.5))
        self.assertEqual('the teams combine for 7 or more goals (exactly 6 returns your bet)', says('totals', 'a', 6))

    def test_card_shows_the_best_us_price_at_the_usual_line(self):
        quote = lambda label, line, a, b, **more: {'market': 'totals', 'label': label, 'line': line, 'a': a, 'b': b, 'suspect': False, **more}
        quotes = [quote('A', 5.5, -120, 100), quote('B', 5.5, -110, -110), quote('C', 6.5, 150, -180),
                  quote('Pinnacle', 5.5, 200, 200, reference=True), quote('D', 5.5, 400, 400, suspect=True)]
        usual, several = site.main_line(quotes, 'totals')
        self.assertEqual(['A', 'B'], [q['label'] for q in usual])
        self.assertTrue(several)
        self.assertEqual('<td>Over 5.5 <strong>-110</strong><small>B</small></td>', site.best_offer(usual, 'a'))
        self.assertEqual('<td>Under 5.5 <strong>+100</strong><small>A</small></td>', site.best_offer(usual, 'b'))
        self.assertEqual(([], False), site.main_line(quotes, 'h2h'))

    def test_incomplete_or_stale_markets_are_dropped(self):
        lone = dict(key='h2h', outcomes=[dict(name='Charlotte', price=-150)])
        mismatched = dict(key='spreads', outcomes=[dict(name='Springfield', price=100, point=1.5), dict(name='Charlotte', price=-120, point=1.5)])
        stale = dict(ml(120, -140), last_update='2026-12-18T12:00:00Z')
        self.assertEqual(board(('A', [lone]), ('B', [mismatched]), ('C', [stale]), ('D', [ml(0, -140)])), {})

    def test_started_games_drop_and_rematches_link(self):
        listed = refresh.games([event([], id='live', start='2026-12-19T21:00:00Z'), event([], id='sat'),
                                event([], id='sun', start='2026-12-21T00:00:00Z', away='Charlotte', home='Springfield')], NOW)
        self.assertEqual([g['id'] for g in listed], ['sat', 'sun'])
        self.assertEqual(listed[0]['rematches'], ['2026-12-21T00:00:00Z'])


class SpendingTests(unittest.TestCase):
    def client(self, events, odds, balance=19000):
        budget = CreditBudget(label='AHL', tier=OPTIONAL, clock=lambda: NOW)
        session = Session(events, odds)
        client = refresh.Client('SECRET', budget, session)
        return client, session

    def test_one_paid_request_only_when_games_are_upcoming(self):
        games = [event([('A', [ml(114, -159)])])]
        client, session = self.client(games, games)
        state, _ = refresh.refresh(client, NOW)
        self.assertEqual([k for k, _ in session.calls], ['events', 'odds'])
        self.assertEqual((state['status'], client.budget.spent), ('ready', 3))
        client, session = self.client([], [])
        self.assertEqual(refresh.refresh(client, NOW)[0]['status'], 'waiting_for_markets')
        self.assertEqual([k for k, _ in session.calls], ['events'])

    def test_core_reserve_refuses_the_paid_request(self):
        client, session = self.client([event([])], [])
        with patch.object(Response, '__init__', lambda self, p, cost=0: self.__dict__.update(payload=p, headers={'x-requests-remaining': '100'})):
            with self.assertRaises(refresh.FeedError):
                refresh.refresh(client, NOW)
        self.assertEqual([k for k, _ in session.calls], ['events'])

    def test_errors_never_reveal_the_key(self):
        class Broken:
            def get(self, url, params, timeout):
                raise refresh.requests.ConnectionError(f'{url}?apiKey={params["apiKey"]}')
        with self.assertRaises(refresh.FeedError) as caught:
            refresh.Client('SECRET', session=Broken()).get('events')
        self.assertNotIn('SECRET', str(caught.exception))

    def test_recent_success_is_reused(self):
        self.assertTrue(refresh.recently_refreshed(dict(last_success_at=refresh.iso(NOW - timedelta(minutes=30))), NOW))
        self.assertFalse(refresh.recently_refreshed(dict(last_success_at=refresh.iso(NOW - timedelta(hours=9))), NOW))
        self.assertFalse(refresh.recently_refreshed({}, NOW))

    def test_failure_keeps_earlier_prices_and_their_time(self):
        saved = refresh.snapshot([event([('A', [ml(114, -159)])])], NOW)
        with tempfile.TemporaryDirectory() as tmp:
            feed = Path(tmp) / 'latest.json'
            feed.write_text(json.dumps(saved))
            with patch.object(refresh, 'FEED', feed), patch.object(lines, 'update', return_value=({}, None)), patch.object(site, 'build'), \
                 patch.object(refresh, 'Client', side_effect=refresh.FeedError('down')), patch('sys.argv', ['refresh', '--force']):
                self.assertEqual(refresh.main(), 1)
            after = json.loads(feed.read_text())
        self.assertEqual((after['status'], after['last_success_at'], after['games']), ('feed_error', saved['last_success_at'], saved['games']))
        self.assertIn('latest check failed', site.render(after))


class PageTests(unittest.TestCase):
    def test_page_is_eastern_escaped_and_meets_seo_policy(self):
        state = refresh.snapshot([event([('A&B', [ml(1800, -5000)]), ('C', [ml(114, -159)]), ('D', [ml(112, -160)])])], NOW)
        html = site.render(state)
        self.assertEqual(audit('ahl/index.html', html), [])
        self.assertIn('4:00 PM EST', html)
        self.assertIn('Sunday, December 20', html)
        self.assertNotIn('UTC', html)
        self.assertIn('A&amp;B', html)
        self.assertRegex(html, r'\+1800 · check with book')
        self.assertIn('fv-betting-notice', html)

    def test_empty_states_render(self):
        for state in (refresh.snapshot([], NOW), dict(status='not_checked', last_success_at=None, games=[])):
            self.assertIn('No upcoming AHL games', site.render(state))


class OpeningClosingTests(unittest.TestCase):
    START = '2026-12-20T21:00:00Z'
    CLOSE = datetime(2026, 12, 20, 20, 55, tzinfo=timezone.utc)

    def priced(self, a, b, at, extra=()):
        made = event([('A', [ml(a, b), *extra]), ('B', [ml(a, b), *extra])], start=self.START)
        for book in made['bookmakers']:
            book['last_update'] = refresh.iso(at)
        return made

    def test_first_price_is_the_opening_and_value_uses_the_close(self):
        ledger = {}
        lines.add_openings(ledger, self.priced(130, -150, NOW + timedelta(hours=9)), NOW + timedelta(hours=9))
        lines.add_openings(ledger, self.priced(120, -140, NOW), NOW)   # archives may be read in any order
        lines.add_openings(ledger, self.priced(150, -170, NOW + timedelta(hours=10)), NOW + timedelta(hours=10))
        lines.add_close(ledger, self.priced(100, -120, self.CLOSE), self.CLOSE)
        game = ledger['e1']
        self.assertEqual(game['open']['h2h']['best'], [120, -140])
        fair = .5 / (.5 + 120 / 220)
        away, home = lines.value(game, 'h2h')
        self.assertAlmostEqual(away, round(fair, 4) * 2.2 - 1)
        self.assertAlmostEqual(home, (1 - round(fair, 4)) * (1 + 100 / 140) - 1)
        self.assertIn('Opening vs. closing', site.render(refresh.snapshot([], NOW), ledger))
        self.assertIn('+120', site.movement_html(ledger))

    def test_pinnacle_open_and_close_stay_separate_from_us_books(self):
        ledger, pin = {}, lambda a, b, at: dict(key='pinnacle', title='Pinnacle', last_update=refresh.iso(at), markets=[ml(a, b)])
        for add, at, us, sharp in ((lines.add_openings, NOW, (120, -140), (125, -135)), (lines.add_close, self.CLOSE, (110, -130), (105, -115))):
            made = self.priced(*us, at)
            made['bookmakers'].append(pin(*sharp, at))
            add(ledger, made, at)
        game = ledger['e1']
        self.assertEqual((game['open']['h2h']['books'], game['open']['h2h']['best']), (2, [120, -140]))
        self.assertNotEqual(game['close']['h2h']['fair'], game['close_pinnacle']['h2h']['fair'])
        self.assertAlmostEqual(lines.value(game, 'h2h', 'close_pinnacle')[0], game['close_pinnacle']['h2h']['fair'] * 2.2 - 1)
        self.assertIn('Pinnacle’s home win chance', site.movement_html(ledger))
        self.assertNotIn('% US)', site.movement_html(ledger), 'the close is Pinnacle’s when it has one')

    def test_a_moved_total_has_no_value(self):
        ledger = {}
        lines.add_openings(ledger, self.priced(120, -140, NOW, [total(5.5, -110, -110)]), NOW)
        lines.add_close(ledger, self.priced(120, -140, self.CLOSE, [total(6.5, -110, -110)]), self.CLOSE)
        self.assertIsNone(lines.value(ledger['e1'], 'totals'))
        self.assertIn('5.5 → 6.5', site.movement_html(ledger))

    def test_only_the_final_minutes_count_as_a_close(self):
        ledger = {}
        lines.add_openings(ledger, self.priced(120, -140, NOW), NOW)
        for at in (self.CLOSE - timedelta(hours=1), self.CLOSE + timedelta(minutes=6)):
            lines.add_close(ledger, self.priced(100, -120, at), at)
        self.assertEqual(ledger['e1']['close'], {})
        self.assertIn('being collected', site.movement_html(ledger))

    def test_openings_survive_missing_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(refresh, 'ARCHIVE', Path(tmp) / 'snapshots'), patch.object(lines, 'LEDGER', Path(tmp) / 'lines.json'):
                refresh.archive([self.priced(120, -140, NOW)], NOW)
                ledger, problem = lines.update(NOW, env={})
                self.assertEqual(lines.load(), ledger)
        self.assertEqual(list(ledger['e1']['open']), ['h2h'])
        self.assertIn('not configured', problem)


class WorkflowTests(unittest.TestCase):
    def test_ahl_runs_separately_after_nhl_and_blocks_nothing(self):
        for name, gate in (('morning-picks.yml', "needs.gate.outputs.refresh == 'true'"), ('afternoon-refresh.yml', "needs.gate.outputs.nhl == 'true'")):
            source = (ROOT / '.github/workflows' / name).read_text()
            job = re.search(r'\n  ahl:\n(.*?)(?=\n  \w|\n\n|\Z)', source, re.S)[1]
            self.assertIn('needs: [gate, nhl]', job)
            self.assertIn(gate, job)
            self.assertIn('continue-on-error: true', job)
            self.assertIn('gh workflow run ahl-daily.yml --ref main', job)
            self.assertFalse(re.search(r'needs: \[[^\]]*\bahl\b', source), name)


if __name__ == '__main__':
    unittest.main()
