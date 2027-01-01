import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import game_lines

NOW = datetime(2027, 1, 2, 12, 30, tzinfo=timezone.utc)   # 7:30 a.m. EST
iso = lambda t: t.isoformat().replace('+00:00', 'Z')


def quotes(book, over, under, line=220.5, at=NOW, start=NOW + timedelta(hours=8), **extra):
    return [dict(event_id='g1', game='Away @ Home', commence_time=iso(start), market='totals', side=side, line=line, price=price,
                 book=book, book_label=book.upper(), quoted_at=iso(at), model_probability=p, model_push_probability=0.0, model_mean=221.3, **extra)
            for side, price, p in (('Over', over, .52), ('Under', under, .48))]


class Pinnacle:
    """Stands in for the paid client; records each request."""
    def __init__(self, over=-105, under=-115, line=220.5):
        self.calls, self.log = [], []
        self.event = dict(id='g1', commence_time=iso(NOW + timedelta(hours=8)), bookmakers=[dict(key='pinnacle', last_update=iso(NOW), markets=[
            dict(key='totals', outcomes=[dict(name='Over', price=over, point=line), dict(name='Under', price=under, point=line)])])])

    def get(self, path, **params):
        self.calls.append(path)
        return [self.event]


class GameLinesTests(unittest.TestCase):
    def board(self, rows, client=None, kind='morning', previous=None, now=NOW):
        with tempfile.TemporaryDirectory() as tmp:
            for path, body in (('docs/nba/data/latest.json', dict(rows=rows)), (str(game_lines.OUT), previous or {})):
                (Path(tmp) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / path).write_text(json.dumps(body))
            return game_lines.build(tmp, now, client, kind)

    def test_every_game_is_listed_and_only_sports_with_prices_are_bought(self):
        client = Pinnacle()
        board = self.board(quotes('a', -110, -110) + quotes('b', -108, -112), client)
        self.assertEqual(client.calls, ['basketball_nba/odds'])
        row = board['totals'][0]
        fair = (105 / 205) / (105 / 205 + 115 / 215)
        self.assertAlmostEqual(row['pinnacle_over'], fair, 4)
        self.assertEqual((row['best']['over']['price'], row['best']['under']['price'], row['value'], row['projection']), (-108, -110, None, 221.3))
        self.assertEqual({(x['side'], x['line']) for x in board['lines']}, {('Over', 220.5), ('Under', 220.5)})

    def test_value_needs_one_percent_against_pinnacle_from_a_fresh_price(self):
        good = quotes('a', -110, 102) + quotes('b', -108, -112)
        # Under: Pinnacle's fair chance is about 51.1%, so +102 is worth about 3%.
        found = self.board(good, Pinnacle())['totals'][0]['value']
        self.assertEqual((found['side'], found['price'], found['book']), ('Under', 102, 'A'))
        self.assertTrue(.01 <= found['ev'] <= .05)
        stale = quotes('a', -110, 102, at=NOW - timedelta(hours=3)) + quotes('b', -108, -112) + quotes('c', -108, -112)
        self.assertIsNone(self.board(stale, Pinnacle())['totals'][0]['value'])
        self.assertIsNone(self.board(quotes('a', -110, 102), Pinnacle())['totals'][0]['value'], 'one book is never compared')
        self.assertIsNone(self.board(quotes('a', -110, 250) + quotes('b', -108, -112), Pinnacle())['totals'][0]['value'], 'an outlier is not value')

    def test_without_pinnacle_the_us_median_is_shown_and_nothing_is_flagged(self):
        rows = quotes('a', -110, 102) + quotes('b', -108, -112)
        for board in (self.board(rows), self.board(rows, Pinnacle(line=222.5))):
            row = board['totals'][0]
            self.assertIsNone(row['pinnacle_over'])
            self.assertIsNone(row['value'])
            self.assertIsNotNone(row['market_over'])
        self.assertEqual(row['pinnacle_line'], 222.5)
        self.assertEqual(self.board(rows)['status'], 'unavailable')

    def test_only_todays_unstarted_games(self):
        late = quotes('a', -110, -110, start=NOW + timedelta(hours=26)) + quotes('b', -110, -110, start=NOW - timedelta(minutes=5))
        self.assertEqual(self.board(late)['totals'], [])

    def test_afternoon_keeps_the_morning_row_for_a_sport_not_refreshed(self):
        rows = quotes('a', -110, -110) + quotes('b', -108, -112)
        morning = self.board(rows, Pinnacle())
        client, later = Pinnacle(), NOW + timedelta(hours=7)
        self.assertEqual(self.board(rows, client, 'afternoon', morning, later)['totals'], morning['totals'])
        self.assertEqual(client.calls, [], 'no credits for prices too old to compare')


if __name__ == '__main__':
    unittest.main()
