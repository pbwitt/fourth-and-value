"""Box-score fallback for the NHL stats report (HTTP 400 "Unsupported request" since 2026-12-17).

Fixtures follow the game-centre documents for CGY at TBL on 2026-12-17 (4-3 Lightning in
overtime, 28-41 shots, each side 0/2 on the power play), trimmed to a few players per side.
"""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from nhl.v2 import data, goalies
from nhl.v2.data import ReportUnavailable

SEASON = 20262027
WEB = data.WEB


def skater(pid, initials, pos, goals=0, assists=0, sog=0, toi='15:00'):
    return dict(playerId=pid, name={'default': initials}, position=pos, goals=goals, assists=assists,
                points=goals + assists, sog=sog, toi=toi)


def goalie(pid, initials, toi, starter, shots=0, against=0, decision=None):
    g = dict(playerId=pid, name={'default': initials}, position='G', toi=toi, starter=starter,
             shotsAgainst=shots, goalsAgainst=against, saves=shots - against)
    if decision:
        g['decision'] = decision
    return g


def team(tid, abbrev, place, common, score, sog):
    return dict(id=tid, abbrev=abbrev, placeName={'default': place}, commonName={'default': common},
                score=score, sog=sog)


def box(gid, day, home, away, outcome, home_lines, away_lines):
    return dict(id=gid, season=SEASON, gameType=2, gameDate=day, gameState='OFF', homeTeam=home, awayTeam=away,
                playerByGameStats=dict(homeTeam=home_lines, awayTeam=away_lines),
                gameOutcome=dict(lastPeriodType=outcome))


def rail(home_pp, away_pp):
    return dict(teamGameStats=[dict(category='sog', awayValue=0, homeValue=0),
                               dict(category='powerPlay', awayValue=away_pp, homeValue=home_pp)])


OT = box(2026020552, '2026-12-17', team(14, 'TBL', 'Tampa Bay', 'Lightning', 4, 41),
         team(20, 'CGY', 'Calgary', 'Flames', 3, 28), 'OT',
         dict(forwards=[skater(8477404, 'J. Guentzel', 'C', goals=1, sog=5, toi='24:44'),
                        skater(8476878, 'Z. Girgensons', 'C', goals=1, sog=2, toi='14:44'),
                        skater(8478519, 'A. Cirelli', 'C', goals=1, assists=1, sog=2, toi='17:38'),
                        skater(8484770, "S. O'Reilly", 'R', goals=1, sog=2, toi='14:24')],
              defense=[skater(8482655, 'J. Moser', 'D', assists=1, toi='20:44')],
              goalies=[goalie(8481544, 'M. Sogaard', '00:00', False),
                       goalie(8483710, 'D. Hildeby', '61:56', True, 28, 3, 'W')]),
         dict(forwards=[skater(8474150, 'M. Backlund', 'C', goals=1, sog=3, toi='18:52'),
                        skater(8481028, 'M. Pospisil', 'C', goals=1, sog=1, toi='13:44'),
                        skater(8480797, 'J. Farabee', 'L', goals=1, sog=2, toi='17:30')],
              defense=[skater(8483495, 'S. Nemec', 'D', sog=3, toi='23:40'),
                       skater(8400001, 'X. Scratch', 'D', toi='00:00')],
              goalies=[goalie(8482445, 'D. Cooley', '00:00', False),
                       goalie(8481692, 'D. Wolf', '63:38', True, 41, 4, 'O')]))
REG = box(2026020555, '2026-12-17', team(15, 'WSH', 'Washington', 'Capitals', 1, 24),
          team(17, 'DET', 'Detroit', 'Red Wings', 4, 23), 'REG',
          dict(forwards=[skater(8479385, 'J. Kyrou', 'R', goals=1, sog=4)], defense=[],
               goalies=[goalie(8478492, 'L. Thompson', '57:00', True, 22, 3, 'L'),
                        goalie(8480000, 'C. Lindgren', '03:00', False, 0, 0)]),
          dict(forwards=[skater(8479337, 'A. DeBrincat', 'R', goals=1, sog=5)], defense=[],
               goalies=[goalie(8484000, 'J. Gibson', '60:00', True, 24, 1, 'W')]))
# A shootout reported with the deciding goal in the total (3-2) and one reported tied (2-2).
SO = box(2026020600, '2026-12-18', team(6, 'BOS', 'Boston', 'Bruins', 3, 30),
         team(19, 'STL', 'St. Louis', 'Blues', 2, 27), 'SO',
         dict(forwards=[skater(8479987, 'M. Geekie', 'C', goals=2, sog=4)], defense=[],
              goalies=[goalie(8476999, 'J. Swayman', '65:00', True, 27, 2, 'W')]),
         dict(forwards=[skater(8482745, 'M. McTavish', 'C', goals=2, sog=3)], defense=[],
              goalies=[goalie(8479406, 'J. Hofer', '65:00', True, 30, 2, 'O')]))
SO_TIED = json.loads(json.dumps(SO))
SO_TIED.update(id=2026020601, gameDate='2026-12-18')
SO_TIED['homeTeam']['score'] = 2

RAILS = {2026020552: rail('0/2', '0/2'), 2026020555: rail('0/3', '1/4'), 2026020600: rail('1/2', '0/0'),
         2026020601: rail('1/2', '0/0')}
BOXES = {b['id']: b for b in (OT, REG, SO, SO_TIED)}
SCHEDULE = {'gameWeek': [
    {'date': '2026-12-17', 'games': [dict(id=2026020552, gameType=2, season=SEASON, gameState='OFF'),
                                     dict(id=2026020555, gameType=2, season=SEASON, gameState='OFF'),
                                     dict(id=2026010001, gameType=1, season=SEASON, gameState='OFF')]},
    {'date': '2026-12-18', 'games': [dict(id=2026020600, gameType=2, season=SEASON, gameState='OFF'),
                                     dict(id=2026020601, gameType=2, season=SEASON, gameState='OFF')]},
    {'date': '2026-12-19', 'games': [dict(id=2026020700, gameType=2, season=SEASON, gameState='FUT')]}]}
ROSTERS = {'TBL': dict(forwards=[dict(id=8477404, firstName={'default': 'Jake'}, lastName={'default': 'Guentzel'}),
                                 dict(id=8484770, firstName={'default': 'Sam'}, lastName={'default': "O'Reilly"})],
                       defensemen=[dict(id=8482655, firstName={'default': 'J.J.'}, lastName={'default': 'Moser'})],
                       goalies=[dict(id=8483710, firstName={'default': 'Dennis'}, lastName={'default': 'Hildeby'})])}


class Response:
    def __init__(self, status=200, payload=None):
        self.status_code, self.payload, self.headers = status, payload, {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f'{self.status_code}')

    def json(self):
        return self.payload


class Api:
    """Routes requests: the stats report refuses every query; the game centre answers."""
    def __init__(self, stats_status=400):
        self.calls, self.stats_status = [], stats_status

    def __call__(self, url, **kwargs):
        self.calls.append(url)
        if url.startswith('https://api.nhle.com/stats/'):
            if self.stats_status != 200:
                return Response(self.stats_status, {'message': 'Unsupported request (SEASON)'})
            return Response(200, dict(data=[], total=0))
        path = url[len(WEB):]
        if path.startswith('/schedule/'):
            return Response(200, SCHEDULE if path == '/schedule/2026-12-15' else {'gameWeek': []})
        if path.startswith('/roster/'):
            abbrev = path.split('/')[2]
            return Response(200, ROSTERS[abbrev]) if abbrev in ROSTERS else Response(404, {})
        gid = int(path.split('/')[2])
        return Response(200, BOXES[gid] if path.endswith('/boxscore') else RAILS[gid])


def reset():
    for memo in (data._SOURCE, data._SCHEDULE, data._GAMES, data._NAMES):
        memo.clear()


class BoxScoreSourceTests(unittest.TestCase):
    def setUp(self):
        reset()
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.addCleanup(reset)
        self.api = Api()
        self.sleeps = []
        for p in (patch('nhl.v2.data.requests.get', side_effect=self.api),
                  patch('nhl.v2.data.time.sleep', side_effect=self.sleeps.append)):
            p.start()
            self.addCleanup(p.stop)

    def rows(self, kind, through='2026-12-19', after=None):
        with patch('nhl.v2.data.season_games', side_effect=self.schedule):
            return data.fetch_rows(kind, SEASON, self.root.name, through, after)

    def schedule(self, season, through=None):
        # One schedule page stands in for the season's weekly pages.
        key = (season, through)
        if key not in data._SCHEDULE:
            payload = data._web_json(f'{WEB}/schedule/2026-12-15', 'schedule')
            data._SCHEDULE[key] = {int(g['id']): d['date'] for d in payload['gameWeek'] for g in d['games']
                                   if g['gameType'] == 2 and g['season'] == season and g['gameState'] == 'OFF'
                                   and d['date'] < through}
        return data._SCHEDULE[key]

    def test_refused_report_is_not_retried(self):
        with self.assertRaisesRegex(ReportUnavailable, r'HTTP 400 after 1 attempts'):
            data.fetch_report('team', SEASON, self.root.name, '2026-12-19')
        self.assertEqual(self.sleeps, [])
        self.assertEqual(len(self.api.calls), 1)

    def test_team_rows_normalize_like_the_stats_report(self):
        teams, pages = self.rows('team')
        skaters, _ = self.rows('skater')
        games, players = data.normalize(teams, skaters, SEASON)
        by_id = {g['game_id']: g for g in games}
        self.assertEqual(set(by_id), {2026020552, 2026020555, 2026020600, 2026020601})
        ot = by_id[2026020552]
        self.assertEqual((ot['home_team'], ot['away_team']), ('Tampa Bay Lightning', 'Calgary Flames'))
        self.assertEqual((ot['home_score'], ot['away_score'], ot['extra_time'], ot['shootout']), (4, 3, True, False))
        self.assertEqual((ot['home_reg_goals'], ot['away_reg_goals']), (3, 3))
        self.assertEqual((ot['home_shots'], ot['away_shots']), (41.0, 28.0))
        self.assertEqual((ot['home_pp_pct'], ot['home_pk_pct'], ot['away_pp_pct'], ot['away_pk_pct']),
                         (0.0, 1.0, 0.0, 1.0))
        reg = by_id[2026020555]
        self.assertEqual((reg['home_score'], reg['away_score'], reg['extra_time']), (1, 4, False))
        self.assertEqual((reg['home_pp_pct'], reg['home_pk_pct'], reg['away_pk_pct']), (0.0, .75, 1.0))
        for gid in (2026020600, 2026020601):   # both ways a shootout total can be reported
            so = by_id[gid]
            self.assertEqual((so['home_score'], so['away_score'], so['shootout'], so['extra_time']), (3, 2, True, True))
            self.assertEqual((so['home_reg_goals'], so['away_reg_goals']), (2, 2))
            self.assertIsNone(so['away_pp_pct'])           # no power plays: as the report's null
            self.assertEqual(so['home_pk_pct'], None)
        self.assertEqual(data._SOURCE[SEASON], 'gamecenter_boxscore')
        # One report-shaped page per report, not one archived object per box score.
        self.assertEqual(len(pages), 1)
        raw = json.loads((Path(self.root.name) / pages[0]['path']).read_text())
        self.assertEqual(raw['payload']['data'], teams)
        self.assertEqual(data.digest(raw['payload']), pages[0]['sha256'])
        self.assertIn('/team/', raw['source_url'])        # how archive readers tell team pages
        self.assertEqual(len(raw['sources']), 8)          # box score + right rail per game, by checksum

    def test_saved_pages_reproduce_the_history_like_the_market_results_reader(self):
        # build_market_results.nhl_results and restore.py: concatenate payload['data'] of every
        # manifest page, team pages first by '/team/' in source_url, then normalize.
        teams, team_pages = self.rows('team')
        skaters, skater_pages = self.rows('skater')
        read_teams, read_skaters = [], []
        for page in team_pages + skater_pages:
            raw = json.loads((Path(self.root.name) / page['path']).read_text())
            self.assertEqual(data.digest(raw['payload']), page['sha256'])
            (read_teams if '/team/' in raw['source_url'] else read_skaters).extend(raw['payload']['data'])
        self.assertEqual(data.digest(list(data.normalize(read_teams, read_skaters, SEASON))),
                         data.digest(list(data.normalize(teams, skaters, SEASON))))

    def test_skaters_keep_full_names_minutes_and_exclude_zero_toi(self):
        saved = Path(self.root.name) / f'{SEASON}.json'
        saved.write_text(json.dumps(dict(players=[dict(player_id=8474150, player='Mikael Backlund'),
                                                  dict(player_id=8481028, player='M. Pospisil')])))
        teams, _ = self.rows('team')
        skaters, _ = self.rows('skater')
        _, players = data.normalize(teams, skaters, SEASON)
        names = {p['player_id']: p['player'] for p in players}
        self.assertEqual(names[8477404], 'Jake Guentzel')          # roster
        self.assertEqual(names[8482655], 'J.J. Moser')
        self.assertEqual(names[8474150], 'Mikael Backlund')        # name saved from the stats report
        self.assertEqual(names[8481028], 'M. Pospisil')            # last resort: box-score initials
        self.assertNotIn(8400001, names)                           # 00:00 on ice is not an appearance
        guentzel = next(p for p in players if p['player_id'] == 8477404)
        self.assertEqual((guentzel['toi'], guentzel['shots'], guentzel['goals'], guentzel['team_abbrev'],
                          guentzel['home'], guentzel['position']), (24 + 44 / 60, 5, 1, 'TBL', True, 'C'))

    def test_skater_partitions_by_date(self):
        teams, _ = self.rows('team')
        early, _ = self.rows('skater', '2026-12-18', '2026-12-01')
        late, _ = self.rows('skater', '2026-12-19', '2026-12-18')
        self.assertEqual({r['gameId'] for r in early}, {2026020552, 2026020555})
        self.assertEqual({r['gameId'] for r in late}, {2026020600, 2026020601})

    def test_goalies_skip_unused_backups_and_join_the_team_history(self):
        teams, _ = self.rows('team')
        skaters, _ = self.rows('skater')
        games, _ = data.normalize(teams, skaters, SEASON)
        rows, _ = self.rows('goalie')
        appearances = goalies.normalize(rows, games)
        ot = {a['player_id']: a for a in appearances if a['game_id'] == 2026020552}
        self.assertEqual(set(ot), {8483710, 8481692})
        self.assertEqual((ot[8483710]['player'], ot[8483710]['started'], ot[8483710]['shots_against'],
                          ot[8483710]['goals_against'], ot[8483710]['team_id']), ('Dennis Hildeby', True, 28, 3, 14))
        relief = [a for a in appearances if a['player_id'] == 8480000]
        self.assertEqual([(a['started'], a['team_id']) for a in relief], [(False, 15)])

    def test_saved_games_are_reused_without_the_network(self):
        self.rows('team')
        reset()
        calls = len(self.api.calls)
        teams, _ = self.rows('team')
        game_calls = [u for u in self.api.calls[calls:] if '/gamecenter/' in u]
        self.assertEqual(game_calls, [])
        self.assertEqual(len(teams), 8)

    def test_a_working_report_is_still_preferred(self):
        self.api.stats_status = 200
        rows, _ = self.rows('team')
        self.assertEqual(rows, [])
        self.assertEqual(data._SOURCE[SEASON], 'official_report')
        self.assertFalse(any('/gamecenter/' in u for u in self.api.calls))

    def test_one_source_per_season_within_a_run(self):
        self.rows('team')
        self.api.stats_status = 200        # the report recovers mid-run: do not mix sources
        before = len(self.api.calls)
        self.rows('skater')
        self.assertFalse(any(u.startswith('https://api.nhle.com/stats/') for u in self.api.calls[before:]))

    def test_market_results_reads_report_pages_and_skips_interim_runs(self):
        import gzip
        import build_market_results as mr
        teams, team_pages = self.rows('team')
        skaters, skater_pages = self.rows('skater')
        games, players = data.normalize(teams, skaters, SEASON)
        archive = Path(self.root.name) / 'archive'
        refs = []
        for page in team_pages + skater_pages:
            raw = json.loads((Path(self.root.name) / page['path']).read_text())
            obj = archive / 'objects' / f"{page['sha256']}.json.gz"
            obj.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(obj, 'wt') as f:
                json.dump(raw, f)
            refs.append(dict(source=f"data/nhl/v2/history/{page['path']}", path=str(obj.relative_to(archive))))
        good = dict(input_objects=refs, history_manifests=[dict(
            season=SEASON, pages=team_pages + skater_pages, data_sha256=data.digest([games, players]))])
        interim = dict(input_objects=[], history_manifests=[dict(
            season=SEASON, pages=[dict(path='raw/gamecenter/2026020552-boxscore.json', sha256='x')],
            data_sha256='x')])
        by_game, by_player = mr.nhl_results([good, interim], SEASON, archive)
        self.assertEqual(set(by_game), {g['game_id'] for g in games})
        self.assertEqual(len(by_player), len(players))

    def test_unfinished_or_unknown_outcomes_are_rejected(self):
        broken = json.loads(json.dumps(OT))
        broken['gameOutcome'] = {}
        with self.assertRaisesRegex(ValueError, 'Unexpected NHL box score state'):
            data._team_rows(broken['id'], broken, RAILS[broken['id']])


if __name__ == '__main__':
    unittest.main()
