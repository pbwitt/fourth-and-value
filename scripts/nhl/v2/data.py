"""Official per-game data with immutable raw snapshots and explicit availability."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import requests

UTC = timezone.utc
ROOT = Path(__file__).resolve().parents[3]
ET = ZoneInfo('America/New_York')


def history_day(now):
    """Exclusive game-date boundary: completed dates before today Eastern."""
    return now.astimezone(ET).date().isoformat()


def iso(dt):
    return dt.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def stamp(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Timezone required')
    return dt.astimezone(UTC)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class ReportUnavailable(RuntimeError):
    """An official report could not be fetched. The message names the report and the last
    failure (HTTP status or exception type) only: never a URL, query or credential, so it
    is safe to publish in feed status and job logs."""


# The stats API serves a full refresh as ~200 sequential pages, so one brief refusal on any
# page used to fail the whole model. Retries wait longer each time (or as long as the API
# asks, capped) before giving up; a descriptive User-Agent replaces the library default.
HEADERS = {'User-Agent': 'FourthAndValue/1.0 (+https://fourthandvalue.com)', 'Accept': 'application/json'}
RETRY_DELAYS = (2, 5, 15, 30, 60)
MAX_RETRY_AFTER = 60


def retry_after(response):
    """Seconds the API asked us to wait, if it said so in whole seconds."""
    value = response.headers.get('Retry-After') if response is not None else None
    try:
        return max(0, min(int(value), MAX_RETRY_AFTER))
    except (TypeError, ValueError):
        return None


def fetch_report(kind, season, root, through=None, after=None):
    """Fetch paginated report; never put credentials in requests or manifests."""
    rows, pages = [], []
    start = 0
    while True:
        params = dict(isAggregate='false', isGame='true', start=start, limit=-1,
                      sort=json.dumps([dict(property='gameId',direction='ASC'), dict(property='playerId' if kind in ('skater', 'goalie') else 'teamId',direction='ASC')]),
                      cayenneExp=f'seasonId={season} and gameTypeId=2')
        if through:
            params['cayenneExp'] += f' and gameDate<"{through}"'
        if after:
            params['cayenneExp'] += f' and gameDate>="{after}"'
        url = f'https://api.nhle.com/stats/rest/en/{kind}/summary'
        payload = None
        attempts = len(RETRY_DELAYS) + 1
        for attempt in range(attempts):
            response = None
            try:
                response = requests.get(url, params=params, headers=HEADERS, timeout=60)
                response.raise_for_status()
                payload = response.json()
                break
            except requests.HTTPError:
                detail = f'HTTP {response.status_code}'
            except requests.RequestException as error:
                detail = type(error).__name__
            except ValueError:
                detail = 'invalid JSON'
            # 400 is the API refusing the query itself ("Unsupported request"), not a brief
            # refusal: since 2026-12-17 every filtered report gets one. Retrying only adds
            # minutes to the morning job before the box-score source takes over.
            if attempt == attempts - 1 or (response is not None and response.status_code == 400):
                raise ReportUnavailable(f'Official {kind} report unavailable for {season}: '
                                        f'{detail} after {attempt + 1} attempts') from None
            delay = retry_after(response)
            delay = RETRY_DELAYS[attempt] if delay is None else delay
            print(f'NHL {kind} report page {start}: {detail}; retry {attempt + 1} in {delay}s', flush=True)
            time.sleep(delay)
        if not isinstance(payload.get('data'), list) or 'total' not in payload:
            raise ValueError('Unexpected NHL report schema')
        if payload['total'] >= 10000:
            raise ValueError('NHL report hits 10,000 row cap; use smaller date partitions')
        received = iso(datetime.now(UTC))
        sha = digest(payload)
        path = Path(root) / 'raw' / f'{kind}-{season}-{start}-{sha[:16]}.json'
        if not path.exists():
            write_json(path, dict(source_url=url, query=params, source_published_at=None,
                                 ingested_at=received, sha256=sha, payload=payload))
        pages.append(dict(path=str(path.relative_to(root)), sha256=sha, ingested_at=received))
        rows.extend(payload['data'])
        start = len(rows)
        if start >= int(payload['total']):
            break
        if not payload['data']:
            raise ValueError('Incomplete NHL pagination')
        time.sleep(.15)
    return rows, pages


# --- Box-score source -------------------------------------------------------------------
# On 2026-12-17 the stats API began answering every filtered report ("seasonId=...",
# "gameDate...") with HTTP 400 "Unsupported request". The NHL's own game centre still
# publishes each final game's box score, so the same per-game rows are rebuilt from there:
# the schedule lists the season's final games, the box score gives scores, shots, skater and
# goalie lines, the right rail gives power plays, and team rosters give full player names.
# Rows keep the stats-report field names so normalize() and the goalie history are unchanged.
WEB = 'https://api-web.nhle.com/v1'
WEB_WORKERS = 4
_SOURCE, _SCHEDULE, _GAMES, _NAMES = {}, {}, {}, {}


def _web_json(url, label):
    """GET one game-centre document with the stats report's retry rules."""
    attempts = len(RETRY_DELAYS) + 1
    for attempt in range(attempts):
        response = None
        try:
            response = requests.get(url, headers=HEADERS, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.HTTPError:
            detail = f'HTTP {response.status_code}'
        except requests.RequestException as error:
            detail = type(error).__name__
        except ValueError:
            detail = 'invalid JSON'
        if attempt == attempts - 1 or (response is not None and response.status_code in (400, 404)):
            raise ReportUnavailable(f'Official {label} unavailable: {detail} after {attempt + 1} attempts') from None
        delay = retry_after(response)
        delay = RETRY_DELAYS[attempt] if delay is None else delay
        print(f'NHL {label}: {detail}; retry {attempt + 1} in {delay}s', flush=True)
        time.sleep(delay)


def _web_cached(root, name, url, label, final=lambda payload: True):
    """A game-centre document saved like the stats pages; final games never change."""
    path = Path(root) / 'raw' / 'gamecenter' / name
    if path.exists():
        saved = json.loads(path.read_text())
        return saved['payload'], dict(path=str(path.relative_to(root)), sha256=saved['sha256'],
                                      ingested_at=saved['ingested_at'])
    payload = _web_json(url, label)
    received, sha = iso(datetime.now(UTC)), digest(payload)
    page = dict(path=str(path.relative_to(root)), sha256=sha, ingested_at=received)
    if final(payload):
        write_json(path, dict(source_url=url, query=None, source_published_at=None,
                              ingested_at=received, sha256=sha, payload=payload))
    return payload, page


def season_games(season, through=None):
    """{game id: game date} for the season's final regular-season games before `through`."""
    key = (season, through)
    if key not in _SCHEDULE:
        year = season // 10000
        day = datetime(year, 9, 1).date()
        end = datetime.fromisoformat(through).date() if through else datetime(year + 1, 7, 1).date()
        games = {}
        while day < end:
            payload = _web_json(f'{WEB}/schedule/{day.isoformat()}', f'NHL schedule for {season}')
            if not isinstance(payload, dict) or not isinstance(payload.get('gameWeek'), list):
                raise ValueError('Unexpected NHL schedule schema')
            for week_day in payload['gameWeek']:
                for game in week_day.get('games') or []:
                    if (game.get('gameType') == 2 and game.get('season') == season
                            and game.get('gameState') in ('OFF', 'FINAL')
                            and (through is None or week_day['date'] < through)):
                        games[int(game['id'])] = week_day['date']
            day += timedelta(days=7)
        _SCHEDULE[key] = games
    return _SCHEDULE[key]


def _game(gid, root):
    """Box score and right rail for one final game (memoized; saved once final)."""
    if gid not in _GAMES:
        box, box_page = _web_cached(root, f'{gid}-boxscore.json', f'{WEB}/gamecenter/{gid}/boxscore',
                                    f'box score {gid}', lambda p: p.get('gameState') == 'OFF')
        rail, rail_page = _web_cached(root, f'{gid}-right-rail.json', f'{WEB}/gamecenter/{gid}/right-rail',
                                      f'game summary {gid}',
                                      lambda p: any(s.get('category') == 'powerPlay' for s in p.get('teamGameStats') or []))
        _GAMES[gid] = (box, rail, [box_page, rail_page])
    return _GAMES[gid]


def _games(season, root, through=None, after=None):
    wanted = sorted(gid for gid, day in season_games(season, through).items() if not after or day >= after)
    missing = [gid for gid in wanted if gid not in _GAMES]
    if missing:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(WEB_WORKERS) as pool:
            list(pool.map(lambda gid: _game(gid, root), missing))
    return [(gid,) + _GAMES[gid] for gid in wanted]


def _initials(name):
    """A box-score short name ('C. McDavid'), not a full one ('J.J. Moser', 'Connor McDavid')."""
    first = str(name).split(' ', 1)[0]
    return len(first) == 2 and first.endswith('.')


def _full_names(season, root, abbrevs):
    """Player id -> 'First Last'. Props are matched to players by name, so names already
    saved from the stats report come first, then season rosters; the box score's initials
    are only a last resort."""
    memo = _NAMES.setdefault(season, dict(ids={}, rosters=set(), saved=False))
    names = memo['ids']
    saved = Path(root) / f'{season}.json'
    if saved.exists() and not memo['saved']:
        for row in json.loads(saved.read_text()).get('players') or []:
            if row.get('player') and not _initials(row['player']):
                names.setdefault(int(row['player_id']), row['player'])
        memo['saved'] = True
    for abbrev in sorted(set(abbrevs) - memo['rosters']):
        try:
            roster = _web_json(f'{WEB}/roster/{abbrev}/{season}', f'{abbrev} roster')
        except ReportUnavailable as error:
            print(f'NHL names: {error}; box-score initials kept for that roster', flush=True)
            roster = {}
        for group in ('forwards', 'defensemen', 'goalies'):
            for p in roster.get(group) or []:
                first, last = (p.get('firstName') or {}).get('default'), (p.get('lastName') or {}).get('default')
                if p.get('id') and first and last:
                    names.setdefault(int(p['id']), f'{first} {last}')
        memo['rosters'].add(abbrev)
    return names


def _toi_seconds(value):
    minutes, seconds = str(value or '0:00').split(':')
    return int(minutes) * 60 + int(seconds)


def _power_plays(gid, rail):
    """{side: (goals, opportunities)} from the right rail, or None if it is not published."""
    for stat in rail.get('teamGameStats') or []:
        if stat.get('category') == 'powerPlay':
            out = {}
            for side in ('home', 'away'):
                goals, chances = str(stat[side + 'Value']).split('/')
                out[side] = (int(goals), int(chances))
            return out
    return None


def _team_rows(gid, box, rail):
    outcome = (box.get('gameOutcome') or {}).get('lastPeriodType')
    if outcome not in ('REG', 'OT', 'SO') or box.get('gameState') not in ('OFF', 'FINAL'):
        raise ValueError(f'Unexpected NHL box score state: {gid}')
    teams = {side: box[side + 'Team'] for side in ('home', 'away')}
    score = {side: int(teams[side]['score']) for side in teams}
    if score['home'] != score['away']:
        winner = max(score, key=score.get)
    else:   # a shootout total that leaves out the deciding goal: the winning goalie decides
        decisions = {side: {g.get('decision') for g in box['playerByGameStats'][side + 'Team'].get('goalies') or []}
                     for side in teams}
        winners = [side for side in teams if 'W' in decisions[side]]
        if outcome != 'SO' or len(winners) != 1:
            raise ValueError(f'Nonfinal tied NHL game: {gid}')
        winner = winners[0]
    goals = dict(score)
    # The stats report counts no goal for a shootout: both teams keep the tied total.
    if outcome == 'SO' and goals[winner] == min(score.values()) + 1:
        goals[winner] -= 1
    pp = _power_plays(gid, rail)
    rows = []
    for side, opp, code in (('home', 'away', 'H'), ('away', 'home', 'R')):
        team, won = teams[side], side == winner
        own, against = (pp[side], pp[opp]) if pp else (None, None)
        rows.append(dict(gameId=gid, teamId=int(team['id']), homeRoad=code, gameDate=box['gameDate'],
                         teamFullName=f"{team['placeName']['default']} {team['commonName']['default']}",
                         goalsFor=goals[side], goalsAgainst=goals[opp], wins=int(won),
                         winsInRegulation=int(won and outcome == 'REG'),
                         winsInShootout=int(won and outcome == 'SO'),
                         shotsForPerGame=float(team['sog']),
                         powerPlayPct=own[0] / own[1] if own and own[1] else None,
                         penaltyKillPct=1 - against[0] / against[1] if against and against[1] else None))
    return rows


def _player_rows(kind, gid, box, names):
    rows = []
    for side, code in (('home', 'H'), ('away', 'R')):
        lines = box['playerByGameStats'][side + 'Team']
        abbrev = box[side + 'Team']['abbrev']
        groups = ('goalies',) if kind == 'goalie' else ('forwards', 'defense')
        for p in (p for group in groups for p in lines.get(group) or []):
            pid = int(p['playerId'])
            name = names.get(pid) or (p.get('name') or {}).get('default') or str(pid)
            if kind == 'goalie':
                if _toi_seconds(p.get('toi')) <= 0:
                    continue   # a dressed backup who never played has no report row
                rows.append(dict(gameId=gid, playerId=pid, goalieFullName=name, homeRoad=code,
                                 teamAbbrev=abbrev, gamesStarted=int(bool(p.get('starter'))),
                                 shotsAgainst=int(p.get('shotsAgainst') or 0),
                                 goalsAgainst=int(p.get('goalsAgainst') or 0)))
            else:
                rows.append(dict(gameId=gid, playerId=pid, skaterFullName=name,
                                 positionCode=p.get('position') or 'U', homeRoad=code, teamAbbrev=abbrev,
                                 timeOnIcePerGame=_toi_seconds(p.get('toi')), shots=int(p.get('sog') or 0),
                                 goals=int(p['goals']), assists=int(p['assists']), points=int(p['points'])))
    return rows


def boxscore_report(kind, season, root, through=None, after=None):
    """Stats-report rows (team, skater or goalie) rebuilt from game-centre box scores."""
    games = _games(season, root, through, after)
    names = {} if kind == 'team' else _full_names(
        season, root, {box[s + 'Team']['abbrev'] for _, box, _, _ in games for s in ('home', 'away')})
    rows, sources = [], []
    for gid, box, rail, game_pages in games:
        if box.get('season') != season or box.get('gameType') != 2:
            raise ValueError(f'Box score from another season or game type: {gid}')
        rows.extend(_team_rows(gid, box, rail) if kind == 'team' else _player_rows(kind, gid, box, names))
        sources.extend(game_pages)
    if kind == 'team':
        missing = sum(1 for r in rows if r['powerPlayPct'] is None and r['penaltyKillPct'] is None)
        print(f'NHL box scores {season}: {len(games)} games; power-play counts missing for {missing // 2}', flush=True)
    return rows, [report_page(kind, season, root, rows, sources, through, after)]


def report_page(kind, season, root, rows, sources, through=None, after=None):
    """Save rebuilt rows as one page shaped like a stats-report page.

    Readers of manifest pages (the run archive, market results, restore.py) take
    payload['data'] and tell team pages by '/team/' in source_url; they keep working
    unchanged, and the archive copies one page per report instead of every box score.
    The game-centre documents the rows came from are listed by path and checksum."""
    payload = dict(data=rows, total=len(rows))
    sha = digest(payload)
    path = Path(root) / 'raw' / f'{kind}-{season}-gamecenter-{sha[:16]}.json'
    if path.exists():
        received = json.loads(path.read_text())['ingested_at']
    else:
        received = iso(datetime.now(UTC))
        write_json(path, dict(source_url=f'{WEB}/gamecenter (box scores rebuilt as /{kind}/summary rows)',
                              query=dict(season=season, through=through, after=after),
                              source_published_at=None, ingested_at=received, sha256=sha,
                              payload=payload, sources=sources))
    return dict(path=str(path.relative_to(root)), sha256=sha, ingested_at=received)


def fetch_rows(kind, season, root, through=None, after=None):
    """The official report while it answers, else the same rows from box scores.

    The choice is made once per season and process, so a season's team, skater and goalie
    rows never mix sources within a run."""
    if _SOURCE.get(season) != 'gamecenter_boxscore':
        try:
            rows, pages = fetch_report(kind, season, root, through, after)
            _SOURCE[season] = 'official_report'
            return rows, pages
        except ReportUnavailable as error:
            if _SOURCE.get(season) == 'official_report':
                raise
            print(f'{error}; using game-centre box scores', flush=True)
            _SOURCE[season] = 'gamecenter_boxscore'
    return boxscore_report(kind, season, root, through, after)


def normalize(team_rows, player_rows, season):
    """Statistics dates describe completed events, not original publication times."""
    groups = {}
    for row in team_rows:
        key = int(row['gameId'])
        groups.setdefault(key, []).append(row)
    games = []
    for gid, pair in groups.items():
        if len(pair) != 2 or {r['homeRoad'] for r in pair} != {'H', 'R'}:
            raise ValueError(f'Incomplete/duplicate team pair: {gid}')
        h, a = sorted(pair, key=lambda r:r['homeRoad'])
        if h['goalsFor'] != a['goalsAgainst'] or a['goalsFor'] != h['goalsAgainst']:
            raise ValueError(f'Inconsistent final score: {gid}')
        so = bool(h['winsInShootout'] or a['winsInShootout'])
        if h['goalsFor'] == a['goalsFor'] and not so:
            raise ValueError(f'Nonfinal tied NHL game: {gid}')
        # Reconstructed evaluation assumption, NOT the NHL's publication time.
        # Live inference may use a verified observation before this assumed cutoff.
        available = iso(datetime.fromisoformat(h['gameDate']).replace(tzinfo=UTC) + timedelta(days=1, hours=12))
        if h['wins']+a['wins'] != 1:
            raise ValueError(f'Nonfinal winner state: {gid}')
        # An OT empty-net loss can be recorded as a regulation loss in standings.
        extra = h['winsInRegulation']+a['winsInRegulation'] == 0
        game = dict(game_id=gid, season=season, game_type=2, game_date=h['gameDate'],
                    available_at=available, source_published_at=None,
                    availability_basis='reconstructed_next_day_12UTC',
                    home_id=int(h['teamId']), away_id=int(a['teamId']),
                    home_team=h['teamFullName'], away_team=a['teamFullName'],
                    home_score=int(h['goalsFor'])+int(so and h['wins']),
                    away_score=int(a['goalsFor'])+int(so and a['wins']),
                    extra_time=extra, shootout=so)
        for side, r in [('home', h), ('away', a)]:
            score = int(r['goalsFor'])
            game[side + '_reg_goals'] = score - int(extra and not so and r['wins'] == 1)
            game[side + '_shots'] = float(r['shotsForPerGame'])
            game[side + '_pp_pct'] = r.get('powerPlayPct')
            game[side + '_pk_pct'] = r.get('penaltyKillPct')
        games.append(game)
    by_game = {g['game_id']:g for g in games}
    players, seen = [], set()
    for row in player_rows:
        gid, pid = int(row['gameId']), int(row['playerId'])
        if (gid, pid) in seen:
            raise ValueError(f'Duplicate player-game: {gid}/{pid}')
        seen.add((gid, pid))
        g = by_game.get(gid)
        if not g:
            raise ValueError(f'Player without team game: {gid}')
        # Zero-TOI rows cannot establish participation. DNP is a void, not a zero outcome.
        toi = float(row.get('timeOnIcePerGame') or 0) / 60
        if toi <= 0:
            continue
        if int(row['points']) != int(row['goals']) + int(row['assists']):
            raise ValueError('Inconsistent player points')
        players.append(dict(game_id=gid, player_id=pid, player=row['skaterFullName'],
                            position=row.get('positionCode', 'U'), season=season,
                            game_date=g['game_date'], available_at=g['available_at'],
                            source_published_at=None, toi=toi,
                            home=row['homeRoad'] == 'H', team_abbrev=row.get('teamAbbrev'),
                            team_id=g['home_id'] if row['homeRoad'] == 'H' else g['away_id'],
                            shots=int(row['shots']), goals=int(row['goals']),
                            assists=int(row['assists']), points=int(row['points'])))
    return sorted(games, key=lambda g:(g['game_date'],g['game_id'])), sorted(players, key=lambda r:(r['game_date'],r['game_id'],r['player_id']))


def collect(seasons, root, through=None):
    root = Path(root)
    for season in seasons:
        teams, tp = fetch_rows('team', season, root, through)
        players, pp = [], []
        year = season // 10000
        # The API silently caps reports at 10,000 rows. Monthly partitions avoid truncation.
        for month in range(9, 19):
            y, m = year + (month-1)//12, (month-1)%12+1
            lo = f'{y}-{m:02}-01'
            hi = f'{y+int(m==12)}-{m%12+1:02}-01'
            if through and lo >= through:
                continue
            part, pages = fetch_rows('skater', season, root, min(through,hi) if through else hi,lo)
            players.extend(part); pp.extend(pages)
        games, skaters = normalize(teams, players, season)
        manifest = dict(schema_version=1, season=season, ingested_at=iso(datetime.now(UTC)),
                        source=_SOURCE.get(season, 'official_report'),
                        through=through, pages=tp+pp, games=len(games), players=len(skaters),
                        data_sha256=digest([games, skaters]), vintage_verified=False)
        write_json(root / f'{season}.json', dict(manifest=manifest, games=games, players=skaters))
        print(f'{season}: {len(games)} games; {len(skaters)} skater appearances; {len(tp)+len(pp)} source pages', flush=True)


def load(root, seasons=None):
    games, players, manifests = [], [], []
    for path in sorted(Path(root).glob('20??????.json')):
        if seasons and int(path.stem) not in seasons:
            continue
        data = json.loads(path.read_text())
        if digest([data['games'],data['players']]) != data['manifest']['data_sha256']:
            raise ValueError(f'History checksum mismatch: {path.name}')
        games.extend(data['games']); players.extend(data['players']); manifests.append(data['manifest'])
    return games, players, manifests


def observed_history(games, players, manifests, asof):
    """Use already retrieved final results in live inference without rewriting backtests.

    Stored history keeps its reconstructed timestamps. Only when that assumption
    lies after a real observation do these live copies use the observation instead.
    Never claim an original publication time or make a later retrieval available
    to an earlier decision. The conservative chronology for older games is retained
    for the reconstructed player forecast ledger.
    """
    observed = {m['season']: stamp(m['ingested_at']) for m in manifests}
    if any(when > asof for when in observed.values()):
        raise ValueError('History observed after the live decision')
    copies, by_game = [], {}
    for game in games:
        when = observed[game['season']]
        if game['game_date'] >= history_day(when):
            raise ValueError('Live history must contain only earlier completed dates')
        current = dict(game, observed_at=iso(when))
        if (game.get('availability_basis') == 'reconstructed_next_day_12UTC'
                and stamp(game['available_at']) > when):
            current.update(available_at=iso(when),
                           reconstructed_available_at=game['available_at'],
                           availability_basis='observed_final_report')
        copies.append(current)
        by_game[game['game_id']] = current
    appearances = []
    for row in players:
        game = by_game[row['game_id']]
        current = dict(row, observed_at=game['observed_at'])
        if game.get('availability_basis') == 'observed_final_report':
            current.update(available_at=game['available_at'],
                           reconstructed_available_at=row['available_at'],
                           availability_basis='observed_final_report')
        appearances.append(current)
    return copies, appearances


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seasons', nargs='+', type=int, default=[20222023,20232024,20242025,20252026])
    parser.add_argument('--root', type=Path, default=ROOT/'data/nhl/v2/history')
    parser.add_argument('--through', help='Exclusive game-date cutoff, YYYY-MM-DD')
    args = parser.parse_args()
    collect(args.seasons, args.root, args.through)
