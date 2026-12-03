"""NFL season schedules from nflverse's games.csv.

A drop-in for nfl_data_py.import_schedules, which reads a fixed habitatring.com copy of
this file. That host stopped serving it in late November 2026 (302 to a 404), which
failed the NFL refresh's week selection every morning from November 28. The nflverse
repository is the file's maintained home and is already used by the backtest and
calibration scripts.
"""
import pandas as pd

GAMES_URL = 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv'


def import_schedules(years, source=GAMES_URL):
    """Every game in `years` (a list or range of seasons), as import_schedules returned it.
    A season not yet released is empty, not an error: the week selection reports no
    active week in the offseason."""
    if not isinstance(years, (list, range)):
        raise ValueError('Input must be list or range.')
    if min(years) < 1999:
        raise ValueError('Data not available before 1999.')
    schedule = pd.read_csv(source)
    return schedule[schedule['season'].isin(years)]
