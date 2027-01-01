"""Publish an immutable, dated research edition; market refreshes cannot erase it."""
from copy import deepcopy
import json
import subprocess
from zoneinfo import ZoneInfo
from nhl.v2.data import ROOT, iso, digest, stamp, write_json
from nhl.analyst import immutable

ET=ZoneInfo('America/New_York')
# Afternoon editions add new picks from the 4:30 p.m. NHL/MLB prices and record each
# morning pick's price check; they never rewrite the morning edition.
# afternoon-edition-4 / morning-edition-8 (December 14, 2026): a same-offer quote refresh keeps
# its review (briefing-picks.js sameOffer) and NBA quotes stay valid for 150 minutes.
# afternoon-edition-5 / morning-edition-9 (January 1, 2027): NHL and NBA game lines are judged against
# Pinnacle's price at the exact line (pinnacleBlend in docs/assets/briefing-picks.js).
AFTERNOON_POLICY='afternoon-edition-5'
AFTERNOON_SPORTS=('MLB','NHL')
FILES={'morning':'morning-card.json','test':'morning-card.json','afternoon':'afternoon-card.json'}
# NBA joined the card with morning-edition-7. Its feed comes from a separate 6:45 a.m. refresh,
# so while it is new its problems are recorded as notes and never mark an edition incomplete.
OPTIONAL_SPORTS=('NBA',)
# Whole review batches that did not produce assessments.
FAILED_BATCHES=frozenset({'review_unavailable', 'api_key_unavailable', 'expired_during_research',
    'outside_review_window', 'disabled', 'budget_halted'})

def existing_today(root,now,*,include_test=False,kind='morning'):
    """Only a morning edition completes a normal run; tests may reuse either kind."""
    try:
        card=json.loads((root/'docs/briefing'/FILES[kind]).read_text())
        kinds=('afternoon',) if kind=='afternoon' else ('morning','test') if include_test else ('morning',)
        return (card.get('schema_version') == 1 and card.get('kind') in kinds
            and card.get('status') in ('published', 'no_reviewed_candidates')
            and isinstance(card.get('edition_id'), str) and bool(card['edition_id'])
            and isinstance(card.get('rows'), list) and len(card['rows']) <= 10
            and stamp(card['published_at']) <= now
            and card.get('decision_date') == stamp(card['published_at']).astimezone(ET).date().isoformat()
            == now.astimezone(ET).date().isoformat())
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return False


def unfinished_research(board):
    """A sport whose research did not finish: candidates and no completed assessment, or a
    failed batch. On an incomplete morning edition its best unreviewed bets go to the owner
    email, labeled (docs/assets/briefing-picks.js unreviewedShortlist)."""
    count = board.get('candidate_count', len(board.get('candidates', [])))
    done = board.get('reviewed_count', sum(bool(r.get('qualitative_review')) for r in board.get('candidates', [])))
    return bool(count and not done) or bool(FAILED_BATCHES.intersection(
        board.get('batch_statuses', [])+[board.get('review_status', 'not_requested')]))


def research_health(feeds, reviews, selected, now, refresh_results, kind='morning'):
    """Distinguish bounded coverage and a legitimate no-pick day from failures."""
    sports, issues, notes = {}, [], []
    for coverage in selected['coverage']:
        sport = coverage['sport']; board = reviews.get('sports', {}).get(sport, {})
        # Only NHL and MLB refresh in the afternoon; other sports' morning prices have expired.
        if kind == 'afternoon' and sport not in AFTERNOON_SPORTS:
            continue
        feed = feeds.get(sport) or {}
        before = len(issues)
        count = board.get('candidate_count', len(board.get('candidates', [])))
        done = board.get('reviewed_count', sum(bool(r.get('qualitative_review')) for r in board.get('candidates', [])))
        state = board.get('review_status', 'not_requested')
        # A review dropped for breaking a rule leaves its candidate unreviewed; only a
        # whole failed batch ('review_unavailable') marks the research incomplete.
        rejected = sum(bool(r.get('review_rejected')) for r in board.get('candidates', []))
        sports[sport] = dict(review_status=state, candidate_count=count, reviewed_count=done,
            pending_count=max(0, count-done), rejected_count=rejected, source_status=feed.get('status', 'unavailable'),
            refresh_status=refresh_results.get(sport, 'not_supplied'),
            available_at_publication=coverage['available'],
            batch_statuses=board.get('batch_statuses', []), research_unfinished=unfinished_research(board))
        # An explicitly empty, successfully refreshed market feed is not a failure.
        try:
            checked = stamp(feed.get('last_success_at') or feed.get('generated_at'))
            empty_market = (feed.get('status') == 'waiting_for_markets' and not feed.get('rows')
                and not feed.get('model_error') and 0 <= (now-checked).total_seconds() <= 5400)
        except (ValueError, TypeError, AttributeError):
            empty_market = False
        # An afternoon refresh skipped as already done this afternoon is not a failure.
        if refresh_results.get(sport) in (('failure', 'cancelled') if kind == 'afternoon' else ('failure', 'cancelled', 'skipped')):
            issues.append(sport+': refresh failed or did not finish')
        elif not coverage['available'] and not empty_market:
            issues.append(sport+': current feed unavailable or expired')
        # The afternoon reviews only with what the morning left of the daily allowance, so an
        # afternoon without any left publishes no new picks; that is not failed research.
        if count and not done and kind == 'afternoon' and state in ('budget_exhausted', 'review_limit_reached'):
            notes.append(sport+': no daily research allowance left this afternoon; candidates were not reviewed')
        elif count and not done:
            reason={'api_key_unavailable':'analysis unavailable', 'review_unavailable':'analysis unavailable',
                'expired_during_research':'inputs expired during research',
                'budget_exhausted':'daily research allowance reached',
                'budget_halted':'research spending paused'}.get(state,'research did not complete')
            issues.append(sport+': no completed assessments ('+reason+')')
        elif FAILED_BATCHES.intersection(board.get('batch_statuses', [])+[state]):
            issues.append(sport+': some assessments failed')
        if sport in OPTIONAL_SPORTS and len(issues) > before:
            notes.extend(issue+' (not counted against the edition)' for issue in issues[before:])
            del issues[before:]
    discovery=reviews.get('discovery_coverage') or {}
    discovery_without_completion=(discovery.get('slate_games',0) or 0)>0 and not discovery.get('submitted_games') and reviews.get('discovery_status')!='completed'
    # The afternoon edition runs no discovery of its own.
    if kind != 'afternoon' and (reviews.get('discovery_status') in ('api_key_unavailable', 'discovery_unavailable', 'budget_halted') or (discovery_without_completion and not any(s['reviewed_count'] for s in sports.values()))):
        issues.append('Independent discovery did not complete')
    return dict(completed=not issues, issues=issues, notes=notes, sports=sports,
        candidate_count=sum(s['candidate_count'] for s in sports.values()),
        reviewed_count=sum(s['reviewed_count'] for s in sports.values()))


def published_incomplete_rows(root,now):
    """Today's incomplete morning edition and its picks, which a recovery run must keep.

    A failed refresh in one sport leaves the edition incomplete, so the next recovery start
    researches again. Picks already published (and possibly bet from the email or site) stay on
    the card at their original quotes; a later run that runs out of research budget, or sees a
    newer price, cannot erase them. Completed editions are only replaced on purpose
    (--replace-card), so their picks are not carried."""
    try:
        prior=json.loads((root/'docs/briefing'/FILES['morning']).read_text())
        if (prior.get('schema_version')!=1 or prior.get('kind')!='morning'
                or prior.get('status')!='research_incomplete' or stamp(prior['published_at'])>now
                or prior.get('decision_date')!=now.astimezone(ET).date().isoformat()):
            return None,[]
        rows=[r for r in prior.get('rows') or [] if isinstance(r,dict)]
        return (prior.get('edition_id') if rows else None),rows
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return None,[]


def keep_published_rows(carried,rows,limit=10):
    """Carried picks first, then new picks that respect the card's limits against them.

    New picks never repeat a carried market (either side or line), a carried player's game,
    or a carried game, so shared-exposure labels from the original edition stay accurate."""
    market=lambda r:json.dumps([r.get('sport'),str(r.get('game_id')),r.get('player') or '',r.get('market_std') or r.get('market')])
    game=lambda r:json.dumps([r.get('sport'),str(r.get('game_id'))])
    markets={market(r) for r in carried}; games={game(r) for r in carried}
    added=[r for r in rows if market(r) not in markets and game(r) not in games]
    return (list(carried)+added)[:limit]


def publish_card(feeds,reviews,now,*,root=ROOT,kind='morning',refresh_results=None,afternoon=None):
    if kind not in FILES:raise ValueError('Unknown edition kind')
    merged=deepcopy(feeds);merged['Reviews']=reviews
    # Morning sports whose research did not finish also get their best unreviewed bets,
    # kept only if the edition ends incomplete; they are never card rows.
    unfinished=[] if kind=='afternoon' else sorted(sport for sport,board in ((reviews or {}).get('sports') or {}).items()
        if isinstance(board,dict) and unfinished_research(board))
    request={'feeds':merged,'asof':iso(now),'afternoon':afternoon}
    if unfinished:request['unreviewed_sports']=unfinished
    result=subprocess.run(['node',str(ROOT/'scripts/analyst_shortlist.cjs')],
        input=json.dumps(request,allow_nan=False),
        text=True,capture_output=True,check=True,timeout=30,cwd=ROOT)
    selected=json.loads(result.stdout)
    rows=selected['card']
    carried_from,carried=published_incomplete_rows(root,now) if kind=='morning' else (None,[])
    if carried:rows=keep_published_rows(carried,rows)
    health=research_health(feeds,reviews,selected,now,refresh_results or {},kind)
    card=dict(schema_version=1,kind=kind,decision_date=now.astimezone(ET).date().isoformat(),
        published_at=iso(now),policy_version=AFTERNOON_POLICY if kind=='afternoon' else 'morning-edition-9',rows=rows,
        coverage=selected['coverage'],budget=reviews.get('budget'),
        discovery_status=reviews.get('discovery_status'),
        discovery_coverage=reviews.get('discovery_coverage'),
        research=health,
        status=('published' if rows else 'no_reviewed_candidates') if health['completed'] else 'research_incomplete',
        basis='Original reviewed forecasts and quotes at publication; no automatic intraday reassessment.')
    if carried:
        card['carried_forward']=dict(edition_id=carried_from,count=len(carried),
            basis='Picks from an earlier incomplete edition today, kept at their original quotes.')
    if not health['completed'] and selected.get('unreviewed'):
        # Labeled model-only bets for the owner email (scripts/morning_email.py); not the card.
        card['unreviewed']=selected['unreviewed']
    if kind=='afternoon':
        morning=(afternoon or {}).get('morning_edition') or {}
        card.update(morning_edition_id=morning.get('edition_id'),price_check=selected.get('price_check',[]),
            discovery_status='not_run',discovery_coverage=None,
            basis='New picks from the 4:30 p.m. prices, reviewed without a new discovery search, and each morning pick '
                  'checked at those prices. Markets on the morning card are left out; the morning edition is unchanged.')
    card['edition_id']=digest(card)[:24]
    relative='docs/briefing/cards/'+card['decision_date']+'-'+card['edition_id']+'.json'
    card['archive_url']='/'+relative.removeprefix('docs/')
    immutable(root/relative,card)
    write_json(root/'docs/briefing'/FILES[kind],card)
    return card
