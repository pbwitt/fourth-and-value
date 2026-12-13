"""Recovery starts cost nothing after completion; delivery must match the edition."""
from datetime import datetime, timezone, timedelta
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from urllib.error import URLError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import morning_operations as ops
from nhl.v2.data import write_json

NOW=datetime(2026,9,28,11,5,tzinfo=timezone.utc)


class MorningOperationsTests(unittest.TestCase):
    def test_start_report_records_actual_trigger_and_gate_without_guessing_delay(self):
        with TemporaryDirectory() as td:
            summary=Path(td)/'summary.md'
            result=ops.record_start(NOW,dict(refresh=True,reason='missing_or_incomplete_edition'),
                source='supabase',summary_path=summary)
            self.assertEqual(result['trigger_source'],'supabase')
            self.assertEqual(result['eastern_time'],'2026-09-28T07:05:00-04:00')
            self.assertIn('Source: supabase',summary.read_text())
            result=ops.record_start(NOW,dict(refresh=False,reason='edition_already_published'),source='unsafe\ntext')
            self.assertEqual(result['trigger_source'],'unknown')

    def value(self):
        return dict(schema_version=1,status='published',kind='morning',rows=[],edition_id='test-edition',decision_date='2026-09-28',published_at=NOW.isoformat())

    def test_gate_recovers_missing_and_incomplete_but_not_completed_editions(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            self.assertTrue(ops.gate(root,NOW)['refresh'])
            write_json(root/'docs/briefing/morning-card.json',self.value())
            self.assertFalse(ops.gate(root,NOW+timedelta(minutes=30))['refresh'])
            self.assertTrue(ops.gate(root,NOW,replace_card=True)['refresh'])
            write_json(root/'docs/briefing/morning-card.json',dict(self.value(),status='research_incomplete'))
            self.assertTrue(ops.gate(root,NOW+timedelta(minutes=30))['refresh'])

    def test_late_schedule_fails_before_feeds_but_completed_card_can_verify(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            with self.assertRaises(RuntimeError):ops.gate(root,NOW+timedelta(hours=5))
            with self.assertRaises(RuntimeError):ops.gate(root,NOW-timedelta(hours=1))
            self.assertTrue(ops.gate(root,NOW+timedelta(hours=5),test_edition=True)['refresh'])
            write_json(root/'docs/briefing/morning-card.json',self.value())
            self.assertFalse(ops.gate(root,NOW+timedelta(hours=5))['refresh'])

    def test_premorning_test_card_does_not_block_the_real_morning_run(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            value=dict(self.value(),kind='test',published_at=(NOW-timedelta(hours=1)).isoformat())
            path=root/'docs/briefing/morning-card.json';write_json(path,value)
            original=path.read_bytes()
            self.assertTrue(ops.gate(root,NOW)['refresh'])
            # Repeated explicit tests still require replacement to do more work.
            self.assertFalse(ops.gate(root,NOW,test_edition=True)['refresh'])
            self.assertTrue(ops.gate(root,NOW,test_edition=True,replace_card=True)['refresh'])
            # A late production start cannot report a test as morning completion.
            with self.assertRaises(RuntimeError):ops.gate(root,NOW+timedelta(hours=5))
            self.assertEqual(path.read_bytes(),original)

    def test_recovery_reuses_a_recent_nfl_refresh_only(self):
        with TemporaryDirectory() as td:
            root=Path(td);feed=root/'docs/nfl/data/latest.json'
            self.assertTrue(ops.gate(root,NOW)['refresh_nfl'],'no NFL feed yet')
            write_json(feed,dict(status='ready',model_checked_at=NOW.isoformat()))
            recovery=ops.gate(root,NOW+timedelta(minutes=30))
            self.assertEqual((recovery['refresh'],recovery['refresh_nfl']),(True,False))
            self.assertEqual(recovery['nfl_reused_from'],NOW.isoformat())
            self.assertTrue(ops.gate(root,NOW+timedelta(minutes=46))['refresh_nfl'],'too little of the 90 minutes left')
            self.assertTrue(ops.gate(root,NOW+timedelta(minutes=30),replace_card=True)['refresh_nfl'])
            self.assertTrue(ops.gate(root,NOW+timedelta(minutes=30),test_edition=True)['refresh_nfl'])
            write_json(feed,dict(status='feed_error',model_checked_at=NOW.isoformat()))
            self.assertTrue(ops.gate(root,NOW+timedelta(minutes=30))['refresh_nfl'],'a failed feed is never reused')
            write_json(feed,dict(status='ready',model_checked_at=(NOW+timedelta(hours=1)).isoformat()))
            self.assertTrue(ops.gate(root,NOW+timedelta(minutes=30))['refresh_nfl'],'a future timestamp is never reused')
            write_json(root/'docs/briefing/morning-card.json',self.value())
            self.assertFalse(ops.gate(root,NOW+timedelta(minutes=30))['refresh_nfl'],'a completed edition pulls nothing')

    def test_recovery_refreshes_nba_once_the_early_refresh_is_over_an_hour_old(self):
        # The 6:45 a.m. NBA refresh serves the 7:05 and 7:35 starts; the 8:05 start refreshes,
        # so the 8:35 start's publication is not left with expired NBA prices.
        early=NOW-timedelta(minutes=17)  # 6:48 a.m. Eastern
        with TemporaryDirectory() as td:
            root=Path(td);feed=root/'docs/nba/data/latest.json'
            self.assertTrue(ops.gate(root,NOW)['refresh_nba'],'no NBA feed yet')
            write_json(feed,dict(status='ready',last_success_at=early.isoformat()))
            first=ops.gate(root,NOW)
            self.assertEqual((first['refresh'],first['refresh_nba']),(True,False))
            self.assertEqual(first['nba_reused_from'],early.isoformat())
            self.assertFalse(ops.gate(root,NOW+timedelta(minutes=30))['refresh_nba'],'7:35 reuses 6:48')
            self.assertTrue(ops.gate(root,NOW+timedelta(minutes=60))['refresh_nba'],'8:05 refreshes')
            write_json(feed,dict(status='ready',last_success_at=(NOW+timedelta(minutes=68)).isoformat()))
            self.assertFalse(ops.gate(root,NOW+timedelta(minutes=90))['refresh_nba'],'8:35 reuses the 8:13 refresh')
            write_json(feed,dict(status='feed_error',last_success_at=early.isoformat()))
            self.assertTrue(ops.gate(root,NOW)['refresh_nba'],'a failed feed is never reused')
            write_json(feed,dict(status='ready',last_success_at=(NOW+timedelta(hours=1)).isoformat()))
            self.assertTrue(ops.gate(root,NOW)['refresh_nba'],'a future timestamp is never reused')
            write_json(root/'docs/briefing/morning-card.json',self.value())
            self.assertFalse(ops.gate(root,NOW+timedelta(minutes=30))['refresh_nba'],'a completed edition pulls nothing')

    def test_start_report_names_a_reused_nba_refresh(self):
        with TemporaryDirectory() as td:
            summary=Path(td)/'summary.md'
            ops.record_start(NOW,dict(refresh=True,refresh_nfl=True,refresh_nba=False,reason='missing_or_incomplete_edition',
                nba_reused_from=(NOW-timedelta(minutes=17)).isoformat()),summary_path=summary)
            self.assertIn('NBA: reusing the refresh from 06:48 ET',summary.read_text())

    def test_start_report_names_a_reused_nfl_refresh(self):
        with TemporaryDirectory() as td:
            summary=Path(td)/'summary.md'
            ops.record_start(NOW,dict(refresh=True,refresh_nfl=False,reason='missing_or_incomplete_edition',
                nfl_reused_from=NOW.isoformat()),summary_path=summary)
            self.assertIn('NFL: reusing the refresh from 07:05 ET',summary.read_text())

    def test_eastern_winter_window_and_previous_day(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            self.assertTrue(ops.gate(root,datetime(2026,12,1,12,5,tzinfo=timezone.utc))['refresh'])
            with self.assertRaises(RuntimeError):ops.gate(root,datetime(2026,12,1,11,5,tzinfo=timezone.utc))
            write_json(root/'docs/briefing/morning-card.json',self.value())
            self.assertTrue(ops.gate(root,NOW+timedelta(days=1))['refresh'])

    def test_live_poll_recovers_network_and_stale_cache_then_matches_exact_id(self):
        with TemporaryDirectory() as td:
            root=Path(td);value=self.value();write_json(root/'docs/briefing/morning-card.json',value)
            old=dict(value,edition_id='old');fetch=Mock(side_effect=[URLError('down'),BytesIO(json.dumps(old).encode()),BytesIO(json.dumps(value).encode())]);sleep=Mock()
            ops.verify_live('test-edition',root=root,attempts=3,interval=1,fetch=fetch,sleep=sleep)
            self.assertEqual(sleep.call_count,2)
            urls=[c.args[0].full_url for c in fetch.call_args_list]
            self.assertEqual(len(set(urls)),3)
            self.assertTrue(all('edition_id=test-edition' in u for u in urls))

    def test_wrong_edition_or_date_fail_instead_of_green_build_request(self):
        with TemporaryDirectory() as td:
            root=Path(td);value=self.value();write_json(root/'docs/briefing/morning-card.json',value)
            for changes in [dict(edition_id='old'),dict(decision_date='2026-09-27'),dict(kind='test'),dict(status='research_incomplete')]:
                fetch=Mock(return_value=BytesIO(json.dumps(dict(value,**changes)).encode()))
                with self.assertRaises(RuntimeError):ops.verify_live('test-edition',root=root,attempts=1,fetch=fetch)
            fetch=Mock()
            with self.assertRaises(RuntimeError):ops.verify_live('changed-locally',root=root,fetch=fetch)
            fetch.assert_not_called()

    def test_afternoon_delivery_check_reads_the_afternoon_card(self):
        with TemporaryDirectory() as td:
            root=Path(td);value=dict(self.value(),kind='afternoon');write_json(root/'docs/briefing/afternoon-card.json',value)
            fetch=Mock(return_value=BytesIO(json.dumps(value).encode()))
            ops.verify_live('test-edition',root=root,attempts=1,fetch=fetch,kind='afternoon')
            self.assertIn('/briefing/afternoon-card.json?',fetch.call_args.args[0].full_url)

if __name__=='__main__':unittest.main()
