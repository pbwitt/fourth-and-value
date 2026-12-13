"""A brief refusal from the NHL stats API must not fail the whole morning model."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from nhl.v2 import data
from nhl.v2.data import ReportUnavailable, fetch_report
from nhl.v2.inference import enrich

NOW = datetime(2026, 12, 13, 12, 16, tzinfo=timezone.utc)
URL = 'https://api.nhle.com/stats/rest/en/skater/summary'


class Response:
    def __init__(self, status=200, payload=None, headers=None, body_ok=True):
        self.status_code, self.headers, self.body_ok = status, headers or {}, body_ok
        self.payload = dict(data=[dict(gameId=1)], total=1) if payload is None else payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f'{self.status_code} Client Error for url: {URL}?secret=1')

    def json(self):
        if not self.body_ok:
            raise ValueError('Expecting value')
        return self.payload


class FetchRetryTests(unittest.TestCase):
    def fetch(self, responses):
        calls, sleeps = [], []

        def get(url, **kwargs):
            calls.append(kwargs)
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        with tempfile.TemporaryDirectory() as root, patch('nhl.v2.data.requests.get', side_effect=get), \
                patch('nhl.v2.data.time.sleep', side_effect=sleeps.append):
            result = fetch_report('skater', 20262027, root, '2026-12-13', '2026-12-01')
        return result, calls, sleeps

    def test_retries_through_brief_refusals_and_honors_retry_after(self):
        (rows, pages), calls, sleeps = self.fetch([
            Response(429, headers={'Retry-After': '7'}), Response(503), requests.ConnectTimeout('slow'),
            Response(body_ok=False), Response()])
        self.assertEqual(rows, [dict(gameId=1)])
        self.assertEqual(len(pages), 1)
        self.assertEqual(sleeps, [7, data.RETRY_DELAYS[1], data.RETRY_DELAYS[2], data.RETRY_DELAYS[3]])
        self.assertTrue(all(c['headers']['User-Agent'].startswith('FourthAndValue/') for c in calls))

    def test_retry_after_is_capped(self):
        _, _, sleeps = self.fetch([Response(429, headers={'Retry-After': '3600'}), Response()])
        self.assertEqual(sleeps, [data.MAX_RETRY_AFTER])

    def test_gives_up_with_the_status_but_no_url_or_query(self):
        attempts = len(data.RETRY_DELAYS) + 1
        with self.assertRaises(ReportUnavailable) as caught:
            self.fetch([Response(403)] * attempts)
        message = str(caught.exception)
        self.assertEqual(message, f'Official skater report unavailable for 20262027: HTTP 403 after {attempts} attempts')
        self.assertNotIn('http', message.lower().replace('http 403', ''))
        self.assertIsInstance(caught.exception, RuntimeError)

    def test_connection_failures_name_the_error_type(self):
        with self.assertRaisesRegex(ReportUnavailable, 'ConnectionError after'):
            self.fetch([requests.ConnectionError(f'refused {URL}')] * (len(data.RETRY_DELAYS) + 1))


class FeedStatusTests(unittest.TestCase):
    def test_model_error_keeps_the_report_failure_reason(self):
        error = ReportUnavailable('Official team report unavailable for 20262027: HTTP 429 after 6 attempts')
        with patch('nhl.v2.inference.bundle', return_value=({}, {})), \
                patch('nhl.v2.inference.live_history', side_effect=error):
            out = enrich(dict(rows=[dict(price=-110)], events=[]), NOW)
        self.assertEqual(out['model_error'], 'Independent model unavailable (Official team report unavailable '
                                             'for 20262027: HTTP 429 after 6 attempts)')
        self.assertEqual(out['rows'][0]['model_status'], out['model_error'])

    def test_other_failures_still_publish_only_the_type(self):
        with patch('nhl.v2.inference.bundle', side_effect=RuntimeError(f'boom {URL}?key=secret')):
            out = enrich(dict(rows=[], events=[]), NOW)
        self.assertEqual(out['model_error'], 'Independent model unavailable (RuntimeError)')


if __name__ == '__main__':
    unittest.main()
