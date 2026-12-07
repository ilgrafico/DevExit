"""HTTP404 circoscritto, pagine parziali e ripristino: risposte API simulate."""
from collections import Counter
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragequit import collection, github

T = '2026-10-01T00:00:00Z'
BASE = '/repos/o/r'


def response(data, headers=None):
    value = io.BytesIO(json.dumps(data).encode())
    value.headers = headers or {}
    return value


def review(number=11):
    return {'id': number, 'user': {'id': 2, 'login': 'reviewer'},
            'submitted_at': '2026-09-20T00:00:00Z', 'body': '',
            'html_url': f'https://github.com/o/r/pull/1#pullrequestreview-{number}'}


class CollectionGapTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.api = github.GitHub(self.root, request_budget=40)
        self.api.headers.pop('Authorization', None)
        self.calls = Counter()
        self.review_handler = lambda url, page: response([])
        self.access_code = 200
        self.list_code = 200
        class Experiment:
            config = {'repository': 'o/r', 'observed_until': T}
            saved = None
            def read(self, stage):
                return {}
            def save(self, stage, data):
                self.saved = data
        self.experiment = Experiment()
        self.enterContext(patch.object(collection, 'api_for', return_value=self.api))
        self.enterContext(patch.object(github, 'urlopen', side_effect=self.open))
        self.enterContext(patch.object(collection.time, 'sleep'))
        self.enterContext(patch.object(collection, 'log'))

    def open(self, request, **kwargs):
        url = request.full_url
        parsed = urlparse(url)
        self.calls[parsed.path] += 1
        if parsed.path == BASE:
            if self.access_code != 200:
                raise HTTPError(url, self.access_code, 'not accessible', {}, None)
            return response({'full_name': 'o/r', 'private': False})
        if parsed.path == BASE + '/pulls':
            if self.list_code != 200:
                raise HTTPError(url, self.list_code, 'not accessible', {}, None)
            return response([{'id': 1, 'number': 1, 'user': {'id': 1, 'login': 'author'},
                              'created_at': '2026-09-01T00:00:00Z', 'updated_at': '2026-09-02T00:00:00Z',
                              'closed_at': '2026-09-02T00:00:00Z', 'merged_at': None,
                              'title': 'Proposal', 'body': 'A useful change for this project.',
                              'html_url': 'https://github.com/o/r/pull/1'}])
        if parsed.path.endswith('/reviews'):
            return self.review_handler(url, int(parse_qs(parsed.query).get('page', ['1'])[0]))
        if parsed.path in (BASE + '/issues', BASE + '/issues/comments', BASE + '/pulls/comments'):
            return response([])
        raise AssertionError(url)

    def fail_review(self, url, page, code=404):
        raise HTTPError(url, code, 'not accessible', {}, None)

    def run_collection(self):
        collection.collect_discussions(self.experiment)
        return self.experiment.saved

    def test_valid_empty_reviews_complete_and_zero_is_known(self):
        data = self.run_collection()
        self.assertTrue(data['meta']['complete'])
        self.assertEqual(data['meta']['review_gaps'], [])
        self.assertEqual(data['meta']['review_coverage']['known_reviews'], 0)
        self.assertEqual(data['meta']['review_coverage']['missing_reviews'], 0)
        self.assertEqual(self.calls[BASE], 0)

    def test_persistent_review_404_records_unknown_and_continues(self):
        self.review_handler = self.fail_review
        data = self.run_collection()
        self.assertFalse(data['meta']['complete'])
        self.assertTrue(data['meta']['complete_except_missing_reviews'])
        gap = data['meta']['review_gaps'][0]
        self.assertEqual(gap['pr_number'], 1)
        self.assertEqual(gap['failed_page'], 1)
        self.assertEqual(gap['possible_end'], T)  # La chiusura PR non limita le review ignote.
        self.assertEqual(gap['possible_start'], '2026-09-01T00:00:00Z')
        self.assertTrue(gap['unknown_reviewers'])
        self.assertIsNone(data['meta']['review_coverage']['missing_reviews'])
        self.assertEqual(self.calls[BASE + '/pulls/1/reviews'], 3)
        self.assertEqual(self.calls[BASE], 1)
        self.assertEqual(data['pull_requests'][0]['review_collection'], 'unavailable')

    def test_second_page_missing_preserves_received_review_and_cache(self):
        def pages(url, page):
            if page == 2:
                return self.fail_review(url, page)
            return response([review()], {'Link': '<https://api.github.com/repos/o/r/pulls/1/reviews?per_page=100&page=2>; rel="next"'})
        self.review_handler = pages
        data = self.run_collection()
        self.assertEqual(data['meta']['review_gaps'][0]['failed_page'], 2)
        reviews = [item for item in data['messages'] if item['kind'] == 'review']
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]['text'], '')  # Review senza testo resta attività.
        saved_urls = [json.loads(path.read_text(encoding='utf-8'))['url'] for path in self.root.glob('*.json')]
        self.assertTrue(any('/reviews?per_page=100' in url for url in saved_urls))
        self.assertFalse(any('page=2' in url for url in saved_urls))
        self.assertGreaterEqual(self.api.hits, 2)

    def test_transient_404_then_success_does_not_leave_gap(self):
        def transient(url, page):
            if self.calls[urlparse(url).path] == 1:
                return self.fail_review(url, page)
            return response([review()])
        self.review_handler = transient
        data = self.run_collection()
        self.assertTrue(data['meta']['complete'])
        self.assertEqual(data['meta']['review_gaps'], [])
        self.assertEqual(data['meta']['review_coverage']['known_reviews'], 1)

    def test_retry_after_resource_returns_removes_gap_without_cached_empty_response(self):
        self.review_handler = self.fail_review
        first = self.run_collection()
        self.assertTrue(first['meta']['review_gaps'])
        self.review_handler = lambda url, page: response([review()])
        second = self.run_collection()
        self.assertEqual(second['meta']['review_gaps'], [])
        self.assertTrue(second['meta']['complete'])
        self.assertEqual(second['meta']['review_coverage']['known_reviews'], 1)

    def test_other_http_errors_on_reviews_remain_fatal(self):
        for code in (401, 403, 429):
            with self.subTest(code=code):
                self.review_handler = lambda url, page, code=code: self.fail_review(url, page, code)
                with self.assertRaisesRegex(RuntimeError, str(code)):
                    self.run_collection()
                self.assertIsNone(self.experiment.saved)

    def test_404_on_pr_list_remains_fatal(self):
        self.list_code = 404
        with self.assertRaisesRegex(RuntimeError, '404'):
            self.run_collection()
        self.assertIsNone(self.experiment.saved)

    def test_inaccessible_repository_check_remains_fatal(self):
        self.review_handler = self.fail_review
        self.access_code = 404
        with self.assertRaisesRegex(RuntimeError, '404'):
            self.run_collection()
        self.assertIsNone(self.experiment.saved)
        self.assertEqual(self.calls[BASE + '/pulls/1/reviews'], 1)

    def test_budget_failure_remains_fatal_and_never_becomes_a_gap(self):
        self.review_handler = self.fail_review
        self.api.request_budget = 5  # Quattro liste, poi il primo tentativo review.
        with self.assertRaisesRegex(RuntimeError, 'Budget richieste'):
            self.run_collection()
        self.assertIsNone(self.experiment.saved)

    def test_access_check_does_not_overwrite_old_cached_repository_response(self):
        with patch.object(github, 'urlopen', return_value=response({'marker': 'snapshot'})):
            self.api.get(BASE)
        target = next(path for path in self.root.glob('*.json') if json.loads(path.read_text())['url'].endswith(BASE))
        before = target.read_bytes()
        self.review_handler = self.fail_review
        self.run_collection()
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(self.calls[BASE], 1)


if __name__ == '__main__':
    unittest.main()
