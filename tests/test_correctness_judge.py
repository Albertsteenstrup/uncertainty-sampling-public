import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.judge_pilot import prepare, sidecar, verify_sources
from utils.correctness_judge import (
    MODEL, PINNED_MODEL, judge_rows, spending_ledger,
)
from utils.io_utils import save_results


CATALOG = {'data': [{'id': MODEL, 'canonical_slug': PINNED_MODEL,
                    'supported_parameters': ['response_format', 'structured_outputs'],
                    'pricing': {'prompt': '0.000001', 'completion': '0.000002'},
                    'context_length': 1000, 'top_provider': {'max_completion_tokens': 200}}]}
APPROVAL = {'max_usd': '1', 'owner_words': 'test fixture approval',
            'approval_date': 'test fixture', 'pinned_model': PINNED_MODEL,
            'gpt5_comparison': False}


def response(equivalent, cost='0.00002'):
    return {'model': PINNED_MODEL, 'usage': {'cost': cost},
            'choices': [{'finish_reason': 'stop',
                         'message': {'content': json.dumps({'equivalent': equivalent})}}]}


class Client:
    def __init__(self, ledger, replies):
        self.ledger = ledger
        self.replies = iter(replies)
        self.requests = []
        self.models = copy.deepcopy(CATALOG)

    def catalog(self):
        return self.models

    def complete(self, payload):
        journal = json.loads(self.ledger.read_text())
        assert any(r['state'] == 'reserved' for r in journal['requests'].values())
        self.requests.append(payload)
        value = next(self.replies)
        if isinstance(value, BaseException):
            raise value
        return value


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.ledger = self.folder / 'spending.json'
        self.rows = [
            {'id': 'exact', 'source_row_sha256': 'a', 'base_is_correct': True,
             'parsed': True, 'question': 'half?', 'reference_answer': '1/2', 'predicted_answer': '0.5'},
            {'id': 'missing', 'source_row_sha256': 'b', 'base_is_correct': False,
             'parsed': False, 'question': 'half?', 'reference_answer': '1/2', 'predicted_answer': None},
            {'id': 'mismatch', 'source_row_sha256': 'c', 'base_is_correct': False,
             'parsed': True, 'question': 'half?', 'reference_answer': '1/2', 'predicted_answer': '2/4'},
        ]

    def test_only_parsed_mismatches_are_sent_to_pinned_luna(self):
        client = Client(self.ledger, [response(True)])
        verdicts = judge_rows(self.rows, APPROVAL, self.ledger, client)
        self.assertEqual(verdicts, {'mismatch': True})
        self.assertEqual(len(client.requests), 1)
        payload = client.requests[0]
        self.assertEqual(payload['model'], 'openai/gpt-6-luna-20260922')
        self.assertEqual(json.loads(payload['messages'][1]['content']),
                         {'question': 'half?', 'reference_answer': '1/2', 'predicted_answer': '2/4'})
        self.assertTrue(payload['provider']['require_parameters'])
        self.assertEqual(payload['provider']['max_price'], {'prompt': 1.0, 'completion': 2.0, 'request': 0.0})
        self.assertNotIn('models', payload)
        self.assertNotIn('temperature', payload)
        journal = json.loads(self.ledger.read_text())
        record = next(iter(journal['requests'].values()))
        self.assertEqual(record['reserved_usd'], '0.001400')
        self.assertEqual(record['cost_usd'], '0.00002')

    def test_cap_refuses_transport_before_possible_overspend(self):
        client = Client(self.ledger, [])
        approval = dict(APPROVAL, max_usd='0.0013')
        with self.assertRaisesRegex(RuntimeError, 'USD cap'):
            judge_rows(self.rows, approval, self.ledger, client)
        self.assertEqual(client.requests, [])

    def test_timeout_retains_reservation_and_never_retries(self):
        client = Client(self.ledger, [TimeoutError('simulated lost response')])
        with self.assertRaises(TimeoutError):
            judge_rows(self.rows, APPROVAL, self.ledger, client)
        record = next(iter(json.loads(self.ledger.read_text())['requests'].values()))
        self.assertEqual(record['state'], 'reserved')
        with self.assertRaisesRegex(RuntimeError, 'uncertain paid request'):
            judge_rows(self.rows, APPROVAL, self.ledger, Client(self.ledger, []))
        self.assertEqual(len(client.requests), 1)

    def test_valid_receipt_is_reused_even_after_catalog_price_changes(self):
        judge_rows(self.rows, APPROVAL, self.ledger, Client(self.ledger, [response(False)]))
        second = Client(self.ledger, [])
        second.models['data'][0]['pricing']['prompt'] = '0.000002'
        updated = dict(APPROVAL, spent_usd='0.00002', state='in_progress')
        self.assertEqual(judge_rows(self.rows, updated, self.ledger, second), {'mismatch': False})
        self.assertEqual(second.requests, [])

    def test_malformed_or_incomplete_answers_never_become_labels(self):
        invalid = [response('true'), response(True), response(True), response(True)]
        invalid[1]['choices'][0]['finish_reason'] = 'length'
        invalid[2]['model'] = 'openai/gpt-5'
        invalid[3]['usage'] = {}
        for i, reply in enumerate(invalid):
            with self.subTest(i=i):
                ledger = self.folder / f'invalid-{i}.json'
                with self.assertRaisesRegex(RuntimeError, 'Invalid judge response'):
                    judge_rows(self.rows, APPROVAL, ledger, Client(ledger, [reply]))
                with self.assertRaises(RuntimeError):
                    judge_rows(self.rows, APPROVAL, ledger, Client(ledger, []))

    def test_pinned_version_and_approval_cannot_silently_change(self):
        client = Client(self.ledger, [])
        client.models['data'][0]['canonical_slug'] = 'some-other-release'
        with self.assertRaisesRegex(RuntimeError, 'pinned Luna'):
            judge_rows(self.rows, APPROVAL, self.ledger, client)
        with self.assertRaisesRegex(ValueError, 'GPT-5 is disabled'):
            judge_rows(self.rows, dict(APPROVAL, gpt5_comparison=True), self.ledger, client)
        self.assertFalse(client.requests)

    def test_concurrent_judges_cannot_spend_from_the_same_cap(self):
        with spending_ledger(self.ledger, APPROVAL):
            with self.assertRaisesRegex(RuntimeError, 'Another judge process'):
                judge_rows(self.rows, APPROVAL, self.ledger, Client(self.ledger, []))

    def test_source_plan_cannot_omit_or_change_a_row(self):
        data = [{'question': 'half?', 'reference_answer': '1/2', 'predicted_answer': '0.5',
                 'answer_parse_status': 'parsed', 'is_correct': True, 'truncated': False},
                {'question': 'half?', 'reference_answer': '1/2', 'predicted_answer': '2/4',
                 'answer_parse_status': 'parsed', 'is_correct': False, 'truncated': False}]
        artifact = self.folder / 'fixture.pkl'
        self.assertTrue(save_results({'metadata': {}, 'results': pd.DataFrame(data)}, str(artifact)))
        manifest = self.folder / 'manifest.json'
        manifest.write_text(json.dumps({'artifacts': [{'file': 'fixture.pkl', 'spec': {
            'model': 'qwen3-0.6b', 'dataset': 'gsm8k', 'sampler': 'greedy'}}]}))
        before = artifact.read_bytes()
        with patch('scripts.judge_pilot.report', return_value={'state': 'complete'}):
            plan = prepare([manifest], self.folder / 'plan.json')
        verify_sources(plan)
        damaged = copy.deepcopy(plan)
        damaged['rows'].pop()
        with self.assertRaisesRegex(RuntimeError, 'omits source rows'):
            verify_sources(damaged)
        damaged = copy.deepcopy(plan)
        damaged['rows'][1]['predicted_answer'] = '7'
        with self.assertRaisesRegex(RuntimeError, 'immutable source row'):
            verify_sources(damaged)
        labels = sidecar(plan, {plan['rows'][1]['id']: True})
        self.assertEqual([r['is_correct'] for r in labels['labels']], [True, True])
        self.assertEqual(labels['state'], 'complete')
        self.assertEqual(hashlib.sha256(artifact.read_bytes()).digest(), hashlib.sha256(before).digest())


if __name__ == '__main__':
    unittest.main()
