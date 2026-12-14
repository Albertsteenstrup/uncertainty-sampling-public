#!/usr/bin/env python3
"""Script."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.extended_pilot import read_artifact, report
from utils.correctness_judge import MODEL, PINNED_MODEL, PROTOCOL, OpenRouter, digest, judge_rows, save_json


def prepare(manifests, destination):
    sources, rows = [], []
    seen = set()
    for manifest_path in manifests:
        manifest_path = Path(manifest_path).resolve()
        validated = report(manifest_path)
        if validated['state'] != 'complete':
            raise RuntimeError('Judge preparation requires a complete validated phase')
        manifest = json.loads(manifest_path.read_text())
        for item in manifest['artifacts']:
            path = manifest_path.parent / item['file']
            if str(path) in seen:
                raise RuntimeError('Duplicate source artifact')
            seen.add(str(path))
            metadata_path = path.with_name(path.stem + '_metadata.json')
            metadata, data = read_artifact(path)
            source = {'file': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'metadata_file': str(metadata_path),
                      'metadata_sha256': hashlib.sha256(metadata_path.read_bytes()).hexdigest()}
            sources.append(source)
            for ordinal, row in enumerate(data):
                row_hash = digest(row)
                identity = digest({'source': source['sha256'], 'ordinal': ordinal, 'row': row_hash})
                rows.append({'id': identity, 'source_file': str(path), 'ordinal': ordinal,
                             'source_row_sha256': row_hash, 'model': item['spec']['model'],
                             'dataset': item['spec']['dataset'], 'sampler': item['spec']['sampler'],
                             'question': row['question'], 'reference_answer': str(row['reference_answer']),
                             'predicted_answer': None if row.get('predicted_answer') is None else str(row['predicted_answer']),
                             'base_is_correct': bool(row['is_correct']),
                             'parsed': row.get('answer_parse_status') == 'parsed' and row.get('predicted_answer') is not None,
                             'truncated': bool(row['truncated'])})
    plan = {'protocol': PROTOCOL, 'judge_model': MODEL, 'pinned_model': PINNED_MODEL,
            'gpt5_comparison': False, 'sources': sources, 'rows': rows}
    destination = Path(destination)
    if destination.exists():
        raise RuntimeError('Refuse to overwrite an existing judge plan')
    save_json(destination, plan)
    return plan


def verify_sources(plan):
    if plan['protocol'] != PROTOCOL or plan['pinned_model'] != PINNED_MODEL or plan['gpt5_comparison'] is not False:
        raise RuntimeError('Judge plan differs from the approved protocol/model')
    data, source_hashes = {}, {}
    for source in plan['sources']:
        if source['file'] in data:
            raise RuntimeError('Duplicate source artifact')
        for name, expected in ((source['file'], source['sha256']),
                               (source['metadata_file'], source['metadata_sha256'])):
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise RuntimeError('A source artifact changed after judge preparation')
        data[source['file']] = read_artifact(source['file'])[1]
        source_hashes[source['file']] = source['sha256']
    identities = set()
    coverage = {path: set() for path in data}
    for row in plan['rows']:
        original = data[row['source_file']][row['ordinal']]
        expected_id = digest({'source': source_hashes[row['source_file']],
                              'ordinal': row['ordinal'], 'row': digest(original)})
        if (row['id'] in identities or row['id'] != expected_id
                or digest(original) != row['source_row_sha256']):
            raise RuntimeError('Duplicate or changed source row')
        identities.add(row['id'])
        coverage[row['source_file']].add(row['ordinal'])
        if (row['question'] != original['question'] or row['reference_answer'] != str(original['reference_answer'])
                or row['predicted_answer'] != (None if original.get('predicted_answer') is None else str(original['predicted_answer']))
                or row['base_is_correct'] != bool(original['is_correct'])
                or row['parsed'] != (original.get('answer_parse_status') == 'parsed' and original.get('predicted_answer') is not None)):
            raise RuntimeError('Judge input does not match its immutable source row')
    if any(coverage[path] != set(range(len(original))) for path, original in data.items()):
        raise RuntimeError('Judge plan omits source rows')


def api_key(env_path):
    if os.getenv('OPENROUTER_API_KEY'):
        return os.environ['OPENROUTER_API_KEY']
    for line in Path(env_path).read_text().splitlines():
        line = line.strip().removeprefix('export ')
        if line.startswith('OPENROUTER_API_KEY='):
            words = shlex.split(line.split('=', 1)[1], comments=True)
            return words[0] if words else ''
    return ''


def sidecar(plan, verdicts):
    labels = []
    for row in plan['rows']:
        if row['base_is_correct']:
            status, correct = 'exact', True
        elif not row['parsed']:
            status, correct = 'unparsed_excluded', None
        elif row['id'] in verdicts:
            status, correct = 'judged', verdicts[row['id']]
        else:
            status, correct = 'pending', None
        labels.append({'id': row['id'], 'source_file': row['source_file'], 'ordinal': row['ordinal'],
                       'source_row_sha256': row['source_row_sha256'], 'status': status, 'is_correct': correct})
    return {'protocol': PROTOCOL, 'pinned_model': PINNED_MODEL, 'gpt5_comparison': False,
            'state': 'complete' if all(r['status'] != 'pending' for r in labels) else 'incomplete',
            'source_plan_sha256': digest(plan), 'labels': labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare_parser = commands.add_parser('prepare')
    prepare_parser.add_argument('--manifest', action='append', required=True)
    prepare_parser.add_argument('--output', required=True)
    run_parser = commands.add_parser('run')
    run_parser.add_argument('--plan', required=True)
    run_parser.add_argument('--approval', required=True)
    run_parser.add_argument('--ledger', required=True)
    run_parser.add_argument('--output', required=True)
    run_parser.add_argument('--env-file', default=str(ROOT / '.env'))
    args = parser.parse_args()
    if args.command == 'prepare':
        plan = prepare(args.manifest, args.output)
        print(json.dumps({'rows': len(plan['rows']), 'judge_candidates': sum(not r['base_is_correct'] and r['parsed'] for r in plan['rows']), 'paid_calls': 0}))
        return
    plan = json.loads(Path(args.plan).read_text())
    verify_sources(plan)
    if Path(args.output).exists():
        previous = json.loads(Path(args.output).read_text())
        if previous.get('source_plan_sha256') != digest(plan):
            raise RuntimeError('Refuse to overwrite verdicts for a different source plan')
    approval = json.loads(Path(args.approval).read_text())
    verdicts = judge_rows(plan['rows'], approval, args.ledger, OpenRouter(api_key(args.env_file)))
    verify_sources(plan)
    result = sidecar(plan, verdicts)
    save_json(args.output, result)
    print(json.dumps({'state': result['state'], 'labels': len(result['labels']), 'judged': len(verdicts)}))


if __name__ == '__main__':
    main()
