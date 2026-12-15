#!/usr/bin/env python3
"""Apply a hash-guarded CUDA forced-token repair to the installed vLLM 0.31.0."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil

ORIGINAL_SHA256 = '962f8f55210eb0a431cb9c78b013e35f7a7dd58d06d6fb2e7fcff1b457356f8e'
RELATIVE_SOURCE = 'vllm/v1/sample/thinking_budget_state.py'
PATCHED_SHA256 = '1a2f2edccf10bcef7fd62fe5671b343ee6df7762dd9dea38d6d251a7089bde6d'
PATCH_ID = 'cuda_forced_token_point_mass_v1'
ORIGINAL = '''                fill = logits.new_full((len(active_indices_cpu),), 1e9)
                logits.index_put_((active_indices, force_tokens), fill)'''
REPLACEMENT = '''                # uncertainty-sampling: exact forced-token point mass
                logits.index_fill_(0, active_indices, float("-inf"))
                fill = logits.new_zeros((len(active_indices_cpu),))
                logits.index_put_((active_indices, force_tokens), fill)'''


def rewrite_cuda_forcing(source):
    if source.count(ORIGINAL) != 1:
        raise RuntimeError('Expected exactly one known CUDA forcing block')
    return source.replace(ORIGINAL, REPLACEMENT)


def install(backup_dir):
    if metadata.version('vllm') != '0.31.0':
        raise RuntimeError('The repair only supports the inspected vLLM 0.31.0')
    source = Path(metadata.distribution('vllm').locate_file(RELATIVE_SOURCE))
    before = source.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    if digest not in (ORIGINAL_SHA256, PATCHED_SHA256):
        raise RuntimeError('Installed forcing source differs from the inspected version: '+digest)
    already_applied = digest == PATCHED_SHA256
    patched = before if already_applied else rewrite_cuda_forcing(before.decode()).encode()
    if hashlib.sha256(patched).hexdigest() != PATCHED_SHA256:
        raise RuntimeError('Rewritten forcing source does not match the reviewed repair')
    compile(patched, str(source), 'exec')
    backup = Path(backup_dir)
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source, backup/'thinking_budget_state.before.py')
    if not already_applied:
        temporary = source.with_suffix('.py.tmp')
        temporary.write_bytes(patched)
        shutil.copymode(source, temporary)
        temporary.replace(source)
    receipt = {'patch_id':PATCH_ID,'time':datetime.now(timezone.utc).isoformat(),
               'vllm_version':'0.31.0','source':str(source),
               'before_sha256':digest,'after_sha256':hashlib.sha256(patched).hexdigest(),
               'status':'verified_existing' if already_applied else 'applied',
               'semantics':'Forced rows assign probability 1 to the required token; all other rows are unchanged.'}
    (backup/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup-dir',required=True)
    print(json.dumps(install(parser.parse_args().backup_dir),indent=2))
