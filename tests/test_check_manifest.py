import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('check_manifest', ROOT / 'scripts/check_manifest.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('fault', ['none', 'programs_sha', 'program_count', 'canaries_sha', 'split',
                                  'held_seed', 'unknown_kind', 'invalid_cell', 'duplicate_id',
                                  'duplicate_hash', 'canary_key', 'canary_hash'])
def test_audit(tmp_path, fault):
    kinds = tmp_path / 'kinds.yaml'
    kinds.write_text('families:\n  f:\n    train:\n      - {name: a, budgets: [tiny]}\n    held_out:\n      - {name: b, budgets: [tiny]}\n')
    row = dict(kind='a', budget='tiny', preset='plain', seed=36, split='val_a', hash='abc')
    rows = [row]
    cans = [dict(kind='a', budget='tiny', preset='hard', seed=5, hash='can')]
    if fault == 'split': row['split'] = 'train'
    if fault == 'held_seed': row.update(kind='b', split='held_out')
    if fault == 'unknown_kind': row['kind'] = 'unknown'
    if fault == 'invalid_cell': row['budget'] = 'medium'
    if fault == 'duplicate_id': rows.append(dict(row, hash='def'))
    if fault == 'duplicate_hash': rows.append(dict(row, seed=76))
    if fault == 'canary_key': cans[0].update(preset='plain', seed=36)
    if fault == 'canary_hash': cans[0]['raw_hash'] = 'abc'
    programs, canaries, manifest = (tmp_path / n for n in ('programs', 'canaries', 'manifest'))
    programs.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    canaries.write_text(''.join(json.dumps(r) + '\n' for r in cans))
    meta = dict(programs_sha256=digest(programs), canaries_sha256=digest(canaries), programs=len(rows))
    if fault in ('programs_sha', 'canaries_sha'): meta[fault + '256'] = 'bad'
    if fault == 'program_count': meta['programs'] += 1
    manifest.write_text(json.dumps(meta))
    result = check.audit(programs, manifest, canaries, kinds_path=kinds)
    assert result['ok'] == (fault == 'none')
    if fault != 'none': assert result['errors'][fault]
    assert len(result['cells']) == 6


def test_sample_regenerates_in_hash_order(tmp_path):
    from polyzero import gen, ir
    from polyzero.gen.grammar import config
    from polyzero.kernel import width_nf

    cfg = config()
    nf, _, _ = width_nf.normalise(gen.generate('pine_tree', 'tiny', 'varied', 0, cfg), cfg, check=False)
    expected = ir.canonical_hash(nf, cfg)
    common = dict(kind='pine_tree', budget='tiny', preset='varied', split='train')
    programs, manifest, canaries = (tmp_path / n for n in ('programs', 'manifest', 'canaries'))
    canaries.touch()
    rows = [dict(common, seed=1, hash='z'), dict(common, seed=0, hash=expected)]
    programs.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    manifest.write_text(json.dumps(dict(programs=2, programs_sha256=digest(programs),
                                        canaries_sha256=digest(canaries))))
    assert check.audit(programs, manifest, canaries, sample=1)['ok']
    assert check.audit(programs, manifest, canaries, sample=2)['errors']['regeneration'] == 1
