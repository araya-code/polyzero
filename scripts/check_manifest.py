"""Independently audit a frozen dataset; stdout contains aggregate counts only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(programs, manifest, canaries, *, sample=0, kinds_path=None):
    kinds = yaml.safe_load((kinds_path or ROOT / 'docs/m2/kinds_v1.yaml').read_text())['families']
    train, held = {}, {}
    for family in kinds.values():
        for role, target in [('train', train), ('held_out', held)]:
            for kind in family[role]:
                target[kind['name']] = kind['budgets']
    meta = json.loads(Path(manifest).read_text())
    rows = [json.loads(line) for line in Path(programs).read_text().splitlines() if line.strip()]
    cans = [json.loads(line) for line in Path(canaries).read_text().splitlines() if line.strip()]
    errors = Counter()
    errors['programs_sha'] += sha(programs) != meta.get('programs_sha256')
    errors['program_count'] += len(rows) != meta.get('programs')
    errors['canaries_sha'] += sha(canaries) != meta.get('canaries_sha256')
    cankeys = {(r['kind'], r['budget'], r['preset'], r['seed']) for r in cans}
    canhash = {r[k] for r in cans for k in ('hash', 'raw_hash') if r.get(k)}
    ids, hashes = set(), set()
    cells = {(kind, budget, preset): Counter() for kind, budgets in {**train, **held}.items()
             for budget in budgets for preset in ('plain', 'varied', 'hard')}
    for r in rows:
        if (not isinstance(r, dict) or type(r.get('seed')) is not int or r['seed'] < 0
                or any(not isinstance(r.get(k), str) or not r[k]
                       for k in ('kind', 'budget', 'preset', 'split', 'hash'))):
            errors['invalid_row'] += 1
            continue
        key = (r['kind'], r['budget'], r['preset'], r['seed'])
        cell = key[:3]
        seed = r['seed']
        expected = ('train' if seed % 40 < 36 else 'val_a' if seed % 40 == 36 else
                    'val_b' if seed % 40 == 37 else 'test')
        if r['kind'] in held:
            expected = 'held_out'
            errors['held_seed'] += seed < 1_000_000
        elif r['kind'] not in train:
            errors['unknown_kind'] += 1
        errors['split'] += r['split'] != expected
        errors['invalid_cell'] += cell not in cells
        errors['duplicate_id'] += key in ids
        errors['duplicate_hash'] += r['hash'] in hashes
        errors['canary_key'] += key in cankeys
        errors['canary_hash'] += r['hash'] in canhash
        ids.add(key)
        hashes.add(r['hash'])
        if cell in cells:
            cells[cell][r['split']] += 1
    sampled = 0
    if sample and not any(errors.values()):
        sys.path.insert(0, str(ROOT))
        from polyzero import ir
        from polyzero.gen import generate
        from polyzero.gen.grammar import config
        from polyzero.kernel import width_nf
        cfg = config()
        for row in sorted(rows, key=lambda r: (r['hash'], r['kind'], r['budget'], r['preset'], r['seed']))[:sample]:
            sampled += 1
            try:
                nf, _, _ = width_nf.normalise(generate(row['kind'], row['budget'], row['preset'], row['seed'], cfg), cfg, check=False)
                errors['regeneration'] += ir.canonical_hash(nf, cfg) != row['hash']
            except Exception:
                errors['regeneration'] += 1
    missing = [{'kind': k, 'budget': b, 'preset': p, 'missing': [s for s in ('val_a', 'test') if not counts[s]]}
               for (k, b, p), counts in sorted(cells.items())
               if k in train and (not counts['val_a'] or not counts['test'])]
    return {'ok': not any(errors.values()), 'programs': len(rows), 'errors': dict(errors),
            'cells': [{'kind': k, 'budget': b, 'preset': p, 'counts': {s: c[s] for s in ('train', 'val_a', 'val_b', 'test', 'held_out')}}
                      for (k, b, p), c in sorted(cells.items())], 'missing_splits': missing,
            'sampled': sampled}


def main():
    ap = argparse.ArgumentParser()
    for name in ('programs', 'manifest', 'canaries', 'out'):
        ap.add_argument('--' + name, required=True)
    ap.add_argument('--sample', type=int, default=0)
    a = ap.parse_args()
    if a.sample < 0:
        ap.error('--sample must be nonnegative')
    for name in (a.programs, a.manifest, a.canaries, a.out):
        if any('targets' in p.parts for p in (Path(name), Path(name).resolve())):
            ap.error('refusing a target path')
    try:
        result = audit(a.programs, a.manifest, a.canaries, sample=a.sample)
    except (OSError, ValueError, KeyError, TypeError):
        result = {'ok': False, 'programs': 0, 'errors': {'unreadable_input': 1}, 'missing_splits': []}
    Path(a.out).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('programs', result['programs'], 'errors', sum(result['errors'].values()), 'missing_cells', len(result['missing_splits']))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
