"""Report train near-copies in the query's Judge rig (D58 point 13). CPU only."""
import argparse
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from gen_contamination import pack  # noqa: E402
from nano_spike_v1 import rasterise_many  # noqa: E402
from polyzero import ir, native  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.gen import generate, registry  # noqa: E402
from polyzero.kernel import build, width_nf  # noqa: E402
from polyzero.model import inputs  # noqa: E402
from polyzero.model.provenance import provenance  # noqa: E402
from polyzero.render import camera_rig, frame, triangle_soup  # noqa: E402

BANDS = ('[0,.80)', '[.80,.90)', '[.90,.95]', '(.95,1]')
COST = ('For 2,000 queries x 400 references: 800,000 reference renders plus 2,000 query renders '
        'at 128 pixels, and 800,000 packed silhouette comparisons; reference geometry is built once. '
        'Reference silhouettes cannot be reused across differing query rigs. Wall time depends on geometry and CPU.')


def band(value):
    return 0 if value < .80 else 1 if value < .90 else 2 if value <= .95 else 3


def load_rows(path, queries, split):
    if path is None:
        if split == 'test':
            raise ValueError('test requires complete STOP D rows')
        return None
    if not Path(path).is_file():
        raise ValueError('STOP D rows file does not exist')
    found = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('set', split) != split:
            continue
        name = row.get('name')
        if name not in queries or name in found:
            raise ValueError(f'unexpected or duplicate STOP D row: {name}')
        value = row.get('iou')
        if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'invalid STOP D IoU: {name}')
        found[name] = 0.0 if row.get('error') or row.get('gate') else float(value)
    if set(found) != set(queries):
        raise ValueError('STOP D rows are incomplete')
    return found


def _soup(row, cfg):
    prog = generate(row['kind'], row['budget'], row['preset'], row['seed'], cfg)
    nf = width_nf.normalise(prog, cfg, check=False)[0]
    if ir.canonical_hash(nf, cfg) != row['hash']:
        raise ValueError('program hash mismatch')
    return triangle_soup(build(nf, cfg))


def _init(cfg, refs):
    global _CFG, _REFS
    torch.set_num_threads(1)
    _CFG, _REFS = cfg, refs


def _query(item):
    rid, row = item
    soup = _soup(row, _CFG)
    views = camera_rig(_CFG, *frame(soup['verts'].reshape(-1, 3)))[:_CFG['render']['orbit_views']]
    refs = _REFS[(row['kind'], row['budget'])]
    best, best_id = -1.0, None
    # Both silhouettes use the same query rig; compare with Judge's float32 arithmetic.
    q = pack((rasterise_many([soup], views, 128, _CFG, native=native.lib() is not None)[0][1] >= 0).numpy())
    for start in range(0, len(refs), 32):
        chunk = refs[start:start + 32]
        sils = rasterise_many([s for _, s in chunk], views, 128, _CFG, native=native.lib() is not None)
        p = np.stack([pack((tri >= 0).numpy()) for _, tri in sils])
        intersection = np.bitwise_count(p & q).sum(-1).astype(np.float32)
        union = np.maximum(np.bitwise_count(p | q).sum(-1), 1).astype(np.float32)
        scores = (intersection / union).mean(-1, dtype=np.float32)
        for (ref_id, _), score in zip(chunk, scores):
            if float(score) > best:
                best, best_id = float(score), ref_id
    return {'program_id': rid, 'best_reference_id': best_id, 'iou': best,
            'family': registry()[row['kind']].FAMILY}


def table(rows, scores):
    groups = {'all': rows}
    for fam in sorted({r['family'] for r in rows}):
        groups[fam] = [r for r in rows if r['family'] == fam]
    result = {}
    for name, group in groups.items():
        result[name] = []
        for i, label in enumerate(BANDS):
            members = [r for r in group if band(r['iou']) == i]
            mean = (sum(scores[r['program_id']] for r in members) / len(members)
                    if scores is not None and members else None)
            result[name].append({'band': label, 'count': len(members),
                                 'share': len(members) / len(group) if group else 0, 'mean_stop_d_iou': mean})
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--programs', required=True)
    ap.add_argument('--split', required=True, choices=('val_a', 'val_b', 'test'))
    ap.add_argument('--rows')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    inputs.refuse_held_out(a.manifest, a.programs, a.rows, a.out,
                           *(Path(a.out) / p for p in ('rows.jsonl', 'table.json', 'table.md')))
    if a.workers < 1:
        raise ValueError('workers must be positive')
    if torch.cuda.is_available():
        raise ValueError('hide the GPU')
    _, programs = inputs.check_programs_manifest(a.programs, a.manifest)
    queries = {rid: row for rid, row in sorted(programs.items()) if row['split'] == a.split}
    if not queries:
        raise ValueError('query split is empty')
    scores = load_rows(a.rows, queries, a.split)
    cfg = load_config()
    if cfg['judge']['res'] != 128:
        raise ValueError('Judge resolution must be 128')
    cells = {(r['kind'], r['budget']) for r in queries.values()}
    refs = defaultdict(list)
    torch.set_num_threads(1)
    for rid, row in sorted(programs.items()):
        cell = (row['kind'], row['budget'])
        if row['split'] == 'train' and cell in cells:
            refs[cell].append((rid, _soup(row, cfg)))
    if any(not refs[c] for c in cells):
        raise ValueError('query kind and budget has no train reference')
    _init(cfg, refs)
    if a.workers == 1:
        rows = list(map(_query, queries.items()))
    else:
        # fork: the workers share the reference geometry (a copy per worker would not fit in memory).
        with mp.get_context('fork').Pool(a.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            rows = pool.map(_query, queries.items(), chunksize=8)
    prov = provenance(manifest=a.manifest, programs=a.programs, rows=a.rows)
    result = {'split': a.split, 'provenance': prov, 'cost': COST, 'groups': table(rows, scores)}
    for row in rows:
        row['provenance'] = prov
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'rows.jsonl').write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
    (out / 'table.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    lines = ['# Near-copy report', '', COST, '', '| Group | Band | Count | Share | Mean STOP D IoU |',
             '|---|---|---:|---:|---:|']
    for group, bands in result['groups'].items():
        for b in bands:
            mean = '-' if b['mean_stop_d_iou'] is None else f"{b['mean_stop_d_iou']:.6f}"
            lines.append(f"| {group} | {b['band']} | {b['count']} | {b['share']:.6f} | {mean} |")
    (out / 'table.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
