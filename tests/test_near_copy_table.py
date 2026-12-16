import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import near_copy_table as n
from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import generate
from polyzero.judge.soft import Target, score
from polyzero.kernel import build, width_nf


def row(kind, budget, seed, split):
    cfg = load_config()
    p = width_nf.normalise(generate(kind, budget, 'plain', seed, cfg), cfg, check=False)[0]
    return {'kind': kind, 'budget': budget, 'preset': 'plain', 'seed': seed, 'split': split,
            'hash': ir.canonical_hash(p, cfg)}


@pytest.fixture
def dataset(tmp_path):
    data = [row('rocket', 'small', 0, 'train'), row('rocket', 'small', 1, 'train'),
            row('rocket', 'medium', 2, 'train'), row('rocket', 'small', 36, 'val_a')]
    p = tmp_path / 'programs.jsonl'
    p.write_text(''.join(json.dumps(r) + '\n' for r in data))
    m = tmp_path / 'manifest.json'
    m.write_text(json.dumps({'programs_sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'programs': len(data)}))
    return p, m, data


def test_edges_and_table():
    assert [n.band(v) for v in (0, .8, .9, .95, .95000001, 1)] == [0, 1, 2, 2, 3, 3]
    rows = [{'program_id': str(i), 'family': 'f', 'iou': x} for i, x in enumerate((.8, .9, .95, 1))]
    result = n.table(rows, {'0': 0, '1': .5, '2': 1, '3': .25})
    assert [v['count'] for v in result['all']] == [0, 1, 2, 1]
    assert result['f'][2]['mean_stop_d_iou'] == .75


def test_query_matches_judge_and_restricts_cell(dataset):
    torch.set_num_threads(1)
    _, _, data = dataset
    cfg = load_config()
    query = data[-1]
    refs = {('rocket', 'small'): [('a', n._soup(data[0], cfg)), ('b', n._soup(data[1], cfg))],
            ('rocket', 'medium'): [('wrong', n._soup(query, cfg))]}
    n._init(cfg, refs)
    got = n._query(('q', query))
    def program(r):
        return width_nf.normalise(generate(r['kind'], r['budget'], r['preset'], r['seed'], cfg), cfg, check=False)[0]
    target_program = program(query)
    target = Target(build(target_program, cfg), target_program, cfg)
    expected = []
    for r in data[:2]:
        p = program(r)
        expected.append(score(build(p, cfg), p, target, cfg, gates='none')['iou_orbit'])
    assert got['iou'] == max(expected)
    assert got['best_reference_id'] == ('a', 'b')[expected.index(max(expected))]
    n._init(cfg, {('rocket', 'small'): [('identical', n._soup(query, cfg))]})
    assert n._query(('q', query))['iou'] == 1.0


def test_validation_and_worker_bytes(dataset, tmp_path):
    p, m, _ = dataset
    common = ['--programs', str(p), '--manifest', str(m), '--split', 'val_a']
    for workers in (1, 3):
        n.main(common + ['--workers', str(workers), '--out', str(tmp_path / str(workers))])
    for name in ('rows.jsonl', 'table.json', 'table.md'):
        assert (tmp_path / '1' / name).read_bytes() == (tmp_path / '3' / name).read_bytes()
    with pytest.raises(ValueError, match='complete'):
        n.load_rows(None, {'x': {}}, 'test')
    f = tmp_path / 'rows'
    f.write_text(json.dumps({'set': 'test', 'name': 'x', 'iou': 0}) + '\n')
    with pytest.raises(ValueError, match='incomplete'):
        n.load_rows(f, {'x': {}, 'y': {}}, 'test')
    with pytest.raises(ValueError, match='held-out'):
        n.main(common + ['--out', str(tmp_path / 'targets' / 'h1' / 'x')])
