import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/ops'))
spec = importlib.util.spec_from_file_location('real_step7', ROOT / 'scripts/ops/real_step7.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def test_order_and_changed_sha(tmp_path):
    with pytest.raises(ValueError, match='earlier stage incomplete'):
        driver.run('stores', tmp_path, True)
    f = tmp_path / 'input'
    f.write_text('original')
    state = {'check': {'exit_code': 0, 'inputs': {str(f): driver.digest(f)}, 'outputs': {}}}
    (tmp_path / 'state.json').write_text(json.dumps(state))
    f.write_text('changed')
    with pytest.raises(ValueError, match='changed or missing'):
        driver.run('stores', tmp_path, True)


def test_stores_hide_gpu():
    env = driver.rehearsal._stage_env('precompute', 1)
    assert all(env[name] == '' for name in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'))


def test_parity_boundary_and_nan():
    assert driver.parity_dtype(1.0, 1.01) == 'bf16'
    assert driver.parity_dtype(1.0, 1.01001) == 'fp32'
    assert driver.parity_dtype(1.0, 0.99) == 'bf16'
    assert driver.parity_dtype(1.0, 0.98999) == 'fp32'
    assert driver.parity_dtype(1.0, float('nan')) == 'fp32'
    with pytest.raises(ValueError):
        driver.parity_dtype(float('nan'), 1.0)


def test_driver_leaves_trainer_time_to_certify(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(driver.rehearsal, '_run_one_subproc',
                        lambda cmd, env, log, seconds: seen.append(seconds) or (0, None, None))
    monkeypatch.setattr(driver.rehearsal, '_validate_cmds', lambda cmds: None)
    ctx = driver.Run(tmp_path, 'policy_full', False, 1, 'cuda', None, lambda: 1e9)
    ctx.cmd('train_step7.py', trainer_out=tmp_path / 'new', hours=12)
    assert seen[0] >= 12 * 3600 * 1.1 + 600


def test_budget_both_limits_and_rounding():
    assert driver.policy_budget(100000, 10000, 150) == 1792000
    assert driver.policy_budget(10000000, 100, 150) == 3328000
    assert driver.budget(10000000, 10, 43200, 256000) == 256000


@pytest.mark.parametrize('wall,siblings', [(18000, 2), (18001, 1)])
def test_complete_pipeline_and_resume(tmp_path, monkeypatch, wall, siblings):
    root = tmp_path / 'run'
    ds = root / 'dataset'
    ds.mkdir(parents=True)
    (ds / 'programs.jsonl').write_text('')
    (ds / 'canaries.jsonl').write_text('')
    driver.write_json(ds / 'manifest.json', {
        'fields_sha256': driver.digest(ROOT / driver.FIELDS), 'canaries_sha256': 'frozen'})
    monkeypatch.setenv('HIP_VISIBLE_DEVICES', 'gpu')
    commit = {'registration': ''}
    def fake_git(*args):
        return {'status': '', 'show': commit['registration'], 'rev-parse': 'abc'}[args[0]]
    monkeypatch.setattr(driver, 'git', fake_git)
    calls = []
    records = ([{'id': f'train/{i}', 'split': 'train', 'step7': {'n_positions': 1000}} for i in range(999)]
               + [{'id': 'val', 'split': 'val_a', 'step7': {'n_positions': 2}}])

    def launch(cmd, env, log, seconds):
        script = Path(cmd[1]).name
        def arg(key):
            return cmd[cmd.index(key) + 1]
        out = Path(arg('--out'))
        calls.append((script, out.name, cmd, seconds))
        gpu = script in ('train_step7.py', 'train_value_step7.py')
        assert env['HIP_VISIBLE_DEVICES'] == ('gpu' if gpu else '')
        assert env['PYTHONHASHSEED'] == '0'
        if '--splits' in cmd:
            assert arg('--splits') == 'train,val_a'
        out.parent.mkdir(parents=True, exist_ok=True)
        if script == 'check_manifest.py':
            assert arg('--sample') == '500'
            driver.write_json(out, {'ok': True})
        elif script == 'eval_step7.py':
            assert arg('--set') in ('seven', 'val_a512')
            out.write_text('{"iou": 0.5}\n')
        elif script == 'value_labels.py':
            is_probe = '--limit' in cmd
            assert arg('--same-siblings') == str(2 if is_probe else siblings)
            if is_probe:
                assert arg('--limit') == '500'
            out.touch()
            driver.write_json(Path(str(out) + '.meta.json'), {'wall_s': wall, 'rows': 500, 'void': False})
        else:
            out.mkdir(exist_ok=True)
            if not gpu:
                (out / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
                (out / 'shard').write_text('store bytes')
                if script == 'value_precompute_step7.py':
                    driver.write_json(out / 'value_meta.json', {'skipped': {}})
            else:
                (out / 'last.pt').touch()
                if out.name == 'policy_full' and '--resume' not in cmd:
                    return 130, 0, 0
                assert ('--resume' in cmd) == (out.name == 'policy_full')
                (out / 'best.pt').touch()
                samples = int(arg('--samples'))
                steps = samples // 256
                overhead = 30 if out.name == 'bf16' else 5
                rows = [{'event': 'start', 'train_programs': int(arg('--train-limit')) if
                         '--train-limit' in cmd else 999, 'train_ids_sha256': 'f' * 64, 'train_children': 200000},
                        {'event': 'eval', 'step': steps // 2, 'exact_val_nll': 2.0,
                         'wall_s': 50 + overhead, 'train_s': 50},
                        {'event': 'eval', 'step': steps // 2, 'exact_val_nll': 2.0,
                         'wall_s': 50 + overhead, 'train_s': 50},
                        {'event': 'eval', 'step': steps, 'exact_val_nll': 1.0,
                         'wall_s': 100 + 2 * overhead, 'train_s': 100},
                        {'event': 'canary', 'tag': 'end', 'ok': True},
                        {'event': 'end', 'step': steps, 'samples': samples, 'train_s': 100, 'best': 1.0}]
                (out / 'log.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return 0, 0, 0

    monkeypatch.setattr(driver.rehearsal, '_run_one_subproc', launch)
    for stage in ('check', 'stores'):
        assert driver.run(stage, root) == 0
    added = root / 'precompute/added'
    added.touch()
    with pytest.raises(ValueError, match='changed or missing'):
        driver.run('parity', root)
    added.unlink()
    for stage in ('parity', 'plan'):
        assert driver.run(stage, root) == 0
    plan = json.loads((root / 'plan.json').read_text())
    assert (plan['N'], plan['P'], plan['N_val_a'], plan['dtype']) == (999, 999000, 1, 'bf16')
    assert (plan['r'], plan['e'], plan['S']) == (5120, 30, 19968000)
    assert plan['subsets'] == {'policy_half': 499, 'policy_quarter': 249, 'policy_eighth': 124}
    assert not list((root / 'parity').rglob('*.pt'))
    with pytest.raises(ValueError, match='plan sha256'):
        driver.run('policy_full', root)
    commit['registration'] = 'plan sha256: ' + driver.digest(root / 'plan.json') + '\n'
    assert driver.run('policy_full', root) == 130
    assert driver.run('policy_full', root) == 0
    for stage in list(driver.STAGES)[5:]:
        assert driver.run(stage, root) == 0
    assert not list((root / 'value_rate').rglob('*.pt'))
    assert json.loads((root / 'value_plan.json').read_text())['S'] == 1996800
    assert {out for script, out, _, _ in calls if script == 'train_step7.py'} == {
        'fp32', 'bf16', 'policy_full', 'policy_half', 'nano10', 'nano5', 'policy_quarter', 'policy_eighth'}
