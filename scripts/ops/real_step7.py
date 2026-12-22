"""Run one registered D58 stage against a dataset in DIR/dataset.

Completed stages are immutable. A failed training invocation can resume from
last.pt with the same inputs, commit and arguments: run every stage from one
separate worktree that gets no commits while a training stage is unfinished.
"""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ops import rehearse_step7 as rehearsal

REGISTRATION = 'docs/m2/step7_registration.md'
FIELDS = 'docs/m2/actions_v1_fields.yaml'
KINDS = 'docs/m2/kinds_v1.yaml'
HIST = 'docs/m2/stop_c/token_field_hist.json'
DATA = ('dataset/programs.jsonl', 'dataset/manifest.json', 'dataset/canaries.jsonl')
SPLITS = 'train,val_a'
SUBSETS = {'policy_half': 2, 'policy_quarter': 4, 'policy_eighth': 8}
BATCH = rehearsal.BATCH_SIZE
GRACE = 1800  # the trainer stops itself at box + 10 % and then certifies its best checkpoint


def parity_dtype(fp32_nll, bf16_nll):
    if not math.isfinite(fp32_nll) or fp32_nll <= 0:
        raise ValueError('invalid fp32 validation NLL')
    return 'bf16' if fp32_nll * 0.99 <= bf16_nll <= fp32_nll * 1.01 else 'fp32'


def budget(positions, rate, seconds, quantum, *, epochs=20):
    if positions <= 0 or not math.isfinite(rate) or rate <= 0:
        raise ValueError('invalid budget inputs')
    return int(min(epochs * positions, 0.9 * seconds * rate) // quantum) * quantum


def policy_budget(positions, rate, eval_s):
    if positions <= 0 or not math.isfinite(rate) or rate <= 0 or not math.isfinite(eval_s) or eval_s < 0:
        raise ValueError('invalid policy budget inputs')
    return int(min(20 * positions, 0.95 * (43200 - 51 * eval_s) * rate) // 256000) * 256000


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def snapshot(path):
    rehearsal._check_out_dir(str(path))
    if path.is_symlink():
        raise ValueError(f'refusing symlink: {path}')
    if not path.is_dir():
        return digest(path)
    files = {}
    for item in sorted(path.rglob('*')):
        if item.is_symlink():
            raise ValueError(f'refusing symlink: {item}')
        if item.is_file():
            files[item.relative_to(path).as_posix()] = digest(item)
    return files


def tree_sha(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, row):
    atomic_write(path, json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + '\n')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=rehearsal.ROOT, text=True)


def require_clean():
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('training requires a clean worktree')


def require_plan(path):
    lines = re.findall(r'^plan sha256:[ \t]*([a-f0-9]{64})[ \t]*$',
                       git('show', f'HEAD:{REGISTRATION}'), re.MULTILINE)
    if lines != [digest(path)]:
        raise ValueError('plan sha256 at HEAD is missing, ambiguous or mismatched')


def label_siblings(wall, rows, total):
    if rows != min(500, total) or rows <= 0 or not math.isfinite(wall) or wall < 0:
        raise ValueError('invalid label forecast')
    return 1 if wall * total / rows > 36000 else 2


def probe_result(path, steps):
    events = rehearsal._read_jsonl(path / 'log.jsonl')
    end = next((r for r in reversed(events) if r['event'] == 'end'), {})
    # A resumed probe can repeat an evaluation logged before its checkpoint was published.
    evaluations = list({r['step']: r for r in events if r['event'] == 'eval'}.values())
    final_eval = evaluations[-1] if evaluations else {}
    if end.get('step') != steps or final_eval.get('step') != steps or end.get('samples') != steps * BATCH:
        raise ValueError('probe did not finish its fixed budget')
    seconds = end['train_s']
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('missing or invalid training-only timing')
    return evaluations, end['samples'] / seconds


@dataclass(frozen=True)
class Stage:
    inputs: tuple
    action: str
    outputs: tuple
    hours: float
    gpu: bool = False
    committed: bool = False


POLICY = (*DATA, 'precompute', 'plan.json')
VALUE = (*POLICY, 'policy_full/best.pt', 'value_pre')
STAGES = {
    'check': Stage((*DATA, '@' + KINDS, '@' + FIELDS), 'check', ('check.json',), 6),
    'stores': Stage(DATA, 'stores', ('precompute',), 6),
    'parity': Stage((*DATA, 'precompute'), 'parity', ('parity',), 24, True),
    'plan': Stage((*DATA, 'precompute', 'parity', '@' + FIELDS), 'plan',
                  ('plan.json', 'registration_table.md'), 1),
    'policy_full': Stage(POLICY, 'policy', ('policy_full',), 12, True, True),
    'labels': Stage((*DATA, '@' + HIST), 'labels', ('labels',), 10),
    'value_pre': Stage(('labels', DATA[0], 'precompute'), 'value_pre', ('value_pre',), 6),
    'value_rate': Stage(VALUE, 'value', ('value_rate', 'value_plan.json'), 6, True, True),
    'value': Stage((*VALUE, 'value_plan.json'), 'value', ('value',), 6, True, True),
    **{name: Stage((*POLICY, 'policy_full/log.jsonl') if name == 'policy_half' else POLICY,
                      'policy', (name,), 12, True, True)
       for name in ('policy_half', 'nano10', 'nano5', 'policy_quarter', 'policy_eighth')},
}


class Run:
    def __init__(self, root, stage, dry_run, workers, device, log, remaining):
        self.root, self.stage, self.dry_run = root, stage, dry_run
        self.workers, self.device, self.log, self.remaining = workers, device, log, remaining

    def read(self, path):
        return json.loads((self.root / path).read_text())

    def cmd(self, script, *args, trainer_out=None, hours=None, report=False):
        cmd = [sys.executable, str(rehearsal.ROOT / 'scripts' / script), *map(str, args)]
        for token in cmd:
            if Path(token).is_absolute():
                rehearsal._check_out_dir(token)
        if trainer_out is not None and trainer_out.is_dir():
            if (trainer_out / 'last.pt').is_file():
                cmd.append('--resume')
            elif not self.dry_run:
                # No durable checkpoint exists. Retain the interrupted attempt's logs.
                archive = Path(tempfile.mkdtemp(dir=self.root, prefix='.restart-'))
                trainer_out.rename(archive / trainer_out.name)
        rehearsal._validate_cmds([cmd])
        gpu = STAGES[self.stage].gpu and not report and self.device == 'cuda'
        env = rehearsal._stage_env('train' if gpu else 'precompute', 1)
        if self.dry_run:
            keys = ['PYTHONHASHSEED', 'OMP_NUM_THREADS', *rehearsal.HIDE_GPU_ENV]
            print(shlex.join([*(f'{k}={env[k]}' for k in keys if k in env), *cmd]))
            return 0
        seconds = rehearsal.DEFAULT_TIMEOUTS['eval_greedy'] if report else self.remaining()
        if hours is not None:
            seconds = min(seconds, hours * 3960 + GRACE)
        if seconds <= 0:
            return 124
        rc, _, _ = rehearsal._run_one_subproc(cmd, env, self.log, seconds)
        return rc

    def check(self):
        programs, manifest, canaries = (self.root / p for p in DATA)
        if self.read(DATA[1]).get('fields_sha256') != digest(rehearsal.ROOT / FIELDS):
            raise ValueError('codec field SHA differs from manifest')
        rc = self.cmd('check_manifest.py', '--programs', programs, '--manifest', manifest, '--canaries', canaries,
                      '--out', self.root / 'check.json', '--sample', 500)
        return rc or (0 if self.dry_run or self.read('check.json')['ok'] is True else 1)

    def stores(self):
        return self.cmd('precompute_step7.py', '--programs', self.root / DATA[0], '--manifest', self.root / DATA[1],
                        '--out', self.root / 'precompute', '--splits', SPLITS, '--workers', self.workers)

    def train_args(self, out, samples, hours):
        return ['--store', self.root / 'precompute', '--out', out, '--device', self.device,
                '--samples', samples, '--box-h', hours, '--batch', BATCH, '--seed', 0, '--val-split', 'val_a',
                '--canaries', self.root / DATA[2], '--canaries-sha', self.read(DATA[1])['canaries_sha256'],
                '--canary-workers', min(self.workers, 4)]

    def policy_cmd(self, out, samples, preset, dtype, *extra):
        args = ['--bf16'] if dtype == 'bf16' else []
        return self.cmd('train_step7.py', *self.train_args(out, samples, 12),
                        '--preset', preset, *args, *extra, trainer_out=out, hours=12)

    def parity(self):
        results = {}
        for dtype in ('fp32', 'bf16'):
            out = self.root / 'parity' / dtype
            rc = self.policy_cmd(out, 2000 * BATCH, 'nano15', dtype, '--fixed-steps')
            if self.dry_run:
                continue
            if rc:
                events = rehearsal._read_jsonl(out / 'log.jsonl')
                if dtype == 'bf16' and rc == 3 and events and events[-1]['event'] == 'nan':
                    results[dtype] = {'nll': None, 'r': None, 'e': None}
                    continue
                return rc
            evaluations, rate = probe_result(out, 2000)
            final = evaluations[-1]
            # The clocks are cumulative, so their final difference sums all evaluation intervals.
            eval_s = (final['wall_s'] - final['train_s']) / len(evaluations)
            results[dtype] = {'nll': final['exact_val_nll'], 'r': rate, 'e': eval_s}
        if not self.dry_run:
            d = parity_dtype(results['fp32']['nll'], results['bf16']['nll'] or math.nan)
            write_json(self.root / 'parity/result.json', {'dtype': d, 'r': results[d]['r'], 'e': results[d]['e'],
                                                         'runs': results})
            self.clear_probe_weights('parity/fp32', 'parity/bf16')
        return 0

    def clear_probe_weights(self, *directories):
        for name in directories:
            for filename in ('last.pt', 'best.pt', '.best.next.pt'):
                (self.root / name / filename).unlink(missing_ok=True)

    def plan(self):
        if self.dry_run:
            print('# Compute plan.json and registration_table.md from verified store and parity')
            return 0
        records = rehearsal._read_jsonl(self.root / 'precompute/index.jsonl')
        train = [r for r in records if r['split'] == 'train']
        n, p = len(train), sum(r['step7']['n_positions'] for r in train)
        n_val = sum(r['split'] == 'val_a' for r in records)
        parity = self.read('parity/result.json')
        shas = {'manifest': digest(self.root / DATA[1]), 'canaries': digest(self.root / DATA[2]),
                'codec_fields': digest(rehearsal.ROOT / FIELDS),
                'store': tree_sha(snapshot(self.root / 'precompute'))}
        counts = {name: n // divisor for name, divisor in SUBSETS.items()}
        s = policy_budget(p, parity['r'], parity['e'])
        write_json(self.root / 'plan.json',
                   {'N': n, 'P': p, 'N_val_a': n_val, 'dtype': parity['dtype'], 'r': parity['r'], 'e': parity['e'], 'S': s,
                    'subsets': counts, 'sha256': shas})
        table = ('| To fill before run 1 | value |\n|---|---|\n'
                 f"| manifest, canaries, codec fields, step-7 store SHA | {', '.join(shas.values())} |\n"
                 f"| N train programs, P positions, N val-A | {n}, {p}, {n_val} |\n"
                 f"| dtype, r, S | {parity['dtype']}, {parity['r']}, {s} |\n"
                 f"| seconds per evaluation | {parity['e']} |\n"
                 f"| half, quarter, eighth | {', '.join(map(str, counts.values()))} |\n"
                 f"\nplan sha256: {digest(self.root / 'plan.json')}\n")
        atomic_write(self.root / 'registration_table.md', table)
        return 0

    def policy(self):
        p = self.read('plan.json')
        limit = p['subsets'].get(self.stage)
        if p['S'] <= 0 or limit == 0:
            raise ValueError('registered budget or requested subset is empty')
        args = [] if limit is None else ['--train-limit', limit]
        out = self.root / self.stage
        rows = rehearsal._read_jsonl(out / 'log.jsonl')
        if not training_finished(out, rows) or self.dry_run:
            rc = self.policy_cmd(out, p['S'], self.stage if self.stage in ('nano10', 'nano5') else 'nano15',
                                 p['dtype'], *args)
            if rc:
                return rc
        if not self.dry_run:
            rows = rehearsal._read_jsonl(out / 'log.jsonl')
            start = next(r for r in rows if r['event'] == 'start')
            if start['train_programs'] != (p['N'] if limit is None else limit) or not re.fullmatch(
                    r'[a-f0-9]{64}', start['train_ids_sha256']):
                raise ValueError('trainer did not record the expected training subset')
            require_finished(out, rows)
            if self.stage == 'policy_half':
                full = rehearsal._read_jsonl(self.root / 'policy_full/log.jsonl')[-1]['best']
                half = rows[-1]['best']
                gain = (half - full) / half if half > 0 else 0.0
                write_json(out / 'scaling.json', {'relative_gain': gain, 'advisor_trigger': gain > 0.05})
        for name in ('seven', 'val_a512'):
            report = out / f'{name}.jsonl'
            if report.is_file() and not self.dry_run:
                continue
            pending = report.with_suffix('.pending')
            if not self.dry_run:
                pending.unlink(missing_ok=True)
            rc = self.cmd('eval_step7.py', '--ckpt', out / 'best.pt', '--set', name,
                          '--store', self.root / 'precompute', '--threads', 1, '--decoder', 'greedy',
                          '--out', pending, report=True)
            if rc:
                return rc
            if not self.dry_run:
                pending.replace(report)
        return 0

    def labels(self):
        directory = self.root / 'labels'
        probe, labels = (directory / x for x in ('forecast.jsonl', 'value_labels.jsonl'))
        base = ('--dataset', '--programs', self.root / DATA[0], '--splits', SPLITS, '--workers', self.workers)
        rc = self.cmd('value_labels.py', *base, '--limit', 500, '--same-siblings', 2, '--out', probe)
        if rc:
            return rc
        if self.dry_run:
            print('# Full command selected by the forecast (one of the following)')
            for n in (1, 2):
                self.cmd('value_labels.py', *base, '--same-siblings', n, '--out', labels)
            return 0
        meta = self.read('labels/forecast.jsonl.meta.json')
        total = len(rehearsal._read_jsonl(self.root / 'precompute/index.jsonl'))
        siblings = label_siblings(meta['wall_s'], meta['rows'], total)
        write_json(directory / 'forecast.json', {'rows': meta['rows'], 'wall_s': meta['wall_s'],
                   'predicted_s': meta['wall_s'] * total / meta['rows'], 'same_siblings': siblings})
        probe.unlink()
        rc = self.cmd('value_labels.py', *base, '--same-siblings', siblings, '--out', labels)
        if not rc and self.read('labels/value_labels.jsonl.meta.json')['void'] is not False:
            return 4
        return rc

    def value_pre(self):
        rc = self.cmd('value_precompute_step7.py', '--labels', self.root / 'labels/value_labels.jsonl',
                      '--programs', self.root / DATA[0], '--out', self.root / 'value_pre',
                      '--workers', self.workers)
        if not rc and not self.dry_run:
            check_value_coverage(self.root)
        return rc

    def value(self):
        probe = self.stage == 'value_rate'
        out = self.root / self.stage
        samples = 1000 * BATCH if probe else self.read('value_plan.json')['S']
        if samples <= 0:
            raise ValueError('registered value budget is empty')
        rc = self.cmd('train_value_step7.py', *self.train_args(out, samples, 6),
                      '--policy', self.root / 'policy_full/best.pt', '--value-store', self.root / 'value_pre',
                      '--select-mse-only', *(['--fixed-steps'] if probe else []), trainer_out=out)
        if not rc and not self.dry_run:
            rows = rehearsal._read_jsonl(out / 'log.jsonl')
            require_finished(out, rows)
            if probe:
                _, rate = probe_result(out, 1000)
                children = next(r['train_children'] for r in rows if r['event'] == 'start')
                write_json(self.root / 'value_plan.json', {'train_children': children, 'r': rate,
                           'S': budget(children, rate, 21600, 25600, epochs=10)})
                self.clear_probe_weights('value_rate')
        return rc


def training_finished(out, rows):
    return ((out / 'best.pt').is_file() and rows and rows[-1]['event'] == 'end'
            and any(r['event'] == 'canary' and r['tag'] == 'end' and r['ok'] is True for r in rows))


def require_finished(out, rows):
    if not training_finished(out, rows):
        raise ValueError('trainer did not publish a certified checkpoint')


def check_value_coverage(root):
    policy = {r['id']: r['split'] for r in rehearsal._read_jsonl(root / 'precompute/index.jsonl')}
    rows = rehearsal._read_jsonl(root / 'value_pre/index.jsonl')
    seen = set()
    for r in rows:
        if r['id'] in seen or policy.get(r['id']) != r['split'] or r['split'] not in SPLITS.split(','):
            raise ValueError('invalid value store record')
        seen.add(r['id'])
    skipped = json.loads((root / 'value_pre/value_meta.json').read_text())['skipped']
    for rid, r in skipped.items():
        if rid in seen or rid not in policy or policy[rid] != r['split'] or not r.get('reason'):
            raise ValueError('invalid documented value store skip')
    val = {rid for rid, split in policy.items() if split == 'val_a'}
    missing = val - seen
    if missing - skipped.keys() or 100 * len(missing) > len(val):
        raise ValueError('value store exceeds the allowed documented val-A skips')


@contextmanager
def stage_lock(root, dry_run):
    if dry_run:
        yield
    else:
        root.mkdir(parents=True, exist_ok=True)
        with (root / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def run(stage, root, dry_run=False, *, workers=1, device='cuda'):
    root = rehearsal._check_out_dir(str(root))
    if (root / '.lock').is_symlink() or (root / 'state.json').is_symlink():
        raise ValueError('refusing redirected driver state')
    with stage_lock(root, dry_run):
        return run_locked(stage, root, dry_run, workers, device)


def run_locked(stage, root, dry_run, workers, device):
    state_path = root / 'state.json'
    state = rehearsal._read_json(state_path) or {}
    spec = STAGES[stage]
    verified = {}

    def cached(path):
        if path not in verified:
            verified[path] = snapshot(Path(path))
        return verified[path]

    stages = list(STAGES)
    earlier = stages[:stages.index(stage)]
    if stage in ('policy_quarter', 'policy_eighth'):
        earlier = stages[:stages.index('policy_quarter')]
        other = 'policy_eighth' if stage == 'policy_quarter' else 'policy_quarter'
        if state.get(other, {}).get('exit_code') == 0:
            earlier.append(other)
    previous = state.get(stage)
    for name in [*earlier, *([stage] if previous and previous['exit_code'] == 0 else [])]:
        record = state.get(name)
        if not record or record['exit_code'] != 0:
            raise ValueError(f'earlier stage incomplete: {name}')
        for path, expected in (record['inputs'] | record['outputs']).items():
            try:
                matches = cached(path) == expected
            except FileNotFoundError:
                matches = False
            if not matches:
                raise ValueError(f'changed or missing input/output from {name}: {path}')
    if previous and previous['exit_code'] == 0:
        print(f'{stage} already complete')
        return 0
    if spec.committed:
        require_plan(root / 'plan.json')
    if spec.gpu:
        require_clean()
    inputs = {}
    for item in spec.inputs:
        path = rehearsal.ROOT / item[1:] if item.startswith('@') else root / item
        inputs[str(path)] = cached(str(path))
    settings = {'device': device, 'workers': workers, 'head': git('rev-parse', 'HEAD').strip() if spec.gpu else None}
    if previous and (previous['inputs'] != inputs or previous.get('settings') != settings):
        raise ValueError('cannot retry with changed inputs, code or options')

    output_paths = [root / path for path in spec.outputs]
    for path in output_paths:
        snapshot_path = rehearsal._check_out_dir(str(path))
        if snapshot_path != path or path.is_symlink():
            raise ValueError(f'refusing redirected output: {path}')
    if dry_run:
        ctx = Run(root, stage, True, workers, device, None, None)
        return getattr(ctx, spec.action)()

    if not previous and any(p.exists() for p in output_paths):
        raise ValueError('stage outputs already exist without a matching attempt')
    if previous and not spec.gpu:
        # Retain interrupted CPU output for diagnosis. Its producers start fresh.
        existing = [p for p in output_paths if p.exists()]
        if existing:
            archive = Path(tempfile.mkdtemp(dir=root, prefix=f'{stage}.old-'))
            for path in existing:
                path.rename(archive / path.name)
    log_path = root / f'{stage}.log'
    if log_path.is_symlink():
        raise ValueError('refusing redirected stage log')
    start = time.monotonic()
    prior_wall = previous['wall_s'] if previous and spec.gpu else 0
    # The registered training box is the trainer's own clock, kept in last.pt across
    # resumes. The driver's limit is only a backstop for each attempt.
    runs = 2 if stage == 'parity' else 1
    deadline = start + spec.hours * 3960 + (runs * GRACE if spec.gpu else 0)
    record = {'exit_code': None, 'inputs': inputs, 'outputs': {}, 'settings': settings,
              'wall_s': prior_wall, 'log': str(log_path)}
    state[stage] = record
    write_json(state_path, state)
    rc = 1
    try:
        with log_path.open('a', buffering=1) as log:
            ctx = Run(root, stage, False, workers, device, log, lambda: deadline - time.monotonic())
            try:
                rc = getattr(ctx, spec.action)()
                if rc == 0:
                    for p in output_paths:
                        record['outputs'][str(p)] = snapshot(p)
                    for path, expected in inputs.items():
                        if snapshot(Path(path)) != expected:
                            raise ValueError(f'input changed during {stage}: {path}')
            except (Exception, SystemExit) as exc:
                log.write(f'{type(exc).__name__}: {exc}\n')
                rc = 1 if not isinstance(exc, SystemExit) else int(exc.code or 1)
                raise
    finally:
        record['exit_code'] = rc
        record['log_sha256'] = digest(log_path) if log_path.is_file() else None
        if rc == 124:
            record['timeout'] = True
        record['wall_s'] = prior_wall + time.monotonic() - start
        write_json(state_path, state)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=STAGES)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--workers', type=int, choices=range(1, 15), default=1)
    ap.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    a = ap.parse_args()
    try:
        return run(a.stage, a.root, a.dry_run, workers=a.workers, device=a.device)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
