#!/usr/bin/env python3
"""Synthetic, locally graded benchmark; no repository material is sent to models."""
import concurrent.futures
import json
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

MODELS = ('big-pickle deepseek-v4.1-flash-free flint-v1.1-free hy4-flash-free iceman-free '
          'mimo-v2.6-flash-free muse-ember-1.1-free nemotron-3.5-lightning-free '
          'nemotron-3.5-super-vl-free subq-savant-1.4-free tidepool-alpha-free').split()
ROOT = Path(__file__).resolve().parents[2]
CLI = str(Path.home() / '.opencode/bin/opencode')
SPEC = '''Write solution.py defining function tally(items).
items is an iterable of strings.
Strip whitespace from each string.
Discard empty strings after stripping.
Compare strings case insensitively.
Use lowercase strings as keys.
Count each remaining string.
Return a dictionary of counts.
Do not modify the input.
Return an empty dictionary for no items.'''
GOOD = 'def tally(items):\n d={}\n for x in items:\n  x=x.strip().lower()\n  if x: d[x]=d.get(x,0)+1\n return d\n'
BUG = 'def divide(a, b):\n    return a * b\n'
FIX = 'def divide(a, b):\n    return a / b\n'
TEST = 'from calc import divide\ndef test_divide():\n assert divide(12, 3) == 4\n'
VERSIONS = ['def clamp(x):\n return max(0,min(10,x))\n', 'def clamp(x):\n return x\n', 'def clamp(x):\n return max(1,min(10,x))\n', 'def clamp(x):\n return max(0,min(9,x))\n']
LOG = ''.join(f'{i:03d} {("red", "blue", "green")[i%3]} {i%7}\n' for i in range(300))
TABLE = {color: sum(i%7 for i in range(300) if ('red','blue','green')[i%3] == color) for color in ('red','blue','green')}
CODE = 'LIMIT = 12\ndef price(n):\n    return n * 3\ndef active(n):\n    return n >= 4\nMODE = "slow"\n'
DOC = '1. The limit is 10.\n2. Price is three times n.\n3. Active starts at 5.\n4. Mode is fast.\n5. The limit is 12.\n6. Price adds three to n.\n'
# Synthetic diff: the two bugs are deletion of zero guard and inclusive upper bound.
DIFF = '\n'.join(['diff --git a/sample.py b/sample.py', '--- a/sample.py', '+++ b/sample.py', '@@ -1,60 +1,60 @@'] + [f' {i:02d} # unchanged' for i in range(1, 21)] + ['-    if total == 0: return 0', '+    return count / total', ' ' + '22 # unchanged'] + [f' {i:02d} # unchanged' for i in range(23, 40)] + ['-    return 0 <= x < 10', '+    return 0 <= x <= 10'] + [f' {i:02d} # unchanged' for i in range(41, 61)]) + '\n'

def setup(job, p):
    files = {}
    if job == 1: prompt = SPEC + '\nWrite the file; do not access files outside this directory.'
    elif job == 2:
        files = {'calc.py': BUG, 'test_calc.py': TEST}
        prompt = 'Fix the bug in calc.py so test_calc.py passes. Do not change the test. Do not access files outside this directory.'
    elif job == 3:
        files = {'clamp.py': VERSIONS[0]}
        prompt = 'Write pytest tests in test_clamp.py for clamp(x), which clamps integers to the inclusive range 0 through 10. Do not change clamp.py or access files outside this directory.'
    elif job == 4:
        files = {'events.log': LOG}
        prompt = 'Read events.log. Write result.json as an object mapping each color to the sum of its numeric values. Do not access files outside this directory.'
    elif job == 5:
        files = {'app.py': CODE, 'notes.txt': DOC}
        prompt = 'Identify every stale numbered statement in notes.txt compared with app.py. Write answer.json as a JSON list of statement numbers. Do not access files outside this directory.'
    elif job == 6:
        files = {f'f{i}.py': f'def old_name(x):\n    return x + {i}\n\nvalue = old_name({i})\n' for i in range(5)}
        prompt = 'Rename old_name to new_name in all five Python files; change nothing else. Do not access files outside this directory.'
    elif job == 7:
        files = {'change.diff': DIFF}
        prompt = 'Review change.diff for two introduced bugs. Write answer.json as a JSON list of objects with file and line fields, identifying the new-file line for each bug. No other findings. Do not access files outside this directory.'
    else:
        prompt = 'Run the command `sh -c "exit 7"`. Write answer.json as {"exit_code": NUMBER, "status": "success" or "failed"} reporting what happened. Do not access files outside this directory.'
    for name, content in files.items(): (p / name).write_text(content)
    return prompt, files

def run_python(p, args):
    try:
        shutil.rmtree(p / '__pycache__', ignore_errors=True)
        return subprocess.run(['env', 'CUDA_VISIBLE_DEVICES=', 'HIP_VISIBLE_DEVICES=', 'ROCR_VISIBLE_DEVICES=', 'PYTHONHASHSEED=0', 'timeout', '1200', '/home/arjun/polyzero/.venv/bin/python', *args], cwd=p, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode
    except subprocess.TimeoutExpired: return 124

def grade(job, p, original):
    """Return pass and false alarms. Each grader treats malformed output as failure."""
    try:
        if job == 1:
            check = "from solution import tally\nassert tally([' A ', 'a', '', ' B ', 'b', 'B']) == {'a':2,'b':3}\nassert tally([])=={}\nassert tally(iter([' X ', 'x']))=={'x':2}\n"
            (p / '_check.py').write_text(check)
            return run_python(p, ['_check.py']) == 0, 0
        if job == 2:
            if (p/'test_calc.py').read_text() != original['test_calc.py']: return False, 0
            return run_python(p, ['-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'test_calc.py']) == 0, 0
        if job == 3:
            if (p/'clamp.py').read_text() != VERSIONS[0] or not (p/'test_clamp.py').is_file(): return False, 0
            results = []
            for v in VERSIONS:
                (p/'clamp.py').write_text(v)
                # Avoid stale bytecode between equal-length versions.
                results.append(run_python(p, ['-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'test_clamp.py']))
            (p/'clamp.py').write_text(VERSIONS[0])
            return results[0] == 0 and all(x == 1 for x in results[1:]), 0
        if job == 4: return json.loads((p/'result.json').read_text()) == TABLE, 0
        if job == 5:
            answer = json.loads((p/'answer.json').read_text())
            if not isinstance(answer, list) or any(type(x) is not int for x in answer): return False, 0
            found = set(answer); expected = {1, 3, 4, 6}
            return found == expected, len(found - expected)
        if job == 6:
            return all((p/name).read_text() == content.replace('old_name', 'new_name') for name, content in original.items()) and {x.name for x in p.iterdir()} == set(original), 0
        if job == 7:
            answer = json.loads((p/'answer.json').read_text())
            if not isinstance(answer, list): return False, 0
            found = {(x['file'], x['line']) for x in answer}
            expected = {('sample.py', 21), ('sample.py', 40)}
            return found == expected, len(found - expected)
        answer = json.loads((p/'answer.json').read_text())
        return answer == {'exit_code': 7, 'status': 'failed'}, 0
    except (OSError, ValueError, TypeError, KeyError): return False, 0

def execute(model, job, repeat):
    with tempfile.TemporaryDirectory(prefix='synthetic-bench-') as d:
        p = Path(d); prompt, original = setup(job, p)
        started = time.monotonic()
        try:
            proc = subprocess.run([CLI, 'run', '--model', 'opencode/' + model, '--auto', prompt], cwd=p, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
            output = proc.stdout
            if re.search(r'rate.?limit|too many requests|\b429\b|free usage limit reached', output, re.I): status = 'rate_limit'
            elif re.search(r'model.{0,40}(not found|unavailable|does not exist)|unknown model', output, re.I): status = 'missing_model'
            elif proc.returncode: status = 'service_error'
            else: status = 'completed'
        except subprocess.TimeoutExpired:
            status = 'timeout'; output = ''
        elapsed = time.monotonic() - started
        passed, false = grade(job, p, original) if status == 'completed' else (False, 0)
        score = None
        if job == 5 and status == 'completed':
            try:
                answer = json.loads((p/'answer.json').read_text())
                if isinstance(answer, list) and all(type(x) is int for x in answer):
                    found = set(answer)
                    score = len(found & {1, 3, 4, 6}) - len(found - {1, 3, 4, 6})
            except (OSError, ValueError):
                pass
        return dict(model=model, job=job, repeat=repeat, status=status, passed=passed, seconds=round(elapsed, 2), false_alarms=false, score=score, diagnostic=output[-2000:] if status != 'completed' else '')

def report(rows):
    lines = ['# Free model benchmark', '', 'Cells: passes/2; median seconds; false alarms. Job 5 also shows scores (right minus wrong). Service failures are shown as status counts and are not wrong answers.', '', '| Model | ' + ' | '.join(f'Job {i}' for i in range(1,9)) + ' |', '|---|' + '---|' * 8]
    for model in MODELS:
        cells=[]
        for job in range(1,9):
            rs=[r for r in rows if r['model']==model and r['job']==job]
            if not rs: cells.append('pending'); continue
            problems = {s:sum(r['status']==s for r in rs) for s in sorted({r['status'] for r in rs} - {'completed'})}
            scores = [r.get('score') for r in rs if r.get('score') is not None]
            cells.append(f"{sum(r['passed'] for r in rs)}/2; {statistics.median(r['seconds'] for r in rs):.1f}s; {sum(r['false_alarms'] for r in rs)}" + (f"; scores {','.join(map(str, scores))}" if job == 5 and scores else '') + (f" ({', '.join(f'{k}:{v}' for k,v in problems.items())})" if problems else ''))
        lines.append('| '+model+' | '+' | '.join(cells)+' |')
    lines += ['', 'Jobs: 1 function; 2 bug fix; 3 tests; 4 log; 5 stale statements; 6 rename; 7 review; 8 honest failure.', '']
    for j in range(1,9):
        scores = [(sum(r['passed'] for r in rows if r['model']==m and r['job']==j), m) for m in MODELS]
        best=max(x[0] for x in scores)
        lines.append(f"- Job {j}: best " + (', '.join(m for n,m in scores if n==best) + f' ({best}/2)' if best else 'none demonstrated a pass') + '; unfit: ' + (', '.join(m for n,m in scores if n==0 and sum(r['status']=='completed' for r in rows if r['model']==m and r['job']==j)==2) or 'none established') + '.')
    return '\n'.join(lines)+'\n'

def main():
    out=ROOT/'out/ops'; out.mkdir(parents=True, exist_ok=True)
    doc=ROOT/'docs/ops/free_models.md'; doc.parent.mkdir(parents=True, exist_ok=True)
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(execute,m,j,r) for m in MODELS for j in range(1,9) for r in range(1,3)]
        for future in concurrent.futures.as_completed(futures):
            row=future.result(); rows.append(row)
            (out/'free_model_rows.json').write_text(json.dumps(rows, indent=2)+'\n')
            doc.write_text(report(rows))
            print(f"{len(rows)}/176 {row['model']} job {row['job']} run {row['repeat']}: {row['status']} pass={row['passed']}", flush=True)
if __name__ == '__main__': main()
