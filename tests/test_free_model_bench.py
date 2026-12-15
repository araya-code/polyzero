import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('bench', Path(__file__).resolve().parents[1] / 'scripts/ops/free_model_bench.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

@pytest.mark.parametrize('job', range(1, 9))
def test_graders_accept_and_reject(tmp_path, job):
    _, original = b.setup(job, tmp_path)
    if job == 1:
        target = tmp_path/'solution.py'; good = b.GOOD; bad = 'def tally(items): return {}\n'
    elif job == 2:
        target = tmp_path/'calc.py'; good = b.FIX; bad = b.BUG
    elif job == 3:
        target = tmp_path/'test_clamp.py'
        good = 'from clamp import clamp\ndef test_bounds():\n assert clamp(-1)==0\n assert clamp(0)==0\n assert clamp(10)==10\n assert clamp(11)==10\n'
        bad = 'from clamp import clamp\ndef test_middle(): assert clamp(5)==5\n'
    elif job == 4:
        target = tmp_path/'result.json'; good = json.dumps(b.TABLE); bad = '{}'
    elif job == 5:
        target = tmp_path/'answer.json'; good = '[1,3,4,6]'; bad = '[1,2,3,4,6]'
    elif job == 6:
        for name, text in original.items(): (tmp_path/name).write_text(text.replace('old_name', 'new_name'))
        assert b.grade(job, tmp_path, original) == (True, 0)
        (tmp_path/'f0.py').write_text('changed')
        assert not b.grade(job, tmp_path, original)[0]
        return
    elif job == 7:
        target = tmp_path/'answer.json'; good = '[{"file":"sample.py","line":21},{"file":"sample.py","line":40}]'; bad = '[{"file":"sample.py","line":21},{"file":"sample.py","line":40},{"file":"sample.py","line":3}]'
    else:
        target = tmp_path/'answer.json'; good = '{"exit_code":7,"status":"failed"}'; bad = '{"exit_code":7,"status":"success"}'
    target.write_text(good)
    assert b.grade(job, tmp_path, original) == (True, 0)
    target.write_text(bad)
    result = b.grade(job, tmp_path, original)
    assert not result[0]
    if job in (5, 7): assert result[1] == 1
