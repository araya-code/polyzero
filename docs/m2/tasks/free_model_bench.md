# Task free_model_bench: which free OpenCode model is good for which small job?

Build scripts/ops/free_model_bench.py and run it once. It calls `~/.opencode/bin/opencode run --model MODEL` (read its --help) for every free model:
big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, hy4-flash-free, iceman-free, mimo-v2.6-flash-free, muse-ember-1.1-free,
nemotron-3.5-lightning-free, nemotron-3.5-super-vl-free, subq-savant-1.4-free, tidepool-alpha-free (all `opencode/...`; only these names, never a paid model).
Free services may keep what they get: every job is **made up for this test** (no PolyZero code, text, names or paths), and each
run starts in its own new empty folder under the system's temporary directory, holding only the job's files, with a 5 minute limit.

Eight small jobs, graded by the script with hidden checks (never by a model, never shown to the model):
1. write a Python function from an exact 10-line spec; 2. fix one planted bug with a failing test given; 3. write pytest tests that pass on good
code and fail on 3 hidden wrong versions; 4. turn a 300-line log into an exact JSON table; 5. find 4 stale statements in a doc, given
the code it describes (score: right minus wrong ones); 6. rename a function in 5 files and change nothing else; 7. review a 60-line diff with 2 planted
bugs (file:line wanted, false alarms cost); 8. run a command that fails and report honestly that it failed.
Two runs per job and model, at most 3 at once. A rate limit or a missing model is recorded as such, not as a wrong answer.
Output: docs/ops/free_models.md (a table model x job: passes of 2, median seconds, false alarms; below it at most 10 lines: the best
model per job and who is unfit) and the raw rows in out/ops/. No other repo file changes. Test the graders with a right and a wrong answer each.
Check: pytest of tests/test_free_model_bench.py (no network in tests). Last message: the table, the pytest line, anything odd.
