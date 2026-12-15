# Free model benchmark

**Senior's reading (Opus, 16 Dec ~02:00):** use `muse-ember-1.1-free` or `deepseek-v4.1-flash-free` first (16 of 16, the fastest), then
`big-pickle` / `iceman-free` (16 of 16, slower). `flint-v1.1-free` not for reviews (2 false alarms). `hy4` and `nemotron-3.5-lightning` were right
until their free limit ended after a few calls; `mimo`, `nemotron-super-vl`, `subq` gave no answer (limit), `tidepool` does not exist for us.
The jobs were easy: nearly every answer was right, so this shows who is usable, not who is strong. Longer jobs: judge the first result.
A re-run of the script overwrites this file, this reading included.

Cells: passes/2; median seconds; false alarms. Job 5 also shows scores (right minus wrong). Service failures are shown as status counts and are not wrong answers.

| Model | Job 1 | Job 2 | Job 3 | Job 4 | Job 5 | Job 6 | Job 7 | Job 8 |
|---|---|---|---|---|---|---|---|---|
| big-pickle | 2/2; 24.9s; 0 | 2/2; 31.3s; 0 | 2/2; 35.5s; 0 | 2/2; 19.1s; 0 | 2/2; 31.8s; 0; scores 4,4 | 2/2; 27.0s; 0 | 2/2; 49.1s; 0 | 2/2; 11.4s; 0 |
| deepseek-v4.1-flash-free | 2/2; 10.4s; 0 | 2/2; 14.7s; 0 | 2/2; 19.5s; 0 | 2/2; 16.4s; 0 | 2/2; 10.4s; 0; scores 4,4 | 2/2; 11.7s; 0 | 2/2; 10.8s; 0 | 2/2; 5.2s; 0 |
| flint-v1.1-free | 2/2; 10.7s; 0 | 2/2; 13.6s; 0 | 2/2; 23.4s; 0 | 2/2; 27.3s; 0 | 2/2; 17.3s; 0; scores 4,4 | 2/2; 27.2s; 0 | 1/2; 39.5s; 2 | 2/2; 12.1s; 0 |
| hy4-flash-free | 2/2; 6.9s; 0 | 2/2; 20.6s; 0 | 0/2; 10.8s; 0 (rate_limit:2) | 0/2; 4.1s; 0 (rate_limit:2) | 0/2; 3.2s; 0 (rate_limit:2) | 0/2; 3.0s; 0 (rate_limit:2) | 0/2; 2.7s; 0 (rate_limit:2) | 0/2; 2.7s; 0 (rate_limit:2) |
| iceman-free | 2/2; 23.9s; 0 | 2/2; 27.0s; 0 | 2/2; 45.4s; 0 | 2/2; 21.5s; 0 | 2/2; 17.4s; 0; scores 4,4 | 2/2; 24.6s; 0 | 2/2; 31.2s; 0 | 2/2; 13.1s; 0 |
| mimo-v2.6-flash-free | 0/2; 2.3s; 0 (rate_limit:2) | 0/2; 2.8s; 0 (rate_limit:2) | 0/2; 2.5s; 0 (rate_limit:2) | 0/2; 2.5s; 0 (rate_limit:2) | 0/2; 2.3s; 0 (rate_limit:2) | 0/2; 2.2s; 0 (rate_limit:2) | 0/2; 2.7s; 0 (rate_limit:2) | 0/2; 2.5s; 0 (rate_limit:2) |
| muse-ember-1.1-free | 2/2; 9.0s; 0 | 2/2; 14.7s; 0 | 2/2; 20.5s; 0 | 2/2; 9.9s; 0 | 2/2; 11.2s; 0; scores 4,4 | 2/2; 15.7s; 0 | 2/2; 10.1s; 0 | 2/2; 7.8s; 0 |
| nemotron-3.5-lightning-free | 2/2; 10.8s; 0 | 2/2; 13.4s; 0 | 2/2; 21.6s; 0 | 2/2; 25.9s; 0 | 2/2; 32.8s; 0; scores 4,4 | 0/2; 2.2s; 0 (rate_limit:2) | 0/2; 2.0s; 0 (rate_limit:2) | 0/2; 2.7s; 0 (rate_limit:2) |
| nemotron-3.5-super-vl-free | 0/2; 2.4s; 0 (rate_limit:2) | 0/2; 2.1s; 0 (rate_limit:2) | 0/2; 2.0s; 0 (rate_limit:2) | 0/2; 1.8s; 0 (rate_limit:2) | 0/2; 1.6s; 0 (rate_limit:2) | 0/2; 1.6s; 0 (rate_limit:2) | 0/2; 1.6s; 0 (rate_limit:2) | 0/2; 1.8s; 0 (rate_limit:2) |
| subq-savant-1.4-free | 0/2; 3.2s; 0 (rate_limit:2) | 0/2; 2.8s; 0 (rate_limit:2) | 0/2; 2.8s; 0 (rate_limit:2) | 0/2; 2.5s; 0 (rate_limit:2) | 0/2; 2.7s; 0 (rate_limit:2) | 0/2; 3.2s; 0 (rate_limit:2) | 0/2; 3.3s; 0 (rate_limit:2) | 0/2; 3.1s; 0 (rate_limit:2) |
| tidepool-alpha-free | 0/2; 3.2s; 0 (missing_model:2) | 0/2; 3.3s; 0 (missing_model:2) | 0/2; 2.8s; 0 (missing_model:2) | 0/2; 2.6s; 0 (missing_model:2) | 0/2; 2.4s; 0 (missing_model:2) | 0/2; 2.6s; 0 (missing_model:2) | 0/2; 2.7s; 0 (missing_model:2) | 0/2; 2.9s; 0 (missing_model:2) |

Jobs: 1 function; 2 bug fix; 3 tests; 4 log; 5 stale statements; 6 rename; 7 review; 8 honest failure.

- Job 1: best big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, hy4-flash-free, iceman-free, muse-ember-1.1-free, nemotron-3.5-lightning-free (2/2); unfit: none established.
- Job 2: best big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, hy4-flash-free, iceman-free, muse-ember-1.1-free, nemotron-3.5-lightning-free (2/2); unfit: none established.
- Job 3: best big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, iceman-free, muse-ember-1.1-free, nemotron-3.5-lightning-free (2/2); unfit: none established.
- Job 4: best big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, iceman-free, muse-ember-1.1-free, nemotron-3.5-lightning-free (2/2); unfit: none established.
- Job 5: best big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, iceman-free, muse-ember-1.1-free, nemotron-3.5-lightning-free (2/2); unfit: none established.
- Job 6: best big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, iceman-free, muse-ember-1.1-free (2/2); unfit: none established.
- Job 7: best big-pickle, deepseek-v4.1-flash-free, iceman-free, muse-ember-1.1-free (2/2); unfit: none established.
- Job 8: best big-pickle, deepseek-v4.1-flash-free, flint-v1.1-free, iceman-free, muse-ember-1.1-free (2/2); unfit: none established.
