# iota seed sweep `traj2`

- **updated:** 2026-12-21 02:34 UTC (last: `sweep nudge_s08 stopped`)
- **code:** `1ea2dcf` on `claude/wonderful-ritchie-hbm5zn` · **device:** Tesla T4
- **on track** = held-out recall (assoc, full difficulty) ≥ 0.4 at the stop step. At 9k it matched the
  15k outcome in 23 of 24 full runs (PROGRESS.md 2026-10-27). Jobs are the full schedule stopped early.

## Per cell

| cell | lr | gate bias | jobs done | failed | on track | mean @1.5k | mean @3k | mean @last | median @last, on-track runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bias0 | 0.0015 | 0.0 | 2 | 0 | 2/2 | 0.056 | 0.322 | 0.417 | 0.417 |
| nudge | 0.0015 | 0.001 | 2 | 0 | 0/2 | 0.021 | 0.068 | 0.082 | – |

Fisher exact (two-sided), on track bias0 vs nudge: **p = 0.333** (2/2 vs 0/2).
Mann-Whitney (two-sided), held-out recall at the stop step among on-track runs: p = 1.000 (n = 2 vs 0).

## Jobs

| job | status | last step | @1.5k | @3k | @6k | @last | on track | first step ≥ thresh | minutes | gpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bias0_s05 | stopped | 4000 | 0.0121 | 0.3331 |  | 0.4044 | 1 | 4000 | 29 | 1 |
| nudge_s05 | stopped | 4000 | 0.0118 | 0.022 |  | 0.0235 | 0 |  | 27 | 0 |
| bias0_s08 | stopped | 4000 | 0.0994 | 0.3115 |  | 0.4287 | 1 | 4000 | 27 | 0 |
| nudge_s08 | stopped | 4000 | 0.0307 | 0.1149 |  | 0.1415 | 0 |  | 29 | 1 |
