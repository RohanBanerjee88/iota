# iota seed sweep `traj2`

- **updated:** 2026-12-21 02:05 UTC (last: `sweep bias0_s05 stopped`)
- **code:** `1ea2dcf` on `claude/wonderful-ritchie-hbm5zn` · **device:** Tesla T4
- **on track** = held-out recall (assoc, full difficulty) ≥ 0.4 at the stop step. At 9k it matched the
  15k outcome in 23 of 24 full runs (PROGRESS.md 2026-10-27). Jobs are the full schedule stopped early.

## Per cell

| cell | lr | gate bias | jobs done | failed | on track | mean @1.5k | mean @3k | mean @last | median @last, on-track runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bias0 | 0.0015 | 0.0 | 1 | 0 | 1/1 | 0.012 | 0.333 | 0.404 | 0.404 |
| nudge | 0.0015 | 0.001 | 1 | 0 | 0/1 | 0.012 | 0.022 | 0.024 | – |

Fisher exact (two-sided), on track bias0 vs nudge: **p = 1.000** (1/1 vs 0/1).
Mann-Whitney (two-sided), held-out recall at the stop step among on-track runs: p = 1.000 (n = 1 vs 0).

## Jobs

| job | status | last step | @1.5k | @3k | @6k | @last | on track | first step ≥ thresh | minutes | gpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bias0_s05 | stopped | 4000 | 0.0121 | 0.3331 |  | 0.4044 | 1 | 4000 | 29 | 1 |
| nudge_s05 | stopped | 4000 | 0.0118 | 0.022 |  | 0.0235 | 0 |  | 27 | 0 |
