# iota — progress log

The lab notebook. **Newest first.** Every Kaggle run gets an entry in the run log with
its outcome and what we changed because of it. The raw numbers for each run live on the
[`kaggle-results`](https://github.com/RohanBanerjee88/iota/tree/kaggle-results) branch
under `runs/<run_id>/SUMMARY.md`. This file holds the *decisions*.

## Where we are (2026-10-13)

**Done:** the deliverable figure exists, with three seeds and every run passing the sanity gate:
[`figures/seeds/money_figure_seeds.png`](figures/seeds/money_figure_seeds.png), with every number in
[`figures/seeds/SEEDS.md`](figures/seeds/SEEDS.md). The final-result entry (2026-10-05) below states what it shows
and its caveats. The paper audit (passes 5 and 6, three seeds) is in: the linear model's failure is load, not
distance, and teacher forcing does not inflate any headline number.

Pass 7 (2026-10-06) rejected the "asking a question damages a recurrent memory" hypothesis: no architecture
recalls worse after answered questions than after matched filler.

r07 (2026-10-07) showed the gate-init "bug" was load-bearing: with the configured init (γ₀ ≈ 0.9975) recall
collapses for GLA *and* the hybrid (32 facts: 0.88 → 0.36 and 1.00 → 0.36).

Pass 8 (2026-10-07) confirmed r07's gates stayed pinned near 1. The legacy init's models learned what r07's
couldn't: a fast-forgetting first layer, and layers that forget filler more than facts.

Pass 9 (2026-10-07) showed layer 0's forgetting is necessary for recall in every model. Pinning layer 0 at
"keep" drops all six legacy models to chance.

r08 (2026-10-07) split the answer. With the gate unsaturated (bias 2) the **hybrid fully recovers** (1.00 at
32 facts, as r04), but the **pure GLA gets worse** (0.14 at 32 facts; r07 0.36, r04 0.88).

r09 (2026-10-08) closed the init question. With a zero gate weight, bias 0 reproduces r04: GLA 0.86 at 32 facts
(r04 0.88), and the hybrid scores 1.00. Bias 2 fails the GLA (0.14) and bias 6 fails both. So the starting gate
bias decides whether a pure GLA learns recall. Correction (2026-10-13): r04–r06's init (bias 0 + random
weight) is NOT equivalent to bias 0 with a zero weight; it is 0.10 better at 32 facts on paired seeds. It is still a
standard, documentable init, and Results 1–3 keep that label.

Seed 1 (r10, r11; 2026-10-10) kept the direction but shrank the gap. Bias 0 beat bias 2 at every load (32 facts:
0.75 vs 0.52; seed 0: 0.86 vs 0.14), but neither met its pre-registered threshold. So "bias 2 fails" is
seed-dependent, while "bias 0 learns recall faster and better" holds on both seeds. Layer 0's forgetting is
necessary in all 12 GLA/hybrid models tested (every run except r07, whose gates never learned to forget).

Seed 2 (r12, r13; 2026-10-11) matched seed 0: bias 0 0.88 vs bias 2 0.15 at 32 facts. Over three seeds, bias 0
beats bias 2 at every load on every seed (mean 0.83 vs 0.27 at 32 facts). The pre-registered thresholds hold on 2
of 3 seeds, with seed 1 in between. The gate-init study is complete for this scale.

**Writing status (2026-10-13):** a scoped paper draft exists outside the repo, kept private until the preprint.
Working title: "When does longer initial memory hurt recall learning?". The explanation of the init effect is still
open.

**Update (2026-10-19): the init effect depends on the lr, with 3 seeds at two lrs (r08–r13, r25, r27, r29–r32).** At
lr 1.5e-3 bias 0 beats bias 2 on all 3 seeds, by 0.24–0.72 at 32 facts. At lr 7.5e-4 bias 2 is ahead on all 3 seeds,
by 0.05–0.16. Failures at either lr are stalls: held-out recall sits at 0.1–0.25 for thousands of steps. The only
settings with good recall on all 3 seeds are bias 0 and the legacy init at 1.5e-3. Bias 2 has no tested lr that works
on every seed, and lowering the lr made bias 0 fail one seed (r32). See the 2026-10-19 entry.

**Update (2026-10-20): with 5 seeds at lr 7.5e-4 the "flip" is gone; longer initial memory is less reliable at both
lrs.** At 7.5e-4 the paired gaps (bias 2 − bias 0, 32 facts) are +0.05 / +0.05 / +0.16 / −0.72 / −0.37, and the means
are 0.56 (bias 2) vs 0.73 (bias 0). Over both lrs (8 seed–lr runs per init), bias 2 learned recall (≥ 0.70) in 2 of 8
and stalled (< 0.40) in 4 of 8. Bias 0 learned in 7 of 8 and stalled in 1 of 8. Every bias-2 run starts faster (8 of
8 at ≥ 0.06 held-out recall by step 1.5k; bias 0, 9 of 9 at ≤ 0.06). The penalty is largest at the standard lr.
Seeds 3–4 at 1.5e-3 (r37–r40) are prepared. See the 2026-10-20 entry.

**Update (2026-10-26): seed 3 at the standard lr reverses the original result, and the init effect on final recall
is not established.** r37 (bias 2, lr 1.5e-3, seed 3) reached 0.955 at 32 facts, the best GLA so far at 32 and 64
facts. r38 (bias 0, same seed and lr) stalled at 0.225. Over 9 paired seed–lr comparisons the mean gap is −0.20
(bias 0 ahead; t ≈ −1.2). Learned (≥ 0.70) is 3 of 9 runs for bias 2 against 7 of 9 for bias 0 (Fisher p ≈ 0.15).
This corrects the 2026-10-08 / 10-11 statements that bias 0 beats bias 2 "on every seed" and that "the gate-init
study is complete": those rested on seeds 0–2, which happened to favour bias 0. Still robust:
- bias-2 runs start faster (corrected 2026-10-27: at 1.5k steps bias 2 beats bias 0 in 109 of 110 run pairs; r13
  0.057 vs r30 0.065 is the exception, so the "≥ 0.06 / ≤ 0.06" split rested on rounding);
- outcomes are bimodal (learn or stall) for both inits;
- layer 0's forgetting is necessary in every trained model.
See the 2026-10-26 entry.

**Update (2026-10-27): seed 4 at the standard lr (r39, r40) and the sweep changed to 9k steps.** r39 (bias 2) is the
best GLA we have trained: 0.99 / 0.95 / 0.81 at 32 / 64 / 128 facts. r40 (bias 0) learned slowly to 0.85. Over 10
paired seed–lr comparisons: mean gap −0.16 (t ≈ −1.1); learned 4/10 (bias 2) vs 8/10 (bias 0), Fisher p ≈ 0.17.
Exploratory: when bias 2 learns, it reaches higher capacity. Three of its 4 learned runs beat every learned bias-0 run
at 64 facts. Before any sweep job ran, the sweep moved to a 9k stop with a 0.40 threshold, because the 6k proxy missed
slow starters such as r40. See the 2026-10-27 entry.

**Update (2026-11-21): the pre-registered sweep answers the init question — no detectable effect.** At lr 1.5e-3, over
seeds 0–24, 17/24 bias-0 runs and 18/25 bias-2 runs are on track at 9k (71% vs 72%; Fisher p = 1.0; difference
+0.01, approx. 95% CI −0.24 to +0.26). The only init effect that survives is an early head start for bias 2 (1.5k
steps: AUC 0.77, p = 0.001), gone by 3k (AUC 0.52). About 29% of runs fail whatever the init, and on the same seed the
two inits fail **independently** (2 seeds where both fail; 2.0 expected by chance). The original "bias 2 fails" (3/3
vs 0/3) was a ~1-in-60 draw. See the 2026-11-21 entry for the plan that follows.

**Update (2026-11-23): training is deterministic but chaotic, and recall is limited by how well a model encodes the
key.** Exact reruns reproduce every eval to 4 decimals, even on the other GPU. Moving the gate bias of a run from 0 to
0.001 flipped the outcome on all 4 seeds tried: two learners stalled, two stallers learned. The curves split by step
1.5k–2k. With `bias0_s17` (on track) the sweep's primary is exactly 18/25 vs 18/25. Pass 11 rejected the
recency-buffer idea: recall does not depend on a fact's position or on filler distance. It depends on the key's
digits. Models behave as if they identify a key only by part of it. In-between models match the zero-parameter
prediction for "digit count + last digit" (r35: 0.89 / 0.41 / 0.87, 0.54 overall, against a predicted
1.00 / 0.41 / 0.79, 0.54), and stalled models look closer to "digit count only". See the 2026-11-23 entry.

**Next:** the discriminating experiments (step 0 done, see the 2026-10-13 entry):
1. ~~pass 10 gate-replay controls on r04–r13~~ done 2026-10-13: the *timing* of layer-0 forgetting matters (see entry)
2. per-layer init: seeds 0–1 done (r14–r17); seed-dependent (see 2026-10-15 entry); seed 2 (r22, r23) prepared
3. ~~lr probe r18/r19~~ done 2026-10-15: the init effect depends on the learning rate (see entry)
4. **tuned-lr full protocol** (~3 h per run). r25 (bias 2 at 7.5e-4, seed 0) done 2026-10-15: 0.93 at 32 facts,
   the best seed-0 GLA (see entry). Same-lr column at 7.5e-4 done 2026-10-19 (r30, r31, r27, r32, r29), plus r24.
   The init effect flips sign between the two lrs, and r25 did not replicate (see the 2026-10-19 entry). Seeds 3–4 at
   lr 7.5e-4 (r33–r36) done 2026-10-20: no consistent sign at 7.5e-4, and bias 0 leads on the mean. Seeds 3–4 at the
   standard lr (r37–r40): seed 3 done 2026-10-26, reversed (bias 2 0.96, bias 0 0.23). Next `BATCH = "std_s4"` (r39,
   r40) done 2026-10-27. The seed sweep `sw1` (built 2026-10-26, amended 2026-10-27): 20 more seeds per init at
   lr 1.5e-3, stopped at 9k steps, two jobs at once (notebook cell 9e, `PLAN = "sweep"`). Seeds 5–10 done
   2026-10-28; seeds 11–24 done 2026-11-12 (39 of 40 jobs; `bias0_s17` was not started, cut by the session budget).
   Result 2026-11-21: no detectable init effect (see entry). Session A done 2026-11-23 (pass 11, `rep1`,
   `bias0_s17`): deterministic-but-chaotic training, and a key-encoding account of recall (see entry). Next: Session
   B (prepared 2026-11-23): pass 12 on every saved checkpoint, then `traj1` (the rep1 twins with snapshots);
   notebook `PLAN = "sessB"`, cells 9b and 9e, ~7.5 h.
5. 30k-step pair r20/r21 (~10.5 h) and per-layer seed 2 (r22/r23): prepared, deferred behind 4

Then a second model scale.

## Run log

| run | date | code | plan | outcome | decision |
|---|---|---|---|---|---|
| r33, r34 | 2026-10-19 | `09602bd` | lowlr_s3 ✅ (+ pass 8, 9, 10) | seed 3, lr 7.5e-4: bias 2 0.17 @32 (stall from 3k), bias 0 0.90 | the flip does not hold (gap −0.72); at 7.5e-4 no consistent sign, stalls 2/4 (bias 2) vs 1/4 (bias 0); bias 2 leads at 1.5k steps in all 7 runs |
| r37, r38 | 2026-10-26 | `45e8d0d` | std_s3 ✅ (+ pass 8, 9, 10) | seed 3, lr 1.5e-3: bias 2 0.955 @32, 0.80 @64 (best GLA yet); bias 0 0.225 @32 (near-chance until 6k, then a plateau at 0.25; control drops to 0.11 at 4096 tokens) | the standard-lr result does not hold at seed 3; 9-pair gap −0.20 (t ≈ −1.2), learned 3/9 vs 7/9 (p ≈ 0.15): the init effect on final recall is not established |
| traj2 | — | `iota/gatetraj.py`, `train.snapshot_from/_to`, `seed_sweep --gate-traj --keep-snapshots` | prepared | the rep1 twins (seeds 5, 8, 9, 12) to 4k, weights every 100 steps over 500–4000; pass 12 + layer-0 gate timing on each; weights kept in the session output | notebook `PLAN="sweep"` (cell 9e), ~3 h |
| traj1 | 2026-12-09 | `0bc3f55` | traj1 ✅ (8 jobs, 2 at once, ~5.7 h) | all 8 curves identical to rep1 / sw1; stallers have zero last-digit selectivity at every snapshot (max 0.03 of 72), every learner develops it by 2–3.5k; stallers turn to length-only addressing only 2.5–5k after the split; learners skip the coarse stage in 3 of 4 | the outcome is whether a run acquires digit matching in the 2–3.5k window; next: what in the network decides that |
| pass 12 | 2026-12-09 | `f2b92df` | pass 12 on 29 runs ✅ (`PLAN="audit"`, 10 min) | 92–100% of wrong answers are another fact's value; the "digit count + last digit" code is rejected (share 0.10–0.18, predicted ~0.9); exploratory: runs address memory by key length or by last digit, and length-only addressing goes with the stalls and the 2-digit dip | traj1 (still to run): which feature does each twin commit to, and when? |
| Session B | — | `iota/attribution.py`, `train.snapshot_every`, `seed_sweep --snapshot-every` | ran ~2026-12, nothing published (expired `GH_TOKEN`); pass 12 never reached HF either | — | pass 12 re-run on its own (above); traj1 to re-run |
| Session A | 2026-11-23 | `3249da9` | pass 11 on 29 runs ✅; rep1 (8 jobs) ✅; sw1 `bias0_s17` ✅ | exact reruns bitwise identical; a 0.001 gate-bias nudge flips the outcome on 4/4 seeds; final sweep 18/25 vs 18/25; recall is flat in position and distance but depends on the key's digits (in-between models ≈ "digit count + last digit" code) | Session B: whose value a wrong answer gives, and watching the key code form |
| Session A (prep) | — | `iota/retrieval.py`, `configs/nudge/bias0/` | prepared | pass 11 (which facts are retrievable) on 29 runs / ~41 checkpoints; `rep1` = bias 0 rerun exactly and nudged by 0.001 on seeds 5, 8, 9, 12; sw1 `bias0_s17` | notebook `PLAN="sessA"` (cells 9b, 9e), ~9 h |
| sw1 (seeds 11–24) | 2026-11-12 | `ccef679` | sweep sessions 2–3 ✅ (27 jobs; `bias0_s17` not started) | seeds 0–24 pooled: on track 17/24 (bias 0) vs 18/25 (bias 2), p = 1.0; early head start for bias 2 at 1.5k only | the init question is answered (no detectable effect); turn to what the stall is |
| sw1 (seeds 5–10) | 2026-10-28 | `87bccab` | sweep session 1 ✅ (12 jobs, 2 at once, 8.4 h) | on track at 9k: bias 0 5/6, bias 2 4/6; seeds 0–10 pooled 9/11 vs 6/11 (interim, not the test) | continue: seeds 11–16 |
| sw1 | — | `scripts/seed_sweep.py` | prepared | seed sweep: bias 0 / bias 2 at lr 1.5e-3, seeds 5–24, stopped at 9k (amended from 6k), two jobs at once | notebook `PLAN="sweep"`, cell 9e, `SWEEP_SEEDS` `5-10` → `11-16` → `17-22` → `23-24` |
| r39, r40 | 2026-10-27 | `c9bfe00` | std_s4 ✅ (+ pass 8, 9, 10) | seed 4, lr 1.5e-3: bias 2 0.99 / 0.95 / 0.81 @32 / 64 / 128 (best GLA yet); bias 0 0.85 @32 (slow: 0.27 at 6k) | 10-pair gap −0.16 (t ≈ −1.1), learned 4/10 vs 8/10 (p ≈ 0.17); the sweep moves to a 9k stop (the 6k proxy missed r40) |
| r39, r40 (prep) | — | `configs/seeds/bias{2,0}_s4` | prepared | standard lr 1.5e-3, seeds 3 / 4: r37 / r39 bias 2, r38 / r40 bias 0 | notebook `PLAN="exp"`, cell 9d, `BATCH` `std_s3` → `std_s4` |
| r35, r36 | 2026-10-20 | `4d49fdb` | lowlr_s4 ✅ (+ pass 8, 9, 10) | seed 4, lr 7.5e-4: bias 2 0.55 @32 (plateau 3k–6k, then a slow rise), bias 0 0.91 | 5-seed same-lr gap −0.17 on the mean; bias 2 learns (≥ 0.70) 2/8, bias 0 7/8 over both lrs; run seeds 3–4 at 1.5e-3 |
| r32, r29, r24 | 2026-10-19 | `36f3d6f` | lowlr_2 ✅ (+ pass 8, 9, 10) | seed 2 at lr 7.5e-4: bias 0 0.22 @32 (stall, plateau stop 13.5k; r12 at 1.5e-3: 0.88), bias 2 0.38 (r13 at 1.5e-3: 0.15); r24 bias 0 at 3e-3 seed 0: 0.91 @32 | the init effect flips sign with the lr on all 3 seeds; neither init is reliable at 7.5e-4; r25 did not replicate; stalled runs have an untimed layer 0 |
| r27 | 2026-10-18 | `1e87232` | lowlr_1 (3 of 3) ✅ (+ pass 8, 9, 10) | bias 2 at lr 7.5e-4, seed 1: 0.77 @32 (r31 bias 0 same lr 0.73; r11 at 1.5e-3 0.52); 0.15 @64 (both inits collapse at 64 on this seed and lr); one forgetting layer, timing-critical (shuffle L0 −0.72) | same-lr gap +0.05 / +0.05 (seeds 0 / 1): the init gap closes at 7.5e-4; replication threshold 0.80 narrowly missed; run lowlr_2 |
| r30–r31 | 2026-10-18 | `1e87232` | lowlr_1 (2 of 3) ✅ (+ pass 8, 9, 10) | bias 0 at lr 7.5e-4: seed 0 0.88 @32 (r09 at 1.5e-3: 0.86; r25 bias 2 at 7.5e-4: 0.93); seed 1 0.73 @32 (r10 0.75) and 0.14 @64 (r10 0.42) | bias 0 is lr-robust at 32 facts, bias 2 is not; same-lr seed 0: bias 2 ahead by 0.05 / 0.09 / 0.11 at 32 / 64 / 128 facts; wait for r27 |
| r30–r32 | — | `configs/lowlr/` | prepared | same-lr control: bias 0 at lr 7.5e-4, seeds 0/1/2 (partners r25, r27, r29) | notebook `PLAN="exp"`, cell 9d, `BATCH` `lowlr_1` (r30, r31, r27) → `lowlr_2` (r32, r29, r24) |
| r25 | 2026-10-15 | `3fc1484` | tuned_s0_b2 ✅ (+ pass 8, 9, 10) | bias 2 at lr 7.5e-4, seed 0: GLA 0.98 / 0.93 / 0.71 / 0.45 at 16 / 32 / 64 / 128 facts; r08 (lr 1.5e-3) 0.36 / 0.14 / 0.08 / 0.05; beats r09, r04 GLA and r04 transformer at every load; layer-0 retention −94, so the pass-8 prediction failed | "longer initial memory hurts" fails at a lower lr on seed 0; need bias 0 at 7.5e-4 and seeds 1–2; the headline figure's crossover is lr-sensitive |
| r24–r29 | — | `configs/tuned/` | prepared | full 15k protocol, each init at its best probe lr: bias 0 at 3e-3 (r24/r26/r28), bias 2 at 7.5e-4 (r25/r27/r29), seeds 0/1/2 | notebook `PLAN="exp"`, cell 9d, `BATCH` `tuned_s0` → `tuned_s1` → `tuned_s2` |
| r18–r19 | 2026-10-15 | `3f12ce3` | lr probe (6k steps, compressed schedule, seed 0) | bias 0: 0.29 / 0.32 / 0.42 at lr 7.5e-4 / 1.5e-3 / 3e-3; bias 2: 0.34 / 0.31 / 0.10 | at low/moderate lr the inits tie in this short schedule; bias 2 stalls at high lr; the init effect is partly an lr interaction |
| r16–r17 | 2026-10-15 | `0df1f56` | layer_s1 ✅ (+ pass 8, 9, 10) | seed 1 @32: all 0.5 0.75, low-first 0.66, high-first 0.30 (below all 0.88, 0.52) | seeds disagree on the upper layers; a slow layer-0 start costs 0.34 / 0.45; layer-0 retention predicts recall (ρ = −0.92, 13 runs) |
| r14–r15 | 2026-10-14 | `04ff3c6` | layer_s0 ✅ (+ pass 8, 9, 10) | seed 0 @32 facts: uniform bias 0 0.86, low-first 0.44, high-first 0.52, uniform bias 2 0.14; both mixed inits land in between | not a first-layer-only effect; costs roughly add; run seed 1 |
| pass 10 | 2026-10-13 | `1adea93` | gate replay on r04–r13 | replay exact everywhere; GLA layer 0 with its forgetting total held fixed but its timing removed: −0.15 to −0.61 at 32 facts (shuffle) in all 6 bias-0/legacy runs; hybrid L1 needs the amount, not the timing | timing of layer-0 forgetting is used; earlier hybrid-L1 'selectivity' claim corrected |
| r18–r23 | — | `configs/layerinit/`, `configs/long/` | prepared | r18/r19 lr probe (bias 0 / 2); r20/r21 30k steps (bias 0 / 2); r22/r23 per-layer init seed 2 | notebook `PLAN="exp"`, cell 9d |
| r12–r13 | 2026-10-11 | `ccb5ac0` | seeds batch 2 ✅ (+ pass 8, 9) | seed 2: GLA bias 0 0.88 @32 vs bias 2 0.15; 3-seed means 0.83 vs 0.27; layer-0 retention separates the inits (bias 0 −145 to −182, bias 2 −52 to −82) | init study complete; write-up |
| r10–r11 | 2026-10-10 | `9150b4e` | seeds batch 1 ✅ (+ pass 8, 9; r09 audit) | seed 1: GLA bias 0 0.75 @32 vs bias 2 0.52 (seed 0: 0.86 vs 0.14); both still improving at the 15k cap; keep-L0 → chance in both | direction holds, size is seed-dependent; run seed 2 |
| r09 | 2026-10-08 | `3e2b254` | A ✅ (+ pass 4) | gate bias 0, zero weight: GLA 0.86 @32 / 0.51 @64 / 0.22 @128 (≈ r04 0.88 / 0.49 / 0.22); hybrid 1.00; control 1.00 | starting bias decides; random weight incidental; r04–r06 init = clean bias-0 init |
| r08 audit | 2026-10-07 | `c3632aa` | pass 8+9 on r08 | GLA built long-memory layers (L1/L2 γ = 1.000) and a forgetting L0, but L0 forgets less (γ 0.5–0.8) and keeps filler over facts; keep-L0 → chance in GLA and hybrid; gate biases stay within ~0.2 of init in every run | the init bias sets each layer's baseline timescale; r09 next |
| r08 | 2026-10-07 | `aa84c56` | A ✅ (+ pass 4) | gate bias 2, zero weight: hybrid 1.00 @32 / 0.99 @128 (recovered); GLA 0.14 @32 (worse than r07); control 1.00, GLA 0.97 @8192 | saturation explains the hybrid, not the GLA; pass 8+9 on r08, then r09 (zero W, bias 0) |
| pass 9 | 2026-10-07 | `ac9a40c` | gate clamps on r04–r07 | layer-0 keep clamp → chance in 6/6 legacy models; mean clamp costs GLA 3–25 pts (L0), hybrid 7–28 pts (L1); r07: its small L0 forgetting is worth 15–24 pts | layer 0's forgetting is necessary; propose r08 (unsaturated init) |
| pass 8 | 2026-10-07 | `4101680` | gate stats on r04–r07 | r07: every gate 0.98–1.00, bias 6 → 5.6–5.9; r04–r06: layer 0 forgets within a few tokens (γ 0.12–0.45), some layers forget filler > facts; hybrid's linear layers never hold facts to the question | saturation confirmed (with a correction); clamp intervention next |
| r07 | 2026-10-07 | `d5e5191` | A ✅ (+ pass 4) | intended gate init: GLA recall 0.88 → 0.36 @32, hybrid 1.00 → 0.36 @32; both plateau at assoc ≈ 0.37 by step ~4k; control 1.00; transformer = r04's (reused) | the legacy init is what made recall work; gate diagnostic next |
| audit | 2026-10-06 | `1a8050f` | pass 7 on r04–r06 | answered questions never hurt later recall (any arch); dense *gains* up to 0.07 from them; GLA within ±0.02; hybrid 1.00 throughout | drop the read-is-a-write hypothesis; r07 next |
| audit | 2026-10-05 | `28c0e1e` | passes 5, 6 on r04–r06 | GLA: load costs 0.55, 8× distance costs ≤0.05; dense/hybrid collapse past 1024 at any load; free-running ≈ teacher-forced (max gap 0.038, dense) | headline numbers stand; pass 7 next |
| r06 | 2026-10-05 | `a66cc35`/`5026708` | A ✅ (+ pass 4) → B ✅ | gate passes; 3-seed crossover: GLA > dense ≤32 (all seeds), dense > GLA @128 (all seeds) | final three-seed figure committed (`figures/seeds/`) |
| r05 | 2026-10-04 | `e713514` | A ✅ (+ pass 4) → B ✅ | seed swings up to 0.26 at high load; GLA@64 0.49→0.75 flips the order vs dense; hybrid robust | narrow headline; r06 = seed 2; r05 B for pass 2 |
| r04 | 2026-10-03 | `c1fadb5`/`f6b589e` | A ✅ → B ✅ | gate passes; matched size doesn't help the transformer; crossover at 32–64 bindings; hybrid 1.00 | B: full 4-panel figure; decode: GLA 0.33 MB flat vs dense 640 MB @64k | pass 4: transformer drop is load-driven, not key length | seed replicate / write-up / merge |
| r03 | 2026-10-02 | `e048745` | tune ✅ → A ✅ → B ✅ | conv fixed the transformer (recall 0.18 → 0.83); hybrid 1.00; GLA 0.23; control 1.00 for all | A: gate PASSES; capacity gap linear < dense at 64/128, hybrid ≈ 1.00 everywhere; GLA length-gen perfect B: GLA length-gen 0.94 at 8192 vs attention ~0.01; cost panel uninformative (prefill only) | r04 param-matched; add decode profiling |
| r02 | 2026-10-01 | `d218e42` | tune | control learned by all 3; hybrid recall 1.00, transformer 0.18, GLA 0.07 | pure attention can't learn multi-digit key matching → short conv for all (option 1) → r03 |
| r01 | 2026-09-30 | `7e1b8ef` | A (train + sanity + pass 1, 3) | ❌ gate failed: control at chance for all 3; transformer recall 0.30 in-distribution vs 0.998 GLA / 0.98 hybrid | don't run B; fix the 3 design flaws below, CPU-validate, then r02 |
| r01-smoke | 2026-09-30 | `1453249` | smoke | ✅ whole pipeline ran on a Kaggle T4 in ~90 s; all 8 publishes landed on `kaggle-results` | link works → launch plan A |

How to read a run: open `runs/<id>/SUMMARY.md` on the `kaggle-results` branch. Check the
**sanity gate first** (section 1b). If any model has `state` or `assoc` near 0.01, stop:
the figure is not trustworthy.

## Timeline

**2026-12-10 — Prepared: traj2 (does layer 0 learn when to forget before the model learns digit matching?).**
traj1 located the split in a ~2–3.5k window but saved too coarsely (every 500 steps) to order events, and deleted
its weights. traj2 reruns the same four twin pairs (bias 0 and nudged by 0.001, seeds 5, 8, 9, 12) on the full 15k
schedule stopped at 4k, so the first 4k steps are exactly traj1's.
- **Snapshots every 100 steps over 500–4000** (36 per job): `train.snapshot_from` / `snapshot_to`. Snapshots are
  now taken right after the optimizer step, independent of evals; a test checks that the eval history is unchanged.
- **Per snapshot, on the same 200 prompts at 32 facts:** pass 12 (`<job>_trajectory.csv`, as traj1), and gate
  timing (`iota/gatetraj.py`, `<job>_gates.csv`). Gate timing reports, for every GLA layer, log10 γ over the context
  split by role (SET / key digits / "=" / value digits / filler). Its main number is **η²**: per head, the share
  of the variance of log γ explained by role, averaged over heads. 0 means forgetting ignores the prompt's
  structure; 1 means role sets it. It also reports the gate's std, how much of a value's write survives the context,
  and, for layer 0, recall and the cost of shuffling layer 0's gates in time (pass 10's control, one permutation).
- **The weights are kept** (`--keep-snapshots`, ~3 GB, never published) in the session's saved output under
  `iota/experiments/sweep/traj2/snapshots/`, for follow-up tests without retraining.
- 8 jobs, ~40 min each, 2 at once: ~3 h (notebook cell 9e, `PLAN = "sweep"`).

Readings, fixed before the run (L0 = layer 0; S_last as in pass 12; per pair, learner vs staller as in traj1):
- **Determinism:** each job's held-out evals at 500–4000 equal traj1's to 4 decimals. A mismatch voids the rest.
- **Stallers lack layer-0 timing:** at 4k the learner's L0 η² is at least 1.5× the staller's in ≥ 3 of 4 pairs.
- **Timing comes first in learners:** with t½(M) = the first snapshot at which M ≥ M(500) + ½ (M(4000) − M(500)),
  t½(L0 η²) < t½(S_last) in ≥ 3 of 4 learners. A tie, or an L0 η² that does not rise over the window, counts against.
- Reading them: both hold → layer 0 learns input-timed forgetting before digit matching, and stallers never learn
  it (a candidate cause, to be tested by intervention on the kept snapshots). Only the first holds → layer-0 timing
  comes with or after digit matching (a consequence). The first fails → layer-0 timing does not separate the twins
  and the candidate is ruled out.
- Shuffle cost, the other layers and the gate's std are reported without predictions (the shuffle cost is
  mechanically ~0 while recall is near chance).

**2026-12-09 — traj1: stalled runs never learn to match key digits; length-only addressing comes later.** All 8
jobs published (`runs/traj1/`, ~5.7 h with 2 at once). Each is one of rep1's twins (bias 0, and bias nudged by
0.001) on seeds 5, 8, 9, 12, with pass 12 at 32 facts (200 prompts) on a snapshot every 500 steps
(`<job>_trajectory.csv`). Learners: bias 0 on seeds 5 and 8, nudged on 9 and 12; the other twin stalls.

*Pre-registered readings:*
- **Determinism ✓.** All 8 held-out curves equal rep1's at all 18 evals (max difference 0.00000), and the 4 bias-0
  runs equal sw1's too. Third bitwise reproduction; saving snapshots did not change training.
- **Staller's last-digit selectivity below the learner's at 9k: 4 of 4 ✓** (S_last 0.00 vs 0.14, −0.01 vs 0.32,
  −0.01 vs 0.37, −0.01 vs 0.64 for seeds 5, 8, 9, 12).
- **Staller's S_len ≥ its S_last at 9k: 4 of 4 ✓** (0.49, 0.52, 0.83, 0.82 vs ≈ 0).
- **Timing (report only): no consistent order.** First snapshot where the twins differ by > 0.1:

  | seed | held-out recall | S_last | staller's S_len reaches 0.3 |
  |---:|---:|---:|---:|
  | 5 | 2.5k | 3.5k | 7k |
  | 8 | 2k | 2k | 4.5k |
  | 9 | 3k | 2.5k | 6k |
  | 12 | 2.5k | 3k | 6k |

  Addressing first once, together once, recall first twice. At 500-step resolution the two splits are
  indistinguishable, so this cannot say whether the feature causes the outcome or comes with it.
- **"Learners pass through a coarse stage (2-digit / 1-digit recall < 0.5) before catching up": fails, 1 of 4**
  (only seed 9, 0.43 at 3k). Learners mostly gain on all key lengths together.
- **"Stallers stay at the coarse stage": half.** They END there (2-digit / 1-digit 0.18–0.28 at 9k) but do not
  start there. Their ratio is ~1 until length sorting appears, 2.5–5k after the split.

*What the trajectories show:*
- **Stalled runs never acquire any last-digit selectivity.** S_last stays in [−0.02, +0.03] at all 72 staller
  snapshots, while every learner passes 0.1 by 2–3.5k (peaks 0.18, 0.39, 0.39, 0.67). This matches the end-state
  survey: the clean stalls r08 and r32 have S_last 0.00.
- **Length-only addressing is a late fallback, not an early trap.** Stallers first sit with no key feature at all
  (S_len and S_last ≈ 0) while their twin takes off. Only later (4.5k–7k) do they sort by length, which lifts the
  three non-chance stallers from ~0.05 to 0.18–0.19 held-out recall and creates the 2-digit dip. Seed 5's staller
  sorts by length (0.49) but stays near chance (0.04). The pass-12 reading "stalls are length-only addressing"
  describes where stallers end up, not why they stall.
- **Learners take different routes.** Seed 8: last digit only (S_len ≈ 0 throughout, like the transformer).
  Seeds 9 and 12: last digit first, then length too. Seed 5: length plus first digit, little last digit (0.14).
  Every learner develops some within-length digit feature; no staller does.
- **Wrong answers become wrong facts in both twins.** The other-fact share rises from chance (~0.3) to 0.9–1.0 by
  2.5–3k in learners and in three of the four stallers (seed 5's staller: 0.4–0.5). Copying some fact's value is
  learned either way; what differs is whether the copied fact is chosen by its key's digits.

*Reading.* The lottery is decided in a ~2–3.5k window right after the easy phase: either the run learns to match
the query's digits against the stored keys, or it never does within 9k and later settles on length. Which happens
is chaotic (a 0.001 nudge flips it) but deterministic. Open: what in the network decides it. Candidates: layer 0
learning to reset at fact boundaries (pass 9/10: recall depends on its timing in every trained model), or how the
key digits enter the short convolution. traj1 deleted its snapshots, so answering this needs new runs that keep
fine-grained snapshots over 1k–4k.

**2026-12-09 — Pass 12: wrong answers are wrong facts, and the key-code hypothesis is rejected.** Re-run on its
own (`PLAN = "audit"`, ~10 min) after Session B published nothing: pass 12 was not on HF for any run either, so
Session B never reached it. All 29 runs published (`runs/<id>/pass12_attribution.csv`, SUMMARY section 4j). Note:
r04, r07, r08 and r09 share one transformer checkpoint, so there are 3 distinct transformers.

*Pre-registered readings (2026-11-23), at 32 facts:*
- **In-between models (r11, r17, r29, r35): half holds, and the hypothesis is rejected.** Wrong answers are another
  fact's value 1.00 / 0.99 / 0.97 / 0.96 of the time (chance 0.27–0.28): ≥ 2× chance ✓. The "digit count + last
  digit" lift is 1.80 / 3.34 / 3.07 / 2.25, below the ≥ 5 required in all four ✗. In shares: only 10–18% of
  confusions are with a fact whose key shares digit count and last digit (baseline 6%). Under the hard-code
  hypothesis almost all of them would be. Pass 11's 0.54 = 0.54 fit for r35 was a coincidence of the marginals.
- **Stalled models (r08, r13, r32, r33, r38): holds, mostly.** Other fact's value 0.92–1.00 (chance 0.28) ✓;
  digit-count lift 1.62 / 1.05 / 1.60 / 1.23 / 1.28, all > 1 ✓ (r13 barely); "digit count + last digit" lift
  lower than in the in-between models on average (1.68 vs 2.62) ✓, though r13 (1.93) and r38 (2.02) exceed r11
  (1.80).

*What does hold, in every architecture:* a wrong answer is almost never a made-up value. It is another fact's value
92–100% of the time at 32 facts (chance 0.27), in stalled and learned GLAs, transformers and the r07 hybrid alike.
Models fail by retrieving the wrong fact, not by failing to retrieve. (Necessary but not sufficient for an
"addressing" account: a model that copies a random fact's value would also score ~1.0.)

*Exploratory (not pre-registered): which key feature a model addresses memory with.* For each model, the
selectivity of its confusions for a feature is S = (share − baseline) / (1 − baseline): 0 = confused facts are
random, 1 = always share the feature. Two features dominate, and models split on them:

| addressing | models (S_len / S_last at 32 facts) | recall by key length 1 / 2 / 3 digits |
|---|---|---|
| last digit, length-blind | all 3 transformers (−0.19 to −0.15 / 0.60–0.83); r07 GLA and hybrid (−0.04 / 0.61, −0.05 / 0.57); GLA r09 (−0.08 / 0.38), r34 (0.03 / 0.42), r16 (0.10 / 0.37), r14 (0.08 / 0.48) | flat: transformer r04 0.89 / 0.86 / 0.80, r07 0.38 / 0.34 / 0.35, r09 0.85 / 0.86 / 0.86, r34 0.95 / 0.89 / 0.87 (exceptions r14, r16) |
| length, last-digit-blind | stalled r08 (0.82 / −0.01), r32 (0.84 / 0.00); in-between r17 (0.83 / 0.11), r11 (0.53 / 0.04), r15 (0.61 / 0.04), r35 (0.40 / 0.08); learned r05 (0.69 / 0.06) | 2-digit dip: r08 0.40 / 0.08 / 0.21, r32 0.47 / 0.14 / 0.37, r11 0.88 / 0.39 / 0.70, r17 0.48 / 0.17 / 0.62 (exception r05, 0.96 / 0.92 / 0.95) |
| both | r31 (0.79 / 0.51), r36 (0.82 / 0.34), r10 (0.65 / 0.25), most other learners | mild dip or flat |
| neither | stalled r13 (0.06 / 0.08), r33 (0.28 / 0.01) | low everywhere |

- Across all 32 models with ≥ 200 confusions, S_len − S_last correlates with the 2-digit dip (2-digit recall over
  the mean of 1- and 3-digit): Spearman −0.60 (GLA only, n = 28: −0.49). In GLAs, S_last tracks recall weakly
  (Spearman 0.35); S_len does not (−0.02).
- Reading: the key-length profile in pass 11 is a by-product of the addressing feature. A model that sorts keys by
  length but cannot separate keys within a length suffers on the crowded class (90 of 128 keys have 2 digits); a
  model that matches the last digit sees about 13 keys per class at every length, so its recall is flat. The
  transformer addresses by last digit. The two clean stalls on length-only addressing (r08, r32) and the in-between
  runs mostly do too; r13 and r33 barely address at all.
- A one-parameter crowding law (recall = 1 / (1 + ε · same-length competitors)) does NOT fit across 8 / 32 / 64
  facts (it underpredicts r11 at 32 facts by 0.5), so the crowding account is qualitative only.
- Caveats: post hoc, with two features picked from six relations; learned models' shares rest on a few hundred
  confusions (r39: 52, excluded); the transformers are 3 checkpoints.

*Readings added for traj1, fixed before it runs* (in addition to the 2026-11-23 ones). For each seed's twin pair
(one learner, one staller in rep1):
- At 9k the staller's S_last is below the learner's in ≥ 3 of 4 pairs.
- At 9k the staller's S_len ≥ its S_last in ≥ 3 of 4 pairs.
- Report, per pair, the first snapshot where the twins' S_last differ by > 0.1, against the first snapshot where
  their held-out recall differs by > 0.1 (rep1: 1.5k–2k). If addressing diverges first, the feature a run picks
  decides its outcome; if recall diverges first, the feature is a consequence.
If either directional reading fails, the addressing account does not explain the lottery and stays a description of
the end states.

**2026-12-08 — Session B ran, but GitHub was unreachable (expired `GH_TOKEN`); re-publish without retraining.**
Nothing from Session B reached the results branch: its last commit is still sw1's `bias0_s17` (2026-11-23). The
pipeline publishes after every stage, failures included, so silence meant the GitHub push itself failed, and the
cause was confirmed as an expired fine-grained token. Nothing needs re-running:
- Pass 12's `pass12_attribution.csv` was also uploaded to each run's HF repo (`hf_push_results`, HF token).
  `run_all --stage publish --hf-files pass12_attribution.csv` pulls only that file back and publishes it; other
  files on the branch are kept.
- traj1's `pub/` folder is in the Session B version's saved output. `seed_sweep --sweep-id traj1 --republish <dir>`
  publishes it with the sweep summary.
- Notebook `PLAN = "republish"` runs cell 9f (tests: `test_republish_sends_a_saved_sweep_folder`,
  `test_hf_pull_results_can_be_limited_to_named_files`).
- If the saved output were missing, traj1 could be rerun: training is deterministic, so it would reproduce exactly.

**2026-11-23 — Prepared: Session B (does a wrong answer come from a colliding fact? how does the key code form?).**
- **Pass 12** (`iota/attribution.py`; `--passes 12`; SUMMARY section 4j). It decodes each query's two-digit answer:
  the first digit is teacher-forced, the second conditioned on the model's own first digit (one extra forward pass).
  For every wrong answer it records whether the value is another fact's value (chance = distinct other values / 96).
  If so, it records whether that fact's key shares the queried key's digit count, last digit, both, first digit, or
  definition neighbour. Each share is reported as a lift over its baseline, the share of all other facts in that
  relation. It runs at 8 / 32 / 64 facts, 500 prompts each, on all 29 runs with saved checkpoints (notebook cell 9b,
  ~1.5 h). An oracle-model test checks the two-pass decode and that designed collisions are attributed
  (`tests/test_attribution.py`).
- **`traj1`** (cell 9e, ~6 h). It reruns rep1's twins: bias 0 and the 0.001-nudged bias, on seeds 5, 8, 9 and 12,
  one learner and one staller per seed. It saves the weights every 500 steps (`train.snapshot_every`, which is
  read-only on the model; a test checks that the history is unchanged) and runs pass 12 at 32 facts on each snapshot
  (200 prompts). The result is published as `<job>_trajectory.csv` and the snapshots are deleted.

Readings, fixed before the runs:
- **Determinism check:** every traj1 held-out curve must equal its sw1/rep1 twin's to 4 decimals. A mismatch means
  snapshots or code changes altered training, and invalidates the comparison.
- **Pass 12, in-between models** (r11, r17, r29, r35): wrong answers are another fact's value at ≥ 2× the chance
  rate, and the "digit count + last digit" lift is ≥ 5. Under the code hypothesis almost every confusion is such a
  collision, and the baseline share is only ≈ 0.06 at 32 facts, so the lift would be ~15. If wrong answers are other
  facts' values only at about chance, models are not confusing facts and the collision account is rejected.
- **Pass 12, stalled models** (r08, r13, r32, r33, r38): wrong answers are other facts' values above chance, the
  digit-count lift is > 1, and the digit-count + last-digit lift is lower than in the in-between models.
- **traj1, learners:** a stage where 1-digit keys are recalled well and 2-digit keys poorly (2-digit / 1-digit
  recall < 0.5 at some snapshot) comes before 2-digit recall catches up. Stallers stay at that coarse stage.
  Report the first snapshot where each twin pair's 2-digit-key recall differs by > 0.1, against the held-out split
  at 1.5k–2k.

**2026-11-23 — Session A results: deterministic chaos, and recall limited by key encoding.** All three parts
published: pass 11 on 29 runs (41 models), `rep1` (8 jobs), and sw1's `bias0_s17`.

*Reproducibility (`rep1`; bias 0, lr 1.5e-3, 9k steps). Held-out recall at 1.5k / 3k / 6k / 9k:*

| seed | sw1 original | exact rerun | gate bias 0 → 0.001 |
|---:|---|---|---|
| 5 | 0.01 / 0.33 / 0.58 / **0.83** | identical (all 18 evals) | 0.01 / 0.02 / 0.03 / **0.04** (stall) |
| 8 | 0.10 / 0.31 / 0.71 / **0.87** | identical | 0.03 / 0.11 / 0.17 / **0.19** (stall) |
| 9 | 0.03 / 0.10 / 0.16 / **0.19** (stall) | identical | 0.08 / 0.22 / 0.75 / **0.91** |
| 12 | 0.01 / 0.02 / 0.14 / **0.18** (stall) | identical | 0.03 / 0.24 / 0.58 / **0.86** |

- **Exact reruns are bitwise reproducible.** All 18 evals match to 4 decimals, including two reruns on the other
  GPU. The lottery is not GPU nondeterminism.
- **Pre-registered nudge reading: "a negligible change re-rolls the outcome" (4 flips of 4; ≥ 2 required).** Moving
  one bias of 2.67M parameters by 0.001 turned both learners into stalls and both stalls into learners. The curves
  first differ by > 0.02 at 1.5k–2k steps, at the end of the easy phase. Under independent re-draws at 71/29 all four
  flipping has probability ≈ 0.04, which hints at more than chance, but four seeds cannot tell.
- **`bias0_s17`** is on track (0.55 at 9k). Final primary: **18/25 vs 18/25** (Fisher p = 1.0).

*Pass 11 (`pass11_retrieval.csv` in each run folder).*
- **The pre-registered recency prediction failed.** No model, stalled or learned, recalls recent facts better at
  32 facts. r08 recalls 0.18 / 0.15 / 0.14 / 0.14 for the last fact / last 4 / 4–15 back / ≥ 16 back, and every
  stalled model is flat like this. Adding filler (8 facts at 256 vs 640 tokens) changes nothing in any model
  (e.g. r38 0.71 / 0.70). The limit is neither a buffer of recent facts nor decay with distance.
- **The pre-registered "learned models are flat" prediction held**, for all architectures, at 8 and 32 facts.
- **Recall depends on the key's digits.** By key length (1-digit 0–9 / 2-digit 10–99 / 3-digit 100–127) at 32 facts:

  | group | 1-digit | 2-digit | 3-digit | overall |
  |---|---:|---:|---:|---:|
  | stalled r08 / r13 / r33 / r32 | 0.42 / 0.32 / 0.37 / 0.44 | 0.09 / 0.14 / 0.17 / 0.15 | 0.21 / 0.13 / 0.13 / 0.36 | 0.14–0.22 |
  | in-between r11 / r35 | 0.86 / 0.89 | 0.40 / 0.41 | 0.72 / 0.87 | 0.50 / 0.54 |
  | learned r09 / r37 / r39 | 0.83 / 0.96 / 0.98 | 0.86 / 0.96 / 0.99 | 0.85 / 0.97 / 0.99 | 0.85–0.99 |

- **A zero-parameter collision model fits this.** Suppose a model identifies each key only by a code, and a query
  succeeds when no other fact in the prompt shares the queried key's code. The expected recall at 32 facts follows
  from the key distribution alone:
  - code = **digit count + last digit**: 1.00 / 0.41 / 0.79, 0.54 overall. That matches the in-between models: r35
    0.89 / 0.41 / 0.87, 0.54; r11 0.86 / 0.40 / 0.72, 0.50.
  - code = **digit count only**: 0.38 / 0.04 / 0.14, 0.09. That has the shape of the stalled models (r08
    0.42 / 0.09 / 0.21, 0.14).
  - the **full key** (no collisions) corresponds to the learned models.

  Within a digit-length group, per-key recall is near binomial in the stalled models (overdispersion ≈ 1 among
  2-digit keys), so no special keys beyond the code. A code with C classes also explains the k/N law: recall falls
  like ~1/N once collisions dominate.
- **Working hypothesis (new).** A GLA learns recall in stages of key resolution: digit count, then the last digit,
  then the full key. A stall is a model stuck at a coarse key code, and which stage a run reaches by the end of the
  easy phase is chaotic. It fits the earlier findings:
  - layer 0 must forget at the right times: it would compose the key from its digit tokens, resetting at each
    definition;
  - the easy phase uses 2 facts, where a coarse code almost never collides, so nothing pushes a run to resolve the
    full key until the load ramps up.
- r07 (bias 6, saturated) is different: its per-key recall is homogeneous (overdispersion 0.91) at 0.36. That is a
  separate failure, consistent with a layer 0 that cannot reset.
- **Side observation (all architectures):** above 32 facts the ~8 most recently written facts are recalled
  0.07–0.13 worse than older ones. At 64 facts (inside the training lengths) it is GLA 0.43 vs 0.51 (r04), dense
  0.52 vs 0.63, hybrid 0.87 vs 1.00 (r05). Since dense models show it too, it is a property of the task layout
  (the last facts sit next to the query block), not of linear attention. Unexplained for now.

**Session B (proposed, not built):**
1. **Pass 12, whose value does a wrong answer give?** Evaluation only. At each error, is the predicted value another
   fact's value, and does that fact's key share the queried key's digit count / last digit? The collision model
   predicts colliding facts' values far above chance in the in-between models, and same-length facts' values in the
   stalled ones. This tests the hypothesis directly instead of fitting aggregate recall.
2. **Watching the code form.** Retrain the four rep1 pairs (identical but for 0.001; one of each pair learns) with
   checkpoints every 500 steps, and run pass 12 on each. When do the twins' key codes diverge, and does the learner
   pass through digit count → last digit → full key?
3. **Causal test of the easy phase.** If 2-fact training rewards coarse codes, raising the easy phase's minimum load
   (e.g. 8 facts) should cut the stall rate below sw1's 28%. A sweep cell of ~16 seeds (~11 h).

**2026-11-21 — Prepared: Session A (pass 11, and the lottery's reproducibility).** Steps 1 and 2 of the plan below.

*Pass 11, "which facts can a model retrieve?"* (`iota/retrieval.py`; `--passes 11`; a SUMMARY section 4i). It uses
pass 1's prompt layout. Each query is binned by how many facts were written after the queried one, by key, by value
and by its rank among the queries. Cells: 8 / 32 / 64 / 128 facts at the 256-token floor, plus 8 facts at 640 tokens,
which adds filler only and stays inside the training lengths. 500 prompts per cell, on all 29 runs with a saved
checkpoint (r04–r17, r24, r25, r27, r29–r40): about 41 models, dense and hybrid included. Notebook cell 9b,
~1.5 h. Tests are in `tests/test_retrieval.py`.

*Reproducibility sweep `rep1`*: bias 0 at lr 1.5e-3, stopped at 9k, on two seeds that learned in sw1 (5: 0.83,
8: 0.87) and two that stalled (9: 0.19, 12: 0.18), each run twice:
- `bias0`: an exact rerun (same config and seed);
- `nudge`: the gate bias moved from 0 to 0.001 (`configs/nudge/bias0/`; γ₀ 0.5 → 0.50025; test
  `test_nudged_config_moves_only_the_gate_bias_by_a_thousandth`).

That is 8 jobs (~5.7 h). The same cell adds sw1's missing `bias0_s17` (~1.4 h). Notebook `PLAN = "sessA"` runs cell
9b, then 9e.

Readings, fixed before the runs:
- **Exact reruns.** "Bitwise reproducible" if every held-out eval matches sw1 to 4 decimals. "Outcome reproducible"
  if the on-track status (≥ 0.40 at 9k) matches on all 4 seeds. Any flip means identical settings can land on either
  side of the lottery.
- **Nudged runs.** If the outcome is re-drawn independently at sw1's rates (71% on track), the expected number of
  flips among the 4 seeds is 2 × 0.29 + 2 × 0.71 = 2.0. If a 0.001 change cannot move the outcome, it is 0. Read
  ≥ 2 flips as "a negligible change re-rolls the outcome", 0 as "robust at this size of change", and 1 as
  inconclusive. Also report when the nudged and original curves first differ by > 0.02 held-out recall.
- **Pass 11, prediction for stalled models** (recall at 32 facts < 0.40: r07, r08, r13, r17, r29, r32, r33, r38):
  a recency buffer. At 32 facts, recall on the last 4 facts ≥ 0.6 and on facts ≥ 16 back ≤ 0.1. If stalled models
  instead recall a fixed set of keys at any position, per-key recall is bimodal (many keys ≥ 0.8 and ≤ 0.2).
- **Pass 11, prediction for learned models:** a flatter profile (≥ 16 back within 0.2 of the last 4). Whether the
  640-token cell lowers recall (token distance) or not (fact count) is reported without a prediction.

**2026-11-21 — Seed sweep `sw1` complete (39 of 40 jobs): the pre-registered test finds no init effect.** Seeds 11–24
ran 2026-11-11/12 in two sessions (~85 min per job, two at once; cells alternated between GPUs). `bias0_s17` never
started: the 10.5 h budget stopped it, and seed 17 was not in the last session's range. All 39 jobs reached 9k.

Pre-registered analysis (2026-10-26, amended 2026-10-27), lr 1.5e-3, zero gate weight, seeds 0–24 (0–4 from the full
runs at step 9000, 5–24 from the sweep):
- **Primary, on track (held-out recall ≥ 0.40 at 9k):** bias 0 **17/24 (71%)**, bias 2 **18/25 (72%)**. Fisher exact
  p = 1.0; difference +0.01, approx. 95% CI −0.24 to +0.26. By the pre-registered rule: **no detectable effect at
  n ≈ 25**. Differences larger than about 25 points either way are unlikely.
- **Secondary 1, ceiling:** among on-track runs, held-out recall at 9k has median 0.72 (bias 0, n = 17) vs 0.79
  (bias 2, n = 18); Mann–Whitney p = 0.73. No difference. A 9k stop cannot test the full runs' 64-fact ceiling.
- **Secondary 2, early start:** at 1.5k steps bias 2 is ahead (median 0.075 vs 0.031; AUC 0.77; Mann–Whitney
  p = 0.001), as predicted. It is gone by 3k (AUC 0.52, p = 0.82) and by 6k (AUC 0.52).
- **Time to escape** (first eval ≥ 0.40, on-track runs): median 5.0k (bias 0) vs 5.5k (bias 2). Same.

Beyond the pre-registration:
- **Outcomes are bimodal.** No run in the 49 lands between 0.34 and 0.47 at 9k: 12 sit at 0.11–0.34, and 37 at
  0.47–0.96.
- **On the same seed the two inits fail independently.** Of 24 seed pairs, 12 had both on track, 2 had both fail,
  5 had only bias 0 on track and 5 had only bias 2. With failure rates of ~29%, independence predicts 2.0 seeds where
  both fail. A seed fixes the training stream and every non-gate weight. Changing only the gate bias leaves
  "does this run learn?" as unpredictable as a new seed. So the outcome is not about hard data or a bad
  weight draw; it looks like sensitivity to small perturbations.
- **The original three-seed result was a rare draw.** With equal on-track rates of ~0.71, a 3/3 vs 0/3 split (either
  way) has probability ≈ 0.017. Seeds 0–2 produced exactly that.
- **No GPU effect** (sessions 2–3 alternated the cells between GPUs).

**What this means for the paper.** The init contrast was a null all along. The phenomenon is the lottery itself:
about 29% of runs stall at this protocol, whatever the init, and a tiny change (the gate bias) re-rolls the outcome
on the same seed. The capacity pattern (2026-11-11, chat): each trained model retrieves a roughly fixed number of facts
k, with recall ≈ k/N, and k falls into regimes (stalled ≈ 4–8; learned ≈ 25–45; best runs 56–104). That suggests what
to study next.

**Plan (proposed 2026-11-21, not yet built):**
1. **Pass 11, "which facts can a model retrieve?"** Evaluation only, on the ~37 saved full-run checkpoints. Split recall
   by the fact's position (how many facts were written after it), by key identity and by token distance. Does a stalled
   model keep the last ~5 facts (a recency buffer), or a fixed subset of keys? Is the learned regime's k ≈ 30
   recency or interference?
2. **Reproducibility of the lottery.** Rerun a few sweep jobs exactly (same config and seed), twice each. Does the
   same run learn again? If identical reruns flip, the outcome is set by floating-point nondeterminism, and per-seed
   comparisons (ours, and many in the literature) carry no information beyond the rate. Plus the missing `bias0_s17`.
3. **Watching an escape.** Re-run 2–3 late-escaping seeds and save a checkpoint at every eval. Run the capacity (k),
   pass 11 and gate passes on each, to see whether k jumps 5 → 30 abruptly and what changes in layer 0 just before.
   The sweep worker would evaluate checkpoints itself and publish only CSVs, so no weights are needed.
4. **Causal transplants** (after 1–3): swap layer 0 or the upper layers between a stalled and a learned model, then
   continue training, to locate the bottleneck.

**2026-10-28 — Seed sweep `sw1`, session 1 (seeds 5–10): interim only, no decision.** 12 jobs, two at once on the
two T4s, ~84 min each, 8.4 h in all; none failed. The pre-registered test is at n = 25 per init (seeds 0–24); these
are interim numbers and do not change the plan. Held-out recall (assoc) per job, at 1.5k / 3k / 6k / 9k steps:

| seed | bias 0 | bias 2 |
|---:|---|---|
| 5 | 0.01 / 0.33 / 0.58 / **0.83** | 0.07 / 0.10 / 0.18 / **0.52** |
| 6 | 0.10 / 0.24 / 0.44 / **0.57** | 0.03 / 0.17 / 0.33 / **0.62** |
| 7 | 0.03 / 0.18 / 0.63 / **0.84** | 0.07 / 0.12 / 0.19 / **0.53** |
| 8 | 0.10 / 0.31 / 0.71 / **0.87** | 0.03 / 0.10 / 0.12 / 0.13 (stall) |
| 9 | 0.03 / 0.10 / 0.16 / 0.19 (stall) | 0.08 / 0.11 / 0.18 / 0.22 (stall) |
| 10 | 0.03 / 0.16 / 0.44 / **0.71** | 0.11 / 0.35 / 0.81 / **0.96** |

- **On track (≥ 0.40 at 9k), this session:** bias 0 5/6, bias 2 4/6. Pooled with seeds 0–4 from the full runs:
  9/11 vs 6/11 (Fisher p = 0.36). 14 seeds per init remain.
- **Bias 2's typical path is a long plateau, then a late escape.** Seeds 5, 6 and 7 sat at 0.10–0.19 until 6k and
  crossed 0.40 at 7k–8k. Seeds 8 and 9 had not escaped by 9k, and seed 10 never plateaued. The first step at ≥ 0.40
  (seeds 0–10, standard lr): bias 0 4.0k–7.5k (9 runs; 2 never by 9k), bias 2 3.5k–8k (6 runs; 5 never). Not a
  pre-registered measure; worth reporting as time-to-escape.
- **Secondary 1 (ceiling), interim:** among on-track runs, held-out recall at 9k is the same for both (medians 0.72
  and 0.72; Mann–Whitney p = 0.86). At 9k, though, the late-escaping bias-2 runs have only just crossed the line, so
  this mixes speed with ceiling. The full runs' higher bias-2 ceiling at 64 facts (2026-10-27) is not tested by a 9k
  stop.
- **Secondary 2 (early start), interim: weaker than the full runs suggested.** In the sweep, two bias-0 runs started
  fast (seeds 6 and 8: 0.10 at 1.5k) and two bias-2 runs slowly (seeds 6 and 8: 0.03). The sweep-only rank AUC is 0.61.
  Pooled over seeds 0–10 at the standard lr it is 0.79 (Mann–Whitney p = 0.03; the full runs alone gave 0.99). The
  direction holds, but "every bias-2 run starts faster" does not.
- **Design note:** in session 1 every bias-0 job ran on GPU 0 and every bias-2 job on GPU 1. Both are identical T4s,
  so no systematic effect is expected. From session 2 the cell order flips on odd seeds, so the cells alternate
  between GPUs.

**2026-10-27 — Seed 4 at the standard lr (r39 bias 2, r40 bias 0), and an amendment to the sweep before it runs.**
Sanity gate passes for both. Per-query recall (pass 1, seed 4, lr 1.5e-3):

| facts | r39 bias 2 | r40 bias 0 |
|---:|---:|---:|
| 16 | 0.999 | 0.961 |
| 32 | **0.993** | 0.849 |
| 64 | **0.946** | 0.491 |
| 128 | **0.815** | 0.214 |

Held-out recall (1.5k / 3k / 6k / 9k / 12k / 15k): r39 0.14 / 0.33 / 0.82 / 0.96 / 0.98 / 0.99; r40 0.05 / 0.17 / 0.27 /
0.58 / 0.77 / 0.80. r40's control drops to 0.63 at 8192 tokens; r39's is 1.00.

- **r39 is the best GLA we have trained, by a wide margin at high load.** At 128 facts it scores 0.815, against a best
  of 0.46 before (r05, r25); the dense transformer's three-seed mean at 128 facts is 0.39. One seed, and the
  transformer's lr was never re-checked, so this is not a fair cross-architecture claim.
- **Pre-registered (2026-10-20), seeds 3–4 at the standard lr:**
  - "Holds at 5 seeds" (bias 0 ahead by > 0.05 on both new seeds): **no**. Gaps (bias 2 − bias 0) are +0.73 and +0.14.
  - Reliability at the standard lr, out of 5: learned bias 0 4/5, bias 2 2/5; stalled bias 0 1/5 (r38), bias 2 2/5
    (r08, r13).
  - Early start: r39 0.143 and r40 0.051 at 1.5k, as predicted.
- **All 10 paired seed–lr comparisons (bias 2 − bias 0 at 32 facts):**
  - lr 1.5e-3: −0.72 / −0.24 / −0.73 / +0.73 / +0.14
  - lr 7.5e-4: +0.05 / +0.05 / +0.16 / −0.72 / −0.37
  - Mean −0.16, sd 0.48 (t ≈ −1.1). Learned 4/10 vs 8/10 (Fisher p ≈ 0.17); stalled 4/10 vs 2/10.
- **Exploratory, not pre-registered: bias 2 has a higher ceiling.** Learned bias-2 runs at 64 / 128 facts: r39 0.95 /
  0.81, r37 0.80 / 0.44, r25 0.71 / 0.45, r27 0.15 / 0.07. Learned bias-0 runs: 0.14–0.64 / 0.06–0.36 (9 runs); legacy
  0.49–0.75. Three of the 4 bias-2 learners beat every bias-0 run at 64 facts. If it holds, the picture is "longer
  initial memory: a faster start, more stalls, and a higher ceiling when it learns". The sweep's secondary test
  below checks this.
- **Correction: the early-start split was not exact.** At 1.5k steps the bias-2 values are 0.057–0.143 (10 runs) and
  the bias-0 values 0.009–0.065 (11 runs). Bias 2 is higher in 109 of 110 run pairs (rank AUC 0.99). The exception is
  r13 (0.057) vs r30 (0.065). The earlier "every bias-2 run ≥ 0.06, every bias-0 run ≤ 0.06" came from values rounded
  to two decimals.

**Amendment to the sweep's pre-registration (2026-10-26), made before any sweep job ran.** r40, a full run outside
the sweep, is the reason. It was at 0.266 at 6k, below the 0.30 line, yet learned (0.85 at 15k): the second slow starter
the 6k proxy misjudges, after r27. Bias 0 starts slower by design, so a 6k proxy would undercount bias 0's successes.
Over the 24 full runs, held-out recall ≥ 0.40 at **9k** matches the 15k outcome in 23 of 24, and 10 of 10 at the
standard lr. The miss is r35, an in-between run (0.40 at 9k, 0.55 at 15k). At the standard lr, failures reach at most
0.345 at 9k and learners at least 0.47. New design (it replaces the 2026-10-26 one):
- Jobs stop at **9k** (≈ 100 min each, ≈ 33 GPU-hours for all 40). The seeds and cells are unchanged: bias 0 and
  bias 2, lr 1.5e-3, seeds 5–24. Seeds 0–4 come from the full runs at step 9000: bias 0 on track 4/5 (r09 0.72,
  r10 0.47, r12 0.72, r40 0.58; r38 0.16), bias 2 2/5 (r37 0.82, r39 0.96; r08 0.19, r11 0.345, r13 0.11).
- **Primary:** the share on track (held-out recall ≥ 0.40 at 9k), bias 0 vs bias 2, n = 25 each, two-sided Fisher
  exact. The decision rule is unchanged.
- **Secondary 1 (ceiling):** among on-track runs, held-out recall at 9k, bias 2 vs bias 0, two-sided Mann–Whitney.
  The prediction from the exploratory note is bias 2 higher.
- **Secondary 2 (early start):** held-out recall at 1.5k, bias 2 vs bias 0, as a rank comparison (Mann–Whitney /
  AUC). This replaces the fixed 0.06 split. The prediction is bias 2 higher.

**2026-10-26 — Built: the seed sweep (option b) and its pre-registered analysis.** It answers the question 9 pairs
could not: does the gate init change the chance of learning recall? New pieces:
- **`train.stop_at`** ends a run early without changing its schedule. The lr cosine, curriculum ramp and eval points
  still follow `max_steps`, so a job stopped at 6k is exactly the first 6k steps of the full run (tested: a stopped
  run's evals equal the full run's).
- **`scripts/seed_sweep.py`** runs the jobs.
  - One coordinator launches workers, each with its own results folder, `CUDA_VISIBLE_DEVICES` and CPU-thread share.
    It is the only process that publishes, once after each job, so pushes cannot race.
  - Output goes to `runs/<sweep-id>/` on kaggle-results: per job `<job>_history.json`, `<job>_meta.json` and
    `logs/<job>.log`, plus `SUMMARY.md` and `sweep.csv`, rebuilt from every job there, earlier sessions included.
  - Re-running skips published jobs; `--budget-h` stops starting jobs that would not finish. Weights are not kept.
  - Missing GPUs are refused loudly rather than silently falling back to CPU.
  - Tests in `tests/test_seed_sweep.py`: two CPU workers at once, publishing to a local bare repo, then a resume
    that skips both jobs.
- **Notebook cell 9e** with `PLAN = "sweep"`; it needs the GPU T4 x2 accelerator.

**Validating the 6k proxy.** Held-out recall ≥ 0.30 at 6k steps against recall ≥ 0.70 at 32 facts after 15k agrees
in 21 of 22 full GLA runs. The miss is r27 (0.18 at 6k, 0.77 final, a late escape), and r31 sits on the line (0.301).
At 0.25 it is 20/22 and at 0.35 19/22. So the sweep measures "on track by 6k steps", slightly stricter than
"learned by 15k".

**Pre-registered design and analysis (fixed before any sweep job runs):**
- Sweep `sw1`: bias 0 (`configs/zerow0`) and bias 2 (`configs/bias2`), zero gate weight, lr 1.5e-3, stopped at 6k,
  seeds 5–24 (20 per init). Seeds 0–4 come from the full runs at the same protocol: r09/r08, r10/r11, r12/r13,
  r38/r37 and r40/r39, using their held-out recall at step 6000. That makes n = 25 per init. All 40 sweep jobs are
  run; interim summaries do not stop it.
- **Primary:** the share of runs on track (held-out recall ≥ 0.30 at 6k), bias 0 vs bias 2, compared with a
  two-sided Fisher exact test. p < 0.05 means the init changes the chance of learning recall at this lr. Otherwise
  report "no detectable effect at n = 25" with both shares. With 25 per init, a difference of about 0.4 (for example
  0.75 vs 0.35) is detectable with roughly 80% power, so a null result does not rule out a moderate effect.
- **Secondary (early start):** held-out recall at 1.5k steps. Prediction: every bias-2 run ≥ 0.06 and every bias-0
  run ≤ 0.06 (so far 9/9 and 10/10). Report both counts.
- Current shares on track at 6k, standard lr, seeds 0–3: bias 0 3/4 (r38 is the miss), bias 2 1/4 (r37 is the hit).

**2026-10-26 — Seed 3 at the standard lr (r37 bias 2, r38 bias 0): the result reverses; the init effect on final
recall is not established.** Sanity gate passes for both. Per-query recall (pass 1, seed 3, lr 1.5e-3):

| facts | r37 bias 2 | r38 bias 0 | (same seed, lr 7.5e-4: r33 bias 2 / r34 bias 0) |
|---:|---:|---:|---|
| 8 | 0.996 | 0.704 | 0.51 / 0.99 |
| 16 | 0.989 | 0.466 | 0.37 / 0.97 |
| 32 | **0.955** | **0.225** | 0.17 / 0.90 |
| 64 | **0.802** | 0.108 | 0.05 / 0.59 |
| 128 | 0.441 | 0.057 | 0.03 / 0.27 |

Held-out recall (1.5k / 3k / 4.5k / 6k / 9k / 12k / 15k): r37 0.08 / 0.25 / 0.36 / 0.59 / 0.82 / 0.90 / 0.93 (best
checkpoint 15k, still rising); r38 0.01 / 0.01 / 0.01 / 0.02 / 0.16 / 0.25 / 0.27.

- **Pre-registered (2026-10-20) "the standard-lr result holds at 5 seeds": no.** Seed 3 favours bias 2 by 0.73. r37
  is the best GLA we have trained at 32 and 64 facts (0.955 / 0.802; legacy r04–r06 best 0.971 / 0.754).
- **Seed 3 is the mirror image of seeds 0 and 2.** On seed 3, bias 2 learns at 1.5e-3 and stalls at 7.5e-4, and bias
  0 does the opposite. Per cell, out of all seeds: bias 0 learns 3/4 (1.5e-3) and 4/5 (7.5e-4); bias 2 learns 1/4 and
  2/5. Changing the lr or the init can flip a run from learning to stalling on the same seed.
- **All 9 paired seed–lr comparisons (bias 2 − bias 0 at 32 facts):**
  - lr 1.5e-3: −0.72 / −0.24 / −0.73 / **+0.73**
  - lr 7.5e-4: +0.05 / +0.05 / +0.16 / −0.72 / −0.37
  - Mean −0.20, sd 0.50 (t ≈ −1.2). Learned (≥ 0.70) 3 of 9 for bias 2 vs 7 of 9 for bias 0 (Fisher p ≈ 0.15).
    Stalled (< 0.40) 4 of 9 vs 2 of 9.
  - The direction still favours bias 0, but at this sample size it is not distinguishable from seed noise.
- **Correction to the "gate-init study complete" claims (2026-10-08 / 10-11, status block).** "Bias 0 beats bias 2 at
  every load on every seed" held on seeds 0–2 only. The headline appendix claim "longer initial memory hurts recall
  learning" is **not supported** at this sample size. The private draft's central claim needs revising.
- **What is robust (all 19 runs):**
  1. **Bias 2 always starts faster.** At 1.5k steps all 9 bias-2 runs are at ≥ 0.06 held-out recall; all 10 bias-0
     runs are at ≤ 0.06 (r37 0.08, r38 0.01, as predicted).
  2. **Outcomes are bimodal for both inits:** learn (≥ 0.70) or stall (≤ 0.38), with few in between (r11 0.52,
     r35 0.55).
  3. **The two inits stall differently.** Bias-2 runs reach about 0.1 quickly and plateau there (r08, r13, r33).
     Stalled bias-0 runs stay near chance for longer before a low plateau (r38 0.01 until 6k, then 0.25; r32 a plateau
     at 0.25).
  4. **Layer 0's forgetting is necessary in every trained model** (keep-L0 → chance), and in learned models its
     timing matters (pass 10).
- **Side note: r38's control collapses past 2048 tokens** (0.968 at 2048, 0.112 at 4096, 0.023 at 8192). It is the
  first GLA with a dead control at 4096; it is in-distribution clean (sanity gate passes).

**Decision (proposed):** finish `std_s4` (r39, r40) so the pre-registered 5-seed count is complete; stopping after
an unfavourable seed would be optional stopping. Then choose:
- **(a)** Write up what is robust: the faster start, bimodal learn-or-stall outcomes and the layer-0 mechanism, with
  the init effect on final recall reported as unresolved (direction favours bias 0, p ≈ 0.15).
- **(b)** Resolve the success rates with many more seeds, made cheap first. Kaggle gives two T4s and the code uses
  one, so running two seeds at once halves the cost per run. A held-out recall ≥ 0.30 at 6k steps has so far
  predicted learning in every run but r27, so a truncated run (the same 15k schedule, stopped at 6k) costs ~40% of a
  full run.

**2026-10-20 — Prepared: seeds 3 and 4 at the standard lr 1.5e-3 (r37–r40; appendix A.2).** These take the
standard-protocol contrast from 3 to 5 seeds. Configs are in `configs/seeds/bias2_s{3,4}/` (r37, r39) and
`configs/seeds/bias0_s{3,4}/` (r38, r40); each differs from r08 / r09 only in `train.seed` (test
`test_seed_replicate_folders_are_gla_only_and_differ_only_in_seed`). Notebook cell 9d, one seed pair per session
(~5.7 h each): `std_s3` = r37 + r38, then `std_s4` = r39 + r40.

Readings, fixed before the runs. The measure is per-query recall at 32 facts (pass 1).
- **The standard-lr result holds at 5 seeds** if bias 0 − bias 2 > 0.05 on both new seeds (5 of 5).
- **It is weakened** if either seed is a tie (within 0.05) or favours bias 2. Report the paired gaps.
- **Reliability counts,** reported out of 5 per init at this lr and out of 10 over both lrs: learned (≥ 0.70) and
  stalled (< 0.40).
- **The early-start pattern predicts:** both bias-2 runs ≥ 0.06 and both bias-0 runs ≤ 0.06 held-out recall at 1.5k
  steps.

**2026-10-20 — Seed 4 at lr 7.5e-4 (r35 bias 2, r36 bias 0): 5 seeds at 7.5e-4, and the earlier "flip" was a
3-seed artifact.** Sanity gate passes for both; control ≥ 0.999 at every length. r35 at 8 / 16 / 32 / 64 / 128 facts:
0.91 / 0.79 / 0.55 / 0.13 / 0.06. r36: 0.99 / 0.97 / 0.91 / 0.64 / 0.36. Held-out recall (1.5k / 3k / 6k / 9k / 12k /
15k): r35 0.07 / 0.14 / 0.17 / 0.40 / 0.52 / 0.55 (a plateau from 3k to 6k, then a slow rise, like r27); r36 0.03 /
0.19 / 0.37 / 0.78 / 0.86 / 0.89.

Recall at 32 facts, all gate-init runs with a zero gate weight:

| lr | init | s0 | s1 | s2 | s3 | s4 | mean | learned (≥ 0.70) | stalled (< 0.40) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5e-3 | bias 0 | 0.858 | 0.752 | 0.883 | | | 0.831 | 3/3 | 0/3 |
| 1.5e-3 | bias 2 | 0.143 | 0.515 | 0.149 | | | 0.269 | 0/3 | 2/3 |
| 7.5e-4 | bias 0 | 0.879 | 0.727 | 0.216 | 0.897 | 0.914 | 0.727 | 4/5 | 1/5 |
| 7.5e-4 | bias 2 | 0.929 | 0.773 | 0.380 | 0.174 | 0.549 | 0.561 | 2/5 | 2/5 |

Paired gap (bias 2 − bias 0): at 1.5e-3, −0.72 / −0.24 / −0.73; at 7.5e-4, +0.05 / +0.05 / +0.16 / −0.72 / −0.37.

- **Pre-registered (2026-10-19):**
  - "Flip holds" (bias 2 ahead on both seeds 3 and 4): **no**. Seed 4 favours bias 0 by 0.37.
  - Stall counts at 7.5e-4 out of 5: bias 2 2/5, bias 0 1/5. Learned: 2/5 vs 4/5.
- **Correction to the 2026-10-19 entries and status note.** "The init effect flips sign with the lr, on every seed"
  rested on seeds 0–2. At 5 seeds the 7.5e-4 gap has no consistent sign, and bias 0 leads on the mean (0.73 vs 0.56).
  The lower lr narrows the gap (mean −0.17 vs −0.56 at 1.5e-3) but does not reverse it.
- **The result that survives:** longer initial memory makes recall learning less reliable at both lrs tested.
  Over 8 seed–lr runs per init, bias 2 learned in 2 and stalled in 4; bias 0 learned in 7 and stalled in 1. The mean
  paired gap over all 8 pairs is −0.31. This is suggestive, not conclusive: with 8 pairs the gap varies too much, and
  it has the 1.5e-3 seeds counted alongside the 7.5e-4 ones. Seeds 3–4 at 1.5e-3 add the cleanest evidence.
- **Bias 2 always starts faster, then usually plateaus.** At 1.5k steps all 8 bias-2 runs are at ≥ 0.06 held-out
  recall; all 9 bias-0 runs are at ≤ 0.06 (r30 is the tie at 0.06). Seven of 8 bias-2 runs then sit at 0.10–0.17 for
  thousands of steps from about 3k; r25 is the exception. Some escape (r27, r35 at 6k–9k; r11 at ~9k), and some never
  do within 15k (r08, r13, r33).
- r35 and r36 fit the earlier mechanism readings. r35 (one forgetting layer, bias-2 style) depends on layer 0's timing:
  shuffle −0.49 at 32 facts. r36 (bias-0 style) forgets in layers 0–2, and pinning layer 1 to "keep" costs 0.86.

**2026-10-19 — Seed 3 at lr 7.5e-4 (r33 bias 2, r34 bias 0): the sign flip does not hold.** Sanity gate passes for
both; control ≥ 0.98 at every length. Per-query recall at 32 facts (pass 1), lr 7.5e-4:

| seed | bias 2 | bias 0 | gap (bias 2 − bias 0) |
|---:|---:|---:|---:|
| 0 | 0.929 (r25) | 0.879 (r30) | +0.050 |
| 1 | 0.773 (r27) | 0.727 (r31) | +0.046 |
| 2 | 0.380 (r29) | 0.216 (r32) | +0.164 |
| 3 | **0.174 (r33)** | **0.897 (r34)** | **−0.723** |
| mean | 0.564 | 0.680 | −0.116 |

r33 at 8 / 16 / 64 / 128 facts: 0.51 / 0.37 / 0.05 / 0.03. r34: 0.99 / 0.97 / 0.59 / 0.27. Held-out recall
(1.5k / 3k / 6k / 9k / 12k / 15k): r33 0.08 / 0.11 / 0.11 / 0.12 / 0.20 / 0.21, a stall from 3k on; r34 0.02 / 0.19 /
0.34 / 0.69 / 0.84 / 0.86.

- **Pre-registered reading: "the flip does not hold."** On seed 3 bias 0 is ahead by 0.72, far past the 0.05 line.
  The fallback claim set before the runs, "the gap closes at 7.5e-4", does not fit either. At 7.5e-4 the paired gap
  has no consistent sign (+0.05 / +0.05 / +0.16 / −0.72), and bias 0 leads on the mean. What does hold: at 1.5e-3
  bias 0 wins on 3 of 3 seeds; at 7.5e-4 neither init wins consistently, because stalls dominate.
- **Stalls at 7.5e-4 (recall < 0.40):** bias 2, 2 of 4 (r29, r33); bias 0, 1 of 4 (r32). Seed 4 completes the
  pre-registered count out of 5.
- **Bias 2 always starts faster, then usually stalls near 0.1.** Held-out recall at 1.5k steps is 0.06–0.14 in all 7
  bias-2 runs, against 0.01–0.06 in all 8 bias-0 runs and 0.01–0.03 in the 3 legacy runs. By 3k steps most bias-2 runs
  sit at 0.10–0.16 (the exception is r25 at 0.33), and most bias-0 runs have passed them (0.14–0.26; r10 0.02). This
  holds at every lr and seed tested so far: longer initial memory speeds up the first phase, and its runs then tend
  to stall at about the same level.
- **Correction to the 2026-10-19 "a stalled model has an untimed layer 0".** r33's layer 0 makes no distinction
  between roles on average (γ fact 0.733, distractor 0.729, query 0.743), as in r32. But its timing still carries
  part of its small recall: shuffling costs 0.12 of 0.17, and the mean clamp 0.14. So a stalled model's layer 0 does
  not separate facts from filler, but "it has learned no timing" held only for r32.
- r34 is a typical successful bias-0 run: layer-0 retention −156, forgetting distractors faster than facts (γ 0.131 vs
  0.273), and keep-L0 → chance.

**2026-10-19 — Prepared: seeds 3 and 4 at lr 7.5e-4 (r33–r36; appendix A.2).** These add seeds to the cell where the
same-lr gaps are small. Configs:
- bias 2: `configs/tuned/bias2_s{3,4}/` (r33, r35)
- bias 0: `configs/lowlr/bias0_s{3,4}/` (r34, r36)

Each is identical to that cell's seeds 0–2 except `train.seed` (test `test_tuned_lr_configs_change_only_the_lr`).
Notebook cell 9d, one seed pair per session (~5.7 h each): `lowlr_s3` = r33 + r34, then `lowlr_s4` = r35 + r36.

Readings, fixed before the runs. The measure is per-query recall at 32 facts (pass 1); a "stall" is recall < 0.40.
- **The sign flip holds** if bias 2 − bias 0 > 0 on both new seeds. Then bias 2 is ahead on 5 of 5 seeds at 7.5e-4,
  against 0 of 3 at 1.5e-3.
- **The flip does not hold** if either seed has bias 0 ahead by more than 0.05. The claim then weakens to "the gap
  closes at 7.5e-4".
- **Otherwise it is a tie on that seed,** and we report the paired gaps.
- **Stall counts** at 7.5e-4 are 1 of 3 for each init so far (r32, r29). Report them out of 5. No threshold is set:
  5 seeds still cannot separate stall rates of that size.

**2026-10-19 — r32, r29 (seed 2 at lr 7.5e-4) and r24 (bias 0 at lr 3e-3, seed 0): the init effect flips sign with
the lr, and neither init is reliable at the lower lr.** Sanity gate passes for all three; control 1.00. Per-query
recall at 32 facts (pass 1), GLA with a zero gate weight:

| init, lr | seed 0 | seed 1 | seed 2 | mean |
|---|---:|---:|---:|---:|
| bias 0, 3e-3 | 0.914 (r24) | — | — | — |
| bias 0, 1.5e-3 | 0.858 (r09) | 0.752 (r10) | 0.883 (r12) | 0.831 |
| bias 0, 7.5e-4 | 0.879 (r30) | 0.727 (r31) | **0.216 (r32)** | 0.607 |
| bias 2, 1.5e-3 | 0.143 (r08) | 0.515 (r11) | 0.149 (r13) | 0.269 |
| bias 2, 7.5e-4 | 0.929 (r25) | 0.773 (r27) | **0.380 (r29)** | 0.694 |
| *legacy init, 1.5e-3* | *0.882 (r04)* | *0.935 (r05)* | *0.971 (r06)* | *0.929* |

Paired gap at 32 facts (bias 2 minus bias 0, same seed and lr):

| lr | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| 1.5e-3 | −0.715 | −0.237 | −0.734 |
| 7.5e-4 | +0.050 | +0.046 | +0.164 |

Curves (held-out recall at 1.5k / 3k / 4.5k / 6k / 9k / 12k / 13.5k / 15k):
- r32 0.04 / 0.14 / 0.18 / 0.23 / 0.25 / 0.25 / 0.25. A plateau stop at 13.5k; the best checkpoint was at 9.5k, and
  it had been flat since.
- r29 0.14 / 0.16 / 0.26 / 0.27 / 0.30 / 0.37 / 0.40 / 0.41. Slow, still rising at 15k.
- r24 0.02 / 0.14 / 0.22 / 0.35 / 0.75 / 0.86 / 0.89 / 0.89. Slow to start, then the best bias-0 run on seed 0
  (0.914 at 32 facts; 0.597 / 0.306 at 64 / 128).

- **The sign of the init effect flips with the lr, on every seed.** At 1.5e-3 bias 0 is ahead on all 3 seeds
  (0.24–0.73). At 7.5e-4 bias 2 is ahead on all 3 (0.05–0.16). All six paired comparisons agree on direction.
- **Neither init is reliable at 7.5e-4.** Seed 2 stalls for both. r32 (bias 0) sits at 0.25 from 9k steps on; on
  this seed bias 0 at 1.5e-3 reached 0.88. So the lower lr is not a safe default even for bias 0.
- **Failures are stalls, and init and lr shift how often they happen.** Held-out recall plateaus at about 0.1–0.25
  (r08, r13, r32; r19 in the probe; r27 for 3k–6k before it escaped), or rises very slowly (r29, r11). Stalled runs at
  32 facts: bias 2 at 1.5e-3, 2 of 3 (plus r11 at 0.52); bias 0 at 1.5e-3, 0 of 3; bias 0 at 7.5e-4, 1 of 3; bias 2
  at 7.5e-4, 1 of 3 partial (0.38). Bias 2 has no tested lr that is good on every seed. Bias 0 has one (1.5e-3), and
  r24 shows it also trains well at 3e-3 on seed 0, so bias 0 has the wider usable lr range.
- **A stalled model has not learned *when* to forget in layer 0.** In r32, layer 0's gate is the same for fact
  values and distractors (γ 0.385 vs 0.387). Replacing it with its own mean costs 0.000, and shuffling its timing
  costs 0.001 at 32 facts. The stalled bias-2 runs look the same (r08 / r13 shuffle −0.02 / −0.07; r29 −0.07). In
  every run with recall ≥ 0.44, shuffling costs at least 0.14 (r24 −0.69). Part of that gap is mechanical, because a
  model near chance has little to lose. But r32 keeps 0.22 recall and loses nothing.
- **Pre-registered readings:**
  - 2026-10-15 (bias 2 at 7.5e-4 vs bias 0's best on the seed): +0.015 / +0.021 / −0.503. Not "narrows" (seed 2 is
    0.50 below) and not "hurts" (only 1 of 3 seeds) → **in between**.
  - 2026-10-17 (same lr): +0.050 / +0.046 / +0.164. Not within 0.05 on every seed, and not above 0.05 on all three
    → **mixed**, with bias 2 ahead on all three.
  - r25 replicates (≥ 0.80 on seeds 1 and 2): **no** (0.77, 0.38).
  - Lower lr helps bias 0 (2 of 3 seeds): **no** (+0.02 / −0.03 / −0.67).
- **Correction to the 2026-10-15 r25 entry.** The headline figure is less lr-sensitive than that entry said. r25's
  lead over the legacy GLA did not replicate (bias 2 at 7.5e-4 on seeds 1 / 2: 0.77 / 0.38; legacy at 1.5e-3:
  0.94 / 0.97). The legacy init at 1.5e-3 is the most reliable setting we have, so the headline lr check drops in
  priority.

What the paper can now say, at this scale and with 3 seeds: the initial gate bias and the lr interact. Longer initial
memory (γ₀ 0.88) loses badly at the protocol lr and edges ahead at half of it. The mechanism behind the losses is a
stall before layer 0 learns timed forgetting; which runs stall depends on init, lr and seed. "Longer initial memory
hurts" holds only at the protocol lr. Three seeds are enough for the sign flip (6 of 6 pairs agree), but not to
estimate stall rates.

**Proposed next (not yet prepared):** seeds 3 and 4 at lr 7.5e-4 for both inits (4 runs, ~11.5 h). That is where the
paired gaps are small (+0.05 / +0.05 / +0.16), so it is the part of the sign flip most in need of seeds. Then, if
quota allows, seeds 3–4 at 1.5e-3 for stall rates. r26/r28 (bias 0 at 3e-3) and the headline lr check move down.

**2026-10-18 — r27 (bias 2 at lr 7.5e-4, seed 1): at the same lr the inits tie on seed 1 too, bias 2 slightly
ahead.** Sanity gate passes; control 1.00. Per-query recall (pass 1, seed 1, same prompts; CIs about ±0.007 at 32
facts):

| facts | bias 0 @1.5e-3 (r10) | bias 0 @7.5e-4 (r31) | **bias 2 @7.5e-4 (r27)** | bias 2 @1.5e-3 (r11) |
|---:|---:|---:|---:|---:|
| 8 | 0.971 | 0.968 | **0.963** | 0.905 |
| 16 | 0.912 | 0.911 | **0.916** | 0.765 |
| 32 | 0.752 | 0.727 | **0.773** | 0.515 |
| 64 | 0.419 | 0.141 | **0.145** | 0.096 |
| 128 | 0.184 | 0.062 | **0.069** | 0.050 |

Held-out recall during training (1.5k / 3k / 4.5k / 6k / 9k / 12k / 15k): r27 0.07 / 0.15 / 0.17 / 0.18 / 0.52 / 0.67 /
0.74. It stalled from 3k to 6k (as r11 did at 1.5e-3), then escaped and was still rising at 15k (best checkpoint 14.5k).

The same-lr comparison after two seeds (32 facts, lr 7.5e-4, bias 2 minus bias 0):

| seed | bias 2 | bias 0 | difference | at lr 1.5e-3 |
|---:|---:|---:|---:|---:|
| 0 | 0.929 (r25) | 0.879 (r30) | **+0.050** | −0.715 (r08 vs r09) |
| 1 | 0.773 (r27) | 0.727 (r31) | **+0.046** | −0.237 (r11 vs r10) |

- **At lr 7.5e-4 the init gap closes, and flips slightly in bias 2's favour on both seeds.** Both differences sit on
  the pre-registered 0.05 line: 0.046 is inside it, so seed 1 reads as a tie, and 0.050 is on it. The direction agrees.
  Seed 2 (r29 vs r32) decides between "does not matter" and "helps".
- **The lr sensitivity belongs to bias 2.** Halving the lr gave bias 2 +0.79 / +0.26 at 32 facts (seeds 0 / 1) and
  bias 0 +0.02 / −0.03.
- **Pre-registered replication check, "bias 2 at 7.5e-4 ≥ 0.80 on seeds 1 and 2", narrowly fails on seed 1**
  (0.773). It still beats r11 by 0.26 and r31 by 0.05.
- **On seed 1, 64 facts collapses at 7.5e-4 for both inits** (0.14 / 0.15; r10 at 1.5e-3: 0.42). So the lower lr is
  not uniformly better: at high load it helped seed 0 and hurt seed 1, whatever the init. Both were still improving at
  15k.
- **r27 is the purest one-forgetting-layer solution so far.** Layers 1–4 sit at γ ≈ 1.000 (their biases grew to
  2.1–2.4). Layer 0 forgets only lightly (retention −59) and is not selective in the usual direction (γ fact 0.73,
  distractor 0.83, query 0.53). All of recall hangs on that layer's timing: keep-L0 → 0.007, mean-L0 → 0.045, and
  shuffling L0 → 0.05 (−0.72) at 32 facts. Layer 1 replay controls ≈ 0.
- **Layer-0 retention no longer predicts recall well.** ρ = −0.92 over the 13 lr-1.5e-3 runs, −0.78 over all 17, and
  r27 recalls 0.77 at −59. The earlier correlation mostly tracked the init: how *much* layer 0 forgets matters less
  than *when*.

**2026-10-18 — r30, r31 (bias 0 at lr 7.5e-4, seeds 0 and 1): bias 0 barely cares about the lr; bias 2 does.**
Sanity gate passes for both; control 1.00. Per-query recall (pass 1; same prompts across runs on a seed; 95% CIs are
about ±0.005 at 32 facts):

| facts | seed 0: bias 0 @1.5e-3 (r09) | **bias 0 @7.5e-4 (r30)** | bias 2 @7.5e-4 (r25) | bias 2 @1.5e-3 (r08) | seed 1: bias 0 @1.5e-3 (r10) | **bias 0 @7.5e-4 (r31)** | bias 2 @1.5e-3 (r11) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.963 | **0.968** | 0.984 | 0.360 | 0.912 | **0.911** | 0.765 |
| 32 | 0.858 | **0.879** | 0.929 | 0.143 | 0.752 | **0.727** | 0.515 |
| 64 | 0.512 | **0.617** | 0.708 | 0.079 | 0.419 | **0.141** | 0.096 |
| 128 | 0.222 | **0.339** | 0.448 | 0.049 | 0.184 | **0.062** | 0.050 |

Held-out recall during training (1.5k / 3k / 4.5k / 6k / 9k / 12k / 15k): r30 0.06 / 0.26 / 0.33 / 0.59 / 0.78 / 0.84 /
0.86 (r09 0.02 / 0.21 / 0.42 / 0.59 / 0.72 / 0.79 / 0.81); r31 0.03 / 0.15 / 0.23 / 0.30 / 0.48 / 0.67 / 0.70 (r10 0.01 /
0.02 / 0.26 / 0.39 / 0.47 / 0.67 / 0.73). Both were still improving at 15k (best checkpoint 14.5k and 15k).

- **Halving the lr barely moves bias 0 at 32 facts:** +0.02 on seed 0 and −0.03 on seed 1. Over the same change,
  bias 2 went from 0.14 to 0.93 (seed 0). The lr sensitivity belongs to the long-memory init.
- **At higher loads the lr matters for bias 0 too, in opposite directions by seed:** on seed 0, +0.10 / +0.12 at
  64 / 128 facts; on seed 1, −0.28 / −0.12. r31 falls off a cliff between 32 facts (0.73) and 64 facts (0.14).
- **Same lr, seed 0 (r25 vs r30): bias 2 leads at every load.** The gap is +0.016 / +0.050 / +0.092 / +0.110 at
  16 / 32 / 64 / 128 facts. At 32 facts the gap sits exactly on the pre-registered 0.05 line (difference CI ≈ ±0.006),
  so that seed reads as a tie or a narrow bias-2 lead. The higher loads are clear. Seed 1 needs r27.
- **Pre-registered check so far, "lower lr helps bias 0 too" (2 of 3 seeds at 32 facts):** seed 0 yes, seed 1 no;
  seed 2 (r32) decides.
- **The two inits build different solutions.** At 7.5e-4 bias 0 forgets in layers 0–2 (retention at 32 facts
  −133 / −68 / −92 on r30). Pinning layer 1 to "keep" costs 0.48 at 32 facts (r31: 0.30). Bias 2 (r25) forgets only
  in layer 0, holds layer 1 at γ = 1.000, and pinning layer 1 costs 0.02. Layer 0 is necessary in both
  (keep-L0 → chance). Timing still matters in both, less for bias 0 (shuffle at 32 facts: r30 −0.16, r31 −0.21,
  r25 −0.44).

Reading so far: bias 0 is robust to the lr over 7.5e-4–1.5e-3 at 32 facts; bias 2 works only at the lower lr, and
there it matches or beats bias 0 on seed 0. That fits "longer initial memory narrows the trainable lr window" and is
not yet evidence that it hurts. Whether bias 2 is *better* at the right lr rests on seeds 1 and 2 (r27, r29).

**2026-10-17 — Prepared: same-lr control at 7.5e-4 (r30–r32), with r27 / r29 / r24 queued (appendix A.2).** r25 left
one question open: is lr 7.5e-4 better for bias 0 too? r30 / r31 / r32 are bias 0 (zero weight) at lr 7.5e-4 on seeds
0 / 1 / 2. Each is identical to r09 / r10 / r12 except `train.lr` (configs in `configs/lowlr/bias0_s{0,1,2}/`; covered
by `test_tuned_lr_configs_change_only_the_lr`). Their partners are the bias-2 runs at 7.5e-4: r25 (done), r27, r29.
Notebook cell 9d runs about 9 h per session:
- `lowlr_1` = r30, r31, r27: completes seed 0's pair and runs seed 1's.
- `lowlr_2` = r32, r29, r24: seed 2's pair, plus bias 0 at 3e-3 on seed 0.

Readings, fixed before the runs. The measure is per-query recall at 32 facts (pass 1), at lr 7.5e-4, per seed:
- **"At the right lr the init does not matter":** bias 0 and bias 2 are within 0.05 of each other on every seed. The
  init effect at 1.5e-3 is then purely lr robustness.
- **"Longer initial memory helps at the right lr":** bias 2 is ahead by more than 0.05 on all 3 seeds.
- **"Short memory is still better":** bias 0 is ahead by more than 0.05 on all 3 seeds.
- **Otherwise mixed:** report the paired differences.
- **r25 replicates if** bias 2 at 7.5e-4 reaches ≥ 0.80 on seeds 1 and 2 (at 1.5e-3: 0.52 and 0.15).
- **Lower lr helps bias 0 too if** r30 / r31 / r32 beat r09 / r10 / r12 (0.86 / 0.75 / 0.88) on at least 2 of 3 seeds.
  If they do, lr 1.5e-3 was too high for every GLA, and the headline figure's lr check becomes urgent.

**2026-10-15 — r25 (bias 2 at lr 7.5e-4, seed 0): at half the learning rate the long-memory init gives the best GLA
we have trained.** Full 15k protocol, identical to r08 except `train.lr` 1.5e-3 → 7.5e-4. Sanity gate passes; control
1.00 up to 4096 tokens (0.96 at 8192). Per-query recall (pass 1, seed 0, same prompts for every run):

| facts | **r25** bias 2, lr 7.5e-4 | r08 bias 2, lr 1.5e-3 | r09 bias 0, lr 1.5e-3 | r04 legacy, lr 1.5e-3 | r04 transformer |
|---:|---:|---:|---:|---:|---:|
| 16 | **0.984** | 0.360 | 0.963 | 0.964 | 0.945 |
| 32 | **0.929** | 0.143 | 0.858 | 0.882 | 0.842 |
| 64 | **0.708** | 0.079 | 0.512 | 0.489 | 0.620 |
| 128 | **0.448** | 0.049 | 0.222 | 0.222 | 0.347 |

Held-out recall during training (1.5k / 3k / 4.5k / 6k / 9k / 12k / 15k steps):
r25 0.13 / 0.33 / 0.39 / 0.73 / 0.83 / 0.88 / 0.89; r09 0.02 / 0.21 / 0.42 / 0.59 / 0.72 / 0.79 / 0.81;
r08 0.07 / 0.12 / 0.13 / 0.14 / 0.19 / 0.18 (plateau stop at 12k); r04 0.03 / 0.15 / 0.20 / 0.38 / 0.68 / 0.81 / 0.84.
Steps to 0.5: r25 5,500, r09 5,000, r04 7,000. r25's best checkpoint is at 14.5k of 15k, so it was still improving.

- **Halving the lr turns bias 2's worst result into the best seed-0 GLA.** 0.14 → 0.93 at 32 facts. It is ahead of
  bias 0 and of the legacy init at every load from 16 facts up, and about double them at 128 facts. Pre-registered
  reading: bias 2 is 0.07 *ahead* of bias 0's best result so far on this seed (r09). r24 (bias 0 at 3e-3) is still
  needed for bias 0's best, and this is one seed.
- **Bias 2 starts faster.** At 1.5k steps every bias-2 run leads (r08 / r11 / r13 0.07 / 0.07 / 0.06, r25 0.13)
  against bias 0 and legacy (0.01–0.03). At lr 1.5e-3 that head start then stalls on 2 of 3 seeds; at 7.5e-4 it keeps
  going.
- **The pre-registered pass 8 prediction failed.** Layer-0 retention is −94 (bias-0 runs: −141 to −182), yet recall
  is 0.93. Every earlier run with retention ≥ −107 recalled ≤ 0.66. The retention–recall link (ρ = −0.92 over 13
  runs; −0.86 with r25) was partly an init-and-lr confound. Recall does not need layer 0 to forget as hard as the
  bias-0 runs do. r25's layer 0 forgets less but selectively (γ fact value 0.64, distractor 0.49, query 0.43), and its
  bias stayed at 1.83: the input-dependent part of the gate (‖W‖ 1.23) did the work.
- **Layer 0 is still necessary, and its timing still matters.** keep-L0 drops recall to 0.013 at 32 facts. Pass 10
  at 32 facts, layer 0: shuffle −0.44, geomean −0.23, arith −0.34, the same pattern as the legacy and bias-0 runs.
  Layer 1 sits at γ = 1.000 (a long-memory layer, as in r08). Layer 4 drops distractors (γ 0.82) and keeps fact
  values (0.97).

What this changes:
1. **The paper's claim.** "Longer initial memory hurts recall learning" does not hold at lr 7.5e-4 on seed 0. The
   reading the data now supports: longer initial memory makes training lr-sensitive. It stalls at lr 1.5e-3 on 2 of 3
   seeds and gave the best GLA at 7.5e-4. The title question ("when does longer initial memory hurt?") gets a
   concrete answer: at too high a learning rate. That needs seeds 1 and 2.
2. **The same-lr comparison is missing.** We have no bias-0 run at 7.5e-4. Without it we cannot tell "bias 2 needs a
   lower lr" from "lr 1.5e-3 was too high for every GLA, and bias 2 is just the more sensitive init". If bias 0 also
   reaches ~0.93 at 7.5e-4, the init matters only through lr robustness. If it stays lower, longer initial memory
   *helps* at the right lr.
3. **The headline figure is lr-sensitive.** Every GLA in the three-seed figure (r04–r06) trained at lr 1.5e-3. On
   seed 0, r25 beats r04's transformer at every load, including 128 facts (0.448 vs 0.347), where the headline says
   dense > GLA on all seeds. This is not like-for-like: a different gate init, one seed, and the transformer's lr was
   also chosen from the short probe only. But the crossover claim cannot stand as stated without a full-protocol lr
   check for both architectures.

**Proposed next (not yet prepared):** first, the same-lr column at 7.5e-4: bias 0 at 7.5e-4 on seeds 0–2 (new) and
bias 2 at 7.5e-4 on seeds 1–2 (r27, r29, configured). Then bias 0 at 3e-3 (r24, r26, r28, configured). Then the
headline lr check (legacy GLA and transformer at 7.5e-4).

**2026-10-15 — Prepared: tuned-lr full protocol (r24–r29; appendix A.2).** The test the lr probe called for. The full
15k protocol, unchanged except that each init trains at its best probe lr: bias 0 (γ₀ 0.5) at 3e-3 and bias 2
(γ₀ 0.88) at 7.5e-4. Zero gate weight, GLA only, seeds 0 / 1 / 2. Configs are in `configs/tuned/{bias0,bias2}_s{0,1,2}/`;
each differs from the matching lr-1.5e-3 run (r09–r13) only in `train.lr` (test
`test_tuned_lr_configs_change_only_the_lr`). Notebook cell 9d, one seed pair per session: `tuned_s0` = r24 (bias 0) +
r25 (bias 2), then `tuned_s1` = r26 + r27, then `tuned_s2` = r28 + r29. Each run gets passes 1, 3, 8, 9 and 10.

Readings, fixed before the runs. The measure is per-query recall at 32 facts (pass 1). On each seed, compare bias 2
at 7.5e-4 with bias 0's better result on that seed (lr 1.5e-3 from r09 / r10 / r12, or 3e-3 from the new run):
- **"narrows the lr window":** bias 2 comes within 0.10 of bias 0 on every seed run. The paper's claim then becomes
  optimization sensitivity, not a capability cost.
- **"longer memory hurts" survives fair tuning:** bias 2 is ≥ 0.25 below bias 0 on at least 2 of 3 seeds.
- **Otherwise it is in between,** and we report the gap with each init tuned.
- **Pass 8 prediction:** the layer-0 retention vs recall link (ρ = −0.92) should hold here too. A bias-2 run that
  recalls ≥ 0.75 should show layer-0 retention in the bias-0 range (≤ −141), reached through the input-dependent part
  of the gate, since the biases have stayed near their init in every run so far.
- **Side question:** is 3e-3 also better than 1.5e-3 for bias 0 at 15k? If bias 0 itself stalls at 3e-3, the high-lr
  failure is not specific to longer memory, and the "window" reading has to say so.

Caveats: the best probe lrs sit at the edges of the grid (3e-3 is its top, 7.5e-4 its bottom), so neither is a
tuned optimum. Early stopping stays at patience 8 to keep the protocol identical; a slower learner could be stopped
while still rising. The saved full histories make that visible.

The 30k runs (r20/r21) and per-layer seed 2 (r22/r23) stay prepared but wait behind this.

**2026-10-15 — LR probe (r18 bias 0, r19 bias 2; appendix A.2): the init effect depends on the learning rate.**
Protocol (`--stage tune`): 6,000 steps, cosine over 6k, easy 1,500 / ramp 3,000, held-out n = 256, seed 0, same for
both inits. Held-out multi-query recall (assoc) at the end. The control is 1.00 in every run.

| lr | bias 0 (γ₀ 0.5) | bias 2 (γ₀ 0.88) |
|---:|---:|---:|
| 7.5e-4 | 0.29 | **0.34** |
| 1.5e-3 (main protocol's lr) | 0.32 | 0.31 |
| 3e-3 | **0.42** | 0.10 |

- **In this short schedule the two inits tie at low and moderate lr.** The curves overlap step for step; at 1.5e-3:
  bias 0 0.15 / 0.21 / 0.29 vs bias 2 0.16 / 0.22 / 0.30 at 2.25k / 3k / 4.5k steps. Only at 3e-3 do they split:
  bias 0 learns best there, while bias 2 stalls at 0.05–0.10 from 2.25k steps on.
- **The stall looks like the full-run failures.** r08 sat at 0.14–0.19 and r13 at 0.10–0.18 (lr 1.5e-3, 15k cosine);
  r19 at 3e-3 sits at 0.10. All three stall in the same narrow band.
- **Why the main protocol differs:** at the same peak lr (1.5e-3) the full runs spend the hard phase at a much higher
  effective lr. The cosine runs over 15k and full difficulty arrives at 3k steps, when the lr is still ≈ 0.9 × peak.
  In the probe, full difficulty arrives at 4.5k steps, when the lr is already ≈ 0.15 × peak. In the full runs bias 2
  had already fallen behind by 3k steps on two of three seeds (r08 0.12 vs r09 0.21; r13 0.10 vs r12 0.26).
- **Revised working hypothesis.** Starting with longer memory (γ₀ 0.88) narrows the range of learning rates that
  train recall. It matches γ₀ 0.5 when the effective lr during the hard phase is low, and stalls when it is high, where
  γ₀ 0.5 does best. The main protocol (lr 1.5e-3, tuned under the legacy init) sits where bias 2 stalls on 2 of 3
  seeds. This is the "optimization sensitivity" reading the external review flagged, and it has to be in the paper.
- **The fairly tuned comparison still favours bias 0, but by much less.** With each init at its best probe lr (bias 0
  at 3e-3: 0.42; bias 2 at 7.5e-4: 0.34), bias 0 leads by 0.08 at 6k steps. The main protocol showed 0.56.
- **Caveats:** one seed; a short, compressed schedule; n = 256; recall still rising at 6k steps. A tie at 6k says
  nothing yet about 15k.

**Decision:** the decisive next test is the full 15k protocol with each init at its own best probe lr: bias 0 at 3e-3,
bias 2 at 7.5e-4, on paired seeds. If bias 2 then gets close to bias 0, the paper's claim becomes "longer initial
memory narrows the trainable lr window", not "longer initial memory hurts". That test should come before the 30k
runs (r20/r21): those keep lr 1.5e-3, the regime where bias 2 already stalls, so they would mostly re-measure the
stall.

**2026-10-15 — Per-layer init, seed 1 (r16, r17): the seeds disagree; layer-0 forgetting predicts recall.**

| facts | seed 0: all 0.5 / low-first / high-first / all 0.88 | seed 1: all 0.5 / low-first / high-first / all 0.88 |
|---:|---|---|
| 8 | 0.991 / 0.872 / 0.924 / 0.531 | 0.971 / 0.955 / 0.772 / 0.905 |
| 16 | 0.963 / 0.739 / 0.807 / 0.360 | 0.912 / 0.871 / 0.610 / 0.765 |
| 32 | 0.858 / 0.442 / 0.522 / 0.143 | 0.752 / **0.662** / **0.298** / 0.515 |
| 64 | 0.512 / 0.219 / 0.192 / 0.079 | 0.419 / 0.311 / 0.096 / 0.096 |

(low-first = bias [0,2,2,2,2], high-first = [2,0,0,0,0]; seed 0 runs r09 / r14 / r15 / r08, seed 1 runs
r10 / r16 / r17 / r11.)

- **Seed 1 matches the pre-registered "first-layer" pattern. Seed 0 did not.** On seed 1, low-first comes close to
  uniform bias 0 (0.66 vs 0.75), and high-first fails, landing below even uniform bias 2 (0.30 vs 0.52). On seed 0
  both were intermediate, with high-first slightly ahead.
- **Costs at 32 facts.** A slow start for layer 0 costs 0.34 (s0) and 0.45 (s1): large on both seeds. A slow start for
  the upper layers costs 0.42 (s0) and only 0.09 (s1): seed-dependent.
- **The seed-0 "the costs add up" observation does not replicate.** On seed 1 the parts sum to 0.54 against a uniform
  cost of 0.24. Withdrawn.
- **Training:** r16 first reaches 0.5 at 11k steps (0.64 at the cap). r17 never does (0.33 at the cap). Both have
  status `max_steps`.
- **Mechanism.** r16 learns a layer 0 that resets on fact values and holds through filler (γ 0.12 vs 0.43,
  retention −107), like r10's layer 0, with upper layers at γ ≈ 1. Its recall rests on layer 0's timing (shuffle
  −0.45, geomean −0.36). r17's layer 0 stays slow (retention −76, bias +1.7). It spreads its forgetting across layers
  1–3 and depends on all of them a little (keep-L1/L2/L3: −0.07 / −0.11 / −0.17).
- **Correction.** The 2026-10-11 claim that "failed runs keep filler longer than facts in layer 0" does not
  discriminate. r10 (0.75) and r16 (0.66) have the same direction (fact γ < filler γ). Across runs the value–filler gap
  correlates only moderately with recall (Spearman −0.61).
- **New regularity: how much layer 0 forgets predicts recall.** Across the 13 trained GLA runs (r04–r06, r08–r17;
  r07 excluded because it never learned to forget), Spearman ρ = −0.92 between layer-0 retention and recall at 32
  facts. Every run with retention ≤ −141 recalls ≥ 0.75; every run with retention ≥ −107 recalls ≤ 0.66. In order of
  retention: r12 −182 / 0.88, r06 −166 / 0.97, r09 −155 / 0.86, r10 −145 / 0.75, r05 −142 / 0.94, r04 −141 / 0.88 |
  r16 −107 / 0.66, r15 −87 / 0.52, r11 −82 / 0.52, r14 −79 / 0.44, r17 −76 / 0.30, r08 −71 / 0.14, r13 −52 / 0.15.
  This is correlational (both quantities follow the init), but it fits the clamp and replay interventions.

**Decision:** the per-layer result is seed-dependent. What holds on both seeds:
1. Starting layer 0 slow costs a lot (0.34–0.45 at 32 facts).
2. Starting the upper layers slow costs 0.09–0.42.
3. Every trained GLA model needs layer 0 to forget, and when.
4. The amount of layer-0 forgetting a run learns tracks its recall across all 13 runs.

A third seed (r22/r23, configs ready) would settle the ordering. The fairness checks (lr probe, long budget) answer the
bigger reviewer question, so run them first.

**2026-10-14 — Per-layer init, seed 0 (r14, r15; appendix A.3): no single-layer explanation.**
GLA only, zero gate weight, seed 0, same everything as r09/r08 except the per-block starting bias.

| facts | uniform bias 0 (r09) | **low-first** [0,2,2,2,2] (r14) | **high-first** [2,0,0,0,0] (r15) | uniform bias 2 (r08) |
|---:|---:|---:|---:|---:|
| 8 | 0.991 | 0.872 | 0.924 | 0.531 |
| 16 | 0.963 | 0.739 | 0.807 | 0.360 |
| 32 | 0.858 | **0.442** | **0.522** | 0.143 |
| 64 | 0.512 | 0.219 | 0.192 | 0.079 |
| 128 | 0.222 | 0.089 | 0.080 | 0.049 |

- **Pre-registered reading.** Low-first does not approach uniform bias 0 (0.44 vs 0.86), and high-first does not stay
  weak (0.52, above low-first). Both mixed inits land in between. So **the first layer alone does not explain the init
  effect**: the starting timescale of the upper layers matters about as much.
- **The costs roughly add at 32 facts.** Starting the upper layers slow costs 0.42 (0.86 → 0.44). Starting layer 0
  slow costs 0.34 (0.86 → 0.52). Together that is 0.76, close to the uniform bias-2 cost of 0.72. This is one seed;
  seed 1 tests whether it holds.
- **Training:** both mixed runs first reach 0.25 at 8–9k steps (uniform bias 0: 4k). r15 reaches 0.5 at 14.5k; r14 never
  does (0.45 at the 15k cap). Both were still creeping up at the cap.
- **Gates (pass 8):** again each bias stays near its init.
  - **r14:** layer 0 (started at 0.5) learns to forget (retention −79), but with **reversed** selectivity, keeping
    filler longer than facts (0.51 vs 0.33), unlike r09's layer 0 (−155, 0.25 vs 0.27). The upper layers (started at
    0.88) sit at γ = 1.00. So the upper layers' init changes what layer 0 learns.
  - **r15:** layer 0 (started at 0.88) stays slow (retention −86, bias +1.7). The upper layers (started at 0.5) take
    over forgetting: layers 1, 2 and 4 sit at γ 0.45–0.78. The network moves the fast-forgetting job up the stack.
- **Clamps / replay (passes 9, 10, 32 facts):**
  - **Layer 0 is still necessary in both:** keep-L0 costs −0.42 (r14) and −0.52 (r15), and its timing matters (shuffle
    −0.25 / −0.30, geomean −0.18 / −0.18).
  - **r15 also depends on its upper layers' forgetting:** keep-L1 −0.30, keep-L2 −0.35, with layer 2's timing used
    (shuffle −0.10). This is the relocation seen in pass 8.
- **Control:** 1.00 in-distribution for both; r15 holds 1.00 to 8192 tokens, r14 0.62.

**Decision:** the "first layer needs to start forgetting" hypothesis is not supported. The better description is
that every layer's starting timescale matters, the costs of slow starts roughly add, and a slow-started first layer
can be partly compensated by faster upper layers. Next: seed 1 (r16, r17) to check the ordering and the additivity.
On seed 1 the uniform gap was small (0.75 vs 0.52), so the mixed runs may be hard to separate there.

**2026-10-13 — Pass 10 (gate replay, appendix A.1) on r04–r13: the timing of layer-0 forgetting matters.**
Data: `runs/r04…r13/pass10_replay.csv` (500 prompts, 8 and 32 facts, every GLA layer, 3 shuffles).
- **Harness checks pass.** Replay reproduces the baseline exactly in every model, layer and cell (Δ = 0). Shuffle and
  geomean keep the context-span log product equal to the baseline's. Arith forgets less (e.g. r09 layer 0: −244 →
  −160 in log10).
- **GLA layer 0, 32 facts:** Δ vs baseline when only the *timing* changes. Shuffle keeps the same values and the same
  total. Geomean keeps the same total with no timing at all.

  | run | init | baseline | shuffle | geomean | arith |
  |---|---|---:|---:|---:|---:|
  | r04 / r05 / r06 | legacy s0 / s1 / s2 | 0.88 / 0.93 / 0.97 | −0.44 / −0.28 / −0.50 | −0.40 / −0.19 / −0.47 | −0.24 / −0.11 / −0.20 |
  | r09 / r10 / r12 | bias 0, s0 / s1 / s2 | 0.86 / 0.76 / 0.89 | −0.55 / −0.61 / −0.15 | −0.45 / −0.54 / −0.09 | −0.26 / −0.50 / −0.06 |
  | r08 / r11 / r13 | bias 2, s0 / s1 / s2 | 0.14 / 0.51 / 0.15 | −0.02 / −0.41 / −0.07 | +0.01 / −0.34 / −0.03 | −0.01 / −0.44 / −0.06 |
  | r07 | bias 6 | 0.36 | −0.06 | −0.05 | −0.06 |

  At 8 facts the pattern is the same (shuffle −0.07 to −0.74). Shuffle ranges across the 3 permutations are within
  0.01.
- **Reading (pre-registered A.1): shuffle ≪ replay, so WHEN layer 0 forgets matters, not only how much.** With layer
  0's total forgetting held exactly fixed, removing its alignment with the tokens costs 0.15–0.61 at 32 facts in all
  six bias-0/legacy GLA runs, and 0.41 in the partly working bias-2 run (r11). Geomean costs nearly as much as
  shuffle, so the alignment itself is used, not just the absence of misplaced forgetting.
- **Deeper GLA layers:** mostly |Δ| ≤ 0.01. Exceptions: r04 L1 (−0.07), r05 L1 (−0.04), r11 L3 (−0.07 at 32,
  −0.11 at 8) and r12 L1–L3 (shuffle −0.03 to −0.12, geomean ≤ −0.04). Again there is more than one solution.
- **Correction (hybrid):**
  - **Layer 0:** timing does not matter (shuffle and geomean ≈ 0), consistent with pass 9's "amount only".
  - **Layer 1:** geomean is nearly harmless (−0.00 to −0.09 at 8 facts). Shuffle costs −0.12 to −0.23, and arith,
    which forgets less, costs −0.20 to −0.31. So hybrid layer 1 needs the right *amount* of forgetting, and
    misaligned forgetting hurts, but aligned timing is not required.
  - The 2026-10-07 claim that hybrid layer 1 "needs both amount and selectivity" came from the confounded arith
    clamp and is withdrawn.
- **Caveats:**
  - Matching the span product does not match each fact's remaining decay. A shuffle can put a low gate right after a
    fact. So "alignment matters" is shown under this intervention, not decomposed into selectivity versus
    interference.
  - These are eval-time interventions on trained checkpoints. They show the trained GLA *uses* token-aligned forgetting
    in layer 0. They do not show that the init effect arises from learning it. That is r14–r17's job.

**2026-10-13 — Step 0 for the follow-up experiments (paper appendix A), no GPU.**
An external review of the draft found five problems. All are confirmed against the data:
1. **The legacy init is not equivalent to bias 0 with a zero weight.** At 32 facts all three paired seeds are lower
   with the zero weight (0.88→0.86, 0.94→0.75, 0.97→0.88). At 64–128 facts the change is mixed. The 2026-10-08 entry's
   "random weight incidental" was too strong.
2. **The arithmetic-mean clamp is not a selectivity test.** Gates multiply, so it also changes total retention.
3. **Layer-0 retention is that layer's write coefficient only.** It says nothing about what the network as a whole
   keeps.
4. **"Never" in pass 7 is wrong.** 8 seed-level cells have filler slightly ahead, by at most +0.018, all within CI.
5. **Training curves were truncated.** They stopped at the best checkpoint (r07 at 10.5k of 14.5k), and r08's log had
   been overwritten by its re-run.

Built:
- **Full training record:** `train_sweep` now rewrites `<run>_history.json` after every eval, with every eval, the
  best step and the stop reason (`max_steps` / `plateau`). It is published and backed up to HF; tested.
- **Figure fix:** `scripts/init_study.py` reads curves from that file. For older runs it uses the *longest* train.log
  version in the results-branch history, which recovers r08: it trained to 12,000 steps (plateau stop), with recall
  stuck at 0.18–0.19. Panel B now shows full trajectories with the evaluated checkpoint marked, and `INIT.md` lists
  best step, last step and stop reason per run.
- **Pass 10, `iota/replay.py` (appendix A.1):** per GLA layer, the recorded gate logits over the context span are
  replaced, with the query/answer suffix kept:

  | condition | what it changes |
  |---|---|
  | replay | nothing; it must reproduce the baseline bit for bit (tested) |
  | shuffle | time order, permuted per prompt and head, 3 permutations; keeps the values and the span product |
  | geomean | one constant per prompt and head with the same span product, computed in the forward's own floored log form |
  | arith | the arithmetic mean, which forgets less (Jensen) |

  Reports per-query recall, paired Δ with CI, shuffle range and the context log10 product per condition. Wired as
  `--passes 10` and SUMMARY §4h.
- **Per-layer gate bias:** `decay_bias_init` may be a list with one entry per block (`layer_values`; in a hybrid the
  attention blocks ignore theirs).
- **Configs:**

  | runs | what | config folder |
  |---|---|---|
  | r14 / r16 | bias [0, 2, 2, 2, 2] (low-first), seeds 0 / 1 | `configs/layerinit/` |
  | r15 / r17 | bias [2, 0, 0, 0, 0] (high-first), seeds 0 / 1 | `configs/layerinit/` |
  | r20 / r21 | r09 / r08 with 30k steps and early stopping off; the cosine schedule stretches too, noted in the config | `configs/long/` |
  | r18 / r19 | lr probe {7.5e-4, 1.5e-3, 3e-3} × 6k steps on `configs/zerow0` / `configs/bias2` via `--stage tune --only gated_linear` | (existing folders) |

  Tests pin each config's one difference and the built per-layer biases.
- **Notebook:** `PLAN="exp"` + cell 9d with batches `layer_s0`, `layer_s1`, `lr_b0`, `lr_b2`, `long_b0`, `long_b2`.
  The audit cell runs pass 10 over r04–r13, each against its own config folder.
- **Pre-registered readings** are the draft's appendix A:
  - A.3: low-first works and high-first fails → the first layer needs to start forgetting; both fail →
    coordination; both work → the first layer alone does not explain it.
  - A.1: shuffle ≈ replay → timing does not matter.

**2026-10-11 — Write-up started: init-study figure + results draft.**
- `scripts/init_study.py` reads r04–r13 from `kaggle-results` and writes `figures/init/`:
  - `init_runs.csv` and `INIT.md`: per run, recall by load, steps to 0.5, layer-0 retention and bias, keep-L0 clamp
    Δ; plus group means with seed ranges
  - `init_figure.png/.pdf`, three panels: A, GLA recall vs facts by init (mean + seed range); B, training curves;
    C, layer-0 retention vs recall at 32 facts
- Palette: the reference categorical blue / orange / aqua, validated all-pairs for CVD. Legacy is drawn as the grey
  reference, and every series also has its own marker.
- Results draft as a Claude Doc: setup; Results 1–4 (trade-off and cost, load vs distance, the sequential-use
  negative result, the gate-init study with mechanism and clamps); limitations; next steps; draft abstract.

**2026-10-11 — Seed 2 (r12, r13): the gate-init effect replicates. Three-seed summary.**
GLA only, zero gate weight, seeds 0 / 1 / 2. Per-query recall (pass 1), with the mean in brackets:

| facts | bias 0 (γ₀ 0.5): r09 / r10 / r12 | bias 2 (γ₀ 0.88): r08 / r11 / r13 | gap per seed | legacy (r04–r06) |
|---:|---|---|---|---|
| 2 | 1.000 / 0.998 / 1.000 (0.999) | 0.851 / 0.988 / 0.776 (0.872) | +0.15 / +0.01 / +0.22 | (1.000) |
| 8 | 0.991 / 0.971 / 0.989 (0.984) | 0.531 / 0.905 / 0.474 (0.637) | +0.46 / +0.07 / +0.52 | (0.994) |
| 16 | 0.963 / 0.912 / 0.970 (0.948) | 0.360 / 0.765 / 0.343 (0.489) | +0.60 / +0.15 / +0.63 | (0.981) |
| 32 | 0.858 / 0.752 / 0.883 (**0.831**) | 0.143 / 0.515 / 0.149 (**0.269**) | +0.71 / +0.24 / +0.73 | (0.929) |
| 64 | 0.512 / 0.419 / 0.637 (0.523) | 0.079 / 0.096 / 0.068 (0.081) | +0.43 / +0.32 / +0.57 | (0.599) |
| 128 | 0.222 / 0.184 / 0.309 (0.238) | 0.049 / 0.050 / 0.024 (0.041) | +0.17 / +0.13 / +0.29 | (0.328) |

- **Pre-registered reading (bias 0 ≥ ~0.80 and bias 2 ≤ ~0.45 at 32 facts, per seed):** met on seeds 0 and 2;
  seed 1 is in between (0.75 / 0.52).
  - **Holds on every seed:** bias 0 beats bias 2 at every load. The gap is never negative, ranging +0.01 to +0.73
    and largest at 16–64 facts.
  - **Claim:** "starting the gate at 0.5 rather than 0.88 makes a pure GLA learn multi-binding recall much more
    reliably: 3/3 seeds better, 2/3 by more than 0.7 at 32 facts". Three seeds don't support a formal significance
    claim (a sign test on 3/3 gives p = 0.125), but the per-seed gaps are far outside the n = 1000 eval CIs (±0.02).
- **Learning speed (steps to first reach 0.5 held-out recall):** bias 0 took 5k / 10.5k / 5.5k; bias 2 took never /
  13k / never. r12 hit 0.85 at the 15k cap and r13 sat at 0.10–0.18 the whole way. Legacy took 7k / 6.5k / 4.5k.
- **Bias 0 is within legacy's range at low load and slightly below at high load** (0.83 vs 0.93 mean at 32 facts;
  overlapping seeds: r12 0.883 > r04 0.882). So the zero vs small-random gate weight makes at most a small
  difference, below the seed spread.
- **Layer-0 retention separates the two inits cleanly on all six runs** (log10 share of a fact left at the first
  question):
  - bias 0: −155 / −145 / −182 (layer-0 bias −0.1 / −0.1 / −0.1)
  - bias 2: −71 / −82 / −52 (layer-0 bias +1.8 / +1.8 / +1.7)

  The bias stays where it started, and layer 0 forgets about twice as fast (in log terms) when started at 0.5. The
  two failed bias-2 runs (r08, r13) both have **reversed** layer-0 selectivity: they keep filler longer than facts
  (0.77 vs 0.48; 0.79 vs 0.28). The partial success r11 is non-selective (0.65 / 0.68). Every bias-0 run keeps
  facts ≥ filler in layer 0 (r12: 0.37 vs 0.11).
- **Clamps:** keep-L0 sends r12 and r13 to chance, as for every other trained model. That makes **14 of 14** with
  r12 and r13 (all except r07). r12 also leans on deeper layers' forgetting (keep-L3 −0.73 to −0.79, keep-L1 −0.19
  to −0.30). Its middle layers sit at γ 0.4–0.6, another solution again. r13's deep layers are all γ = 1.00 and
  clamp-neutral, like r08's.
- **Control:** state_track is 1.00 in-distribution for all six. r12 / r13 hold 0.79 / 0.91 at 8192 tokens.

**Decision:** the gate-init study is done at this scale. The paper section:
1. Bias barely moves in training, so the starting bias sets each layer's timescale.
2. γ₀ = 0.5 vs 0.88: better on 3/3 seeds, by more than 0.7 on 2/3.
3. γ₀ = 0.9975 fails for both GLA and hybrid (one seed).
4. All 14 trained models depend on a fast-forgetting layer 0.
5. Failed runs show a slow, filler-keeping layer 0.

The r04–r06 headline results stand and can be described with the clean bias-0 init. Next: write-up.

**2026-10-10 — Seed 1 of the gate-init contrast (r10, r11) + gate checks on r09–r11: the direction holds, the size does not.**
GLA only, zero gate weight. Per-query recall (pass 1):

| facts | bias 0: r09 (s0) / r10 (s1) | bias 2: r08 (s0) / r11 (s1) | legacy r04 / r05 / r06 |
|---:|---|---|---|
| 8 | 0.991 / 0.971 | 0.531 / 0.905 | 0.989 / 0.994 / 0.999 |
| 16 | 0.963 / 0.912 | 0.360 / 0.765 | 0.964 / 0.983 / 0.995 |
| 32 | 0.858 / **0.752** | 0.143 / **0.515** | 0.882 / 0.935 / 0.971 |
| 64 | 0.512 / 0.419 | 0.079 / 0.096 | 0.489 / 0.754 / 0.555 |
| 128 | 0.222 / 0.184 | 0.049 / 0.050 | 0.222 / 0.456 / 0.307 |

*Steps until held-out recall first reaches 0.25 / 0.5 / 0.7:*

| init | s0 | s1 | s2 |
|---|---|---|---|
| legacy (r04 / r05 / r06) | 5.5k / 7k / 9.5k | 5k / 6.5k / 8k | 3k / 4.5k / 6.5k |
| bias 0 (r09 / r10) | 4k / 5k / 8.5k | 4.5k / 10.5k / 13k | — |
| bias 2 (r08 / r11) | never (stopped at 0.19) | 8k / 13k / never (0.52 at the 15k cap) | — |
| bias 6 (r07) | 2.5k / never (0.38) | — | — |

- **Pre-registered reading: neither threshold met on seed 1.** Bias 0 reached 0.75 (needed ≥ ~0.80) and bias 2
  reached 0.52 (needed ≤ ~0.45). That is the "in between" outcome.
  - **Holds on both seeds:** bias 0 beats bias 2 at every load from 4 facts up, and gets there sooner.
  - **Does not hold:** "bias 2 fails". On seed 1 it learns, just slowly (0.5 at 13k steps vs 5k and 10.5k for bias
    0). The gap at 32 facts is 0.72 on seed 0 and 0.24 on seed 1.
- **Both seed-1 runs were still improving at the 15k-step cap** (r10 0.73 at 15k, marked as a new best; r11 at
  0.52). So part of the contrast is *speed*: under a fixed budget, bias 0 learns recall faster.
  "Steps to 0.5 recall" is a fairer headline metric than final accuracy.
- **Seed noise in GLA learning is large in itself:** r10 sat at chance until step 3.5k, then climbed. Bias 0 at
  seed 1 (0.75) is below all three legacy seeds (0.88–0.97). The bias-0 vs legacy difference (zero vs random
  weight) is within this noise, as the r09 entry said.
- **Gate checks (pass 8 + 9) on r09, r10, r11:**
  - **Bias-0 layer 0 forgets fast, like r04's** (retention −145 to −155 vs r04 −141). Bias-2 layer 0 forgets about
    half as fast (−71 for r08, −82 for r11). Each bias stays within ~0.4 of its init (bias-0 runs −0.1 to +0.4;
    bias-2 runs +1.8 to +2.2). The starting bias still sets layer 0's baseline timescale.
  - **Different seeds, different layer-0 strategies:** r09 forgets everything evenly (fact values 0.27, filler
    0.25). r10 *resets on fact values* (0.06) and holds through filler (0.65), like the hybrid's layer 1. r11 sits
    at 0.65–0.68 everywhere.
  - **Clamps:** keep-L0 sends r09, r10 and r11 to chance, as in all earlier runs. That makes **12 of 12 models**
    (GLA + hybrid of r04, r05, r06, r08 and r09, plus r10 and r11 GLA) where layer 0's forgetting is necessary. The
    exception is r07, whose layer 0 never learned to forget; its small forgetting is still worth 0.15–0.24. Mean-L0 costs 0.15–0.84
    (selectivity matters too); other layers cost ≤ 0.13.
  - **r09's hybrid** reproduces r04's pattern exactly: short-memory layer 0, a layer 1 that resets on values (0.42)
    and holds filler (0.99), keep-L1 −0.81, mean-L1 −0.27.
- **Side note:** GLA control extrapolation varies by seed: r10 drops to 0.30 at 4096 tokens, while r11 holds 0.80.
  Single-variable length extrapolation is not a stable property of either init.

**Decision:** the paper claim becomes "the gate's starting bias sets each layer's timescale. Starting at 0.5 learns
recall faster and better than 0.88 (both seeds), and 0.9975 fails for both architectures (seed 0). Every working
model relies on a fast-forgetting first layer." Seed 2 (r12, r13) decides how big the 0.5 vs 0.88 effect is, and
whether to report it as 'reliable' or 'large but seed-sensitive'.

**2026-10-08 — r10–r13 prepared: seed replicates of the gate-init contrast (GLA only).**
- **What:** four runs, each ~3 h of GLA training plus ~15 min of evals.

  | run | gate | seed | replicates |
  |---|---|---:|---|
  | r10 | bias 0, zero weight | 1 | r09 |
  | r11 | bias 2, zero weight | 1 | r08 |
  | r12 | bias 0, zero weight | 2 | r09 |
  | r13 | bias 2, zero weight | 2 | r08 |

  Configs live in `configs/seeds/<bias>_s<seed>/`. Each is the r09 or r08 GLA config with only `train.seed` changed
  (tested). The seed sets both the weight init and the training stream.
- **GLA only:** each folder holds only `sweep_gated_linear.yaml`, and `run_all` now drives only the architectures
  whose config exists in the active folder (`_archs()`; train, tune, sanity, eval, profile, status). That saves
  ~1.4 h per run: the hybrid already recovered at bias 2 and isn't in question.
- **Each run:** train → sanity → passes 1, 3 → passes 8, 9 (gate stats and clamps, so every seed shows whether
  layer 0 learned to forget).
- **Notebook:** `PLAN="seeds"`, cell 9c. `SEED_BATCH = 1` runs r10 + r11, the complete seed-1 contrast, in ~6 h.
  `SEED_BATCH = 2` runs r12 + r13. Two sessions keep each under Kaggle's 12 h limit.
- **Pre-registered reading** (GLA per-query recall at 32 facts; seed 0: bias 0 → 0.86, bias 2 → 0.14):
  - **The init claim holds** if, on each seed, bias 0 ≥ ~0.80 and bias 2 ≤ ~0.45.
  - **Split seeds** → report the seed lottery honestly.
  - **Bias 2 succeeding on both seeds** → r08 was a bad seed, and the claim narrows to "bias 6 fails".

**2026-10-08 — r09 plan A: bias 0 with a zero weight reproduces r04. The starting bias decides.**
r09 = r04's gate bias (0) with a zero gate weight instead of r04's small random one. Seed 0; the transformer is
r04's. Per-query recall, pass 1:

| facts | GLA r04 / r05 / r06 (legacy) | GLA r09 (bias 0) | GLA r08 (bias 2) | GLA r07 (bias 6) | hybrid r04 / r07 / r08 / r09 |
|---:|---|---:|---:|---:|---|
| 8 | 0.989 / 0.994 / 0.999 | **0.991** | 0.531 | 0.854 | 1.000 / 0.848 / 1.000 / 1.000 |
| 32 | 0.882 / 0.935 / 0.971 | **0.858** | 0.143 | 0.355 | 1.000 / 0.357 / 1.000 / 1.000 |
| 64 | 0.489 / 0.754 / 0.555 | **0.512** | 0.079 | 0.082 | 0.997 / 0.113 / 0.988 / 0.986 |
| 128 | 0.222 / 0.456 / 0.307 | **0.222** | 0.049 | 0.045 | 0.990 / 0.060 / 0.986 / 0.979 |

- **Pre-registered outcome: ≥ 0.80 at 32 facts → the starting γ is what matters; the random weight is incidental.**
  r09's GLA tracks r04 within its seed spread at every load (0.858 vs r04–r06 0.88–0.97 at 32; 0.222 = r04 at 128).
- **Training curve:** r09's GLA climbs a little faster than r04's (assoc 0.42 at 4.5k vs 0.20) and is still
  creeping up at the 15k-step cap (0.81, as r04's 0.84). Held-out balanced 0.907, control 1.00 out to 8192 tokens.
  The hybrid matches r04 step for step (0.57 at 1.5k, 0.98 at 2.5k).
- **The complete seed-0 picture** (zero gate weight unless noted):

  | starting γ | bias | GLA @32 | hybrid @32 |
  |---:|---:|---:|---:|
  | 0.5 | 0 | 0.86 (r09); 0.88 with a random weight (r04) | 1.00 |
  | 0.88 | 2 | 0.14 (r08) | 1.00 |
  | 0.9975 | 6 | 0.36 (r07) | 0.36 |

  Together with "the bias barely moves in training" (pass 8): the starting bias picks each layer's timescale. A
  pure GLA needs to *start forgetting* and learn what to keep. The hybrid tolerates a longer start (0.88) because
  its attention does the long-range work, but not a saturated one (0.9975). The usual advice, "init the decay
  gate near 1 so memory lasts", is exactly wrong for recall here.
- **This rescues the main results.** r04–r06's accidental init behaves like a clean, documentable init (bias 0,
  zero weight). The paper can state that init honestly, and the r04–r06 numbers stand.
- **Side note (control, past training length):** the hybrid's state_track at 1024–8192 tokens varies with the
  init. r07, with long-memory linear layers, holds 1.00 to 2048 and 0.93 at 4096; r04–r06 and r09 drop to 0.51–0.96
  at 1024 and ≤ 0.21 at 2048. A long-memory init helps the hybrid extrapolate one variable while killing recall.
  That is a trade-off worth one sentence, not a section.
- **Caveat:** r07–r09 are one seed each. The contrasts are far outside r04–r06's seed spread (e.g. 0.14 vs
  0.88–0.97 at 32 facts), but the init finding needs replicates before it is a paper claim.

**Decision:** the init question is answered for seed 0. Next: passes 8 + 9 on r09 (check that its layer 0 looks
like r04's), then 1–2 more seeds of the key contrast (bias 0 vs bias 2, GLA only), then write up.

**2026-10-07 — Pass 8 + 9 on r08: the long-memory layers are there; layer 0 is wrong.**
Data: `runs/r08/pass8_gates.csv`, `runs/r08/pass9_clamp.csv` (32 facts unless noted).

*GLA gates, r04 vs r08 (γ mean, retention = log10 share of a fact left at the first question):*

| layer | r04: fact value / distractor | r04 retention | r08: fact value / distractor | r08 retention | bias r04 → r08 |
|---|---|---:|---|---:|---|
| 0 | 0.40 / 0.28 | −141 | 0.48 / **0.77** | −71 | −0.04 / +1.79 |
| 1 | 1.000 / 0.93 | −3.7 | 1.000 / 1.000 | 0.0 | +0.18 / +2.01 |
| 2 | 1.000 / 1.000 | 0.0 | 1.000 / 1.000 | 0.0 | +0.12 / +2.02 |
| 3 | 0.997 / 0.92 | −3.8 | 0.993 / 0.989 | −1.1 | +0.10 / +2.10 |
| 4 | 1.000 / 1.000 | 0.0 | 0.983 / 0.991 | −1.0 | +0.07 / +1.99 |

- **The r08 hypothesis is ruled out.** r08's GLA *did* build long-memory layers: layers 1 and 2 sit at γ = 1.000
  with full retention, exactly like r04's. They get there through W·x (‖W‖ 2.7–3.0), not the bias.
- **What differs is layer 0.**
  - **Less forgetting:** r08's layer 0 forgets less than r04's (γ on distractors 0.77 vs 0.28; retention −71 vs
    −141).
  - **Reversed selectivity:** it keeps *filler* longer than *facts* (0.77 vs 0.48; keys 0.71). r04's layer 0 does
    the opposite (facts 0.40 > filler 0.28).
  - **No filler-dropping middle layers:** r08 lacks the layers r04 has in 1 and 3 (facts 1.00 / filler 0.93, 0.92).
    The clamp results say these matter little in r04 itself (keep L1/L3: −0.01 to −0.02 at 32 facts).
- **Clamps (r08):** keep on layer 0 → chance for the GLA (0.52 → 0.01 at 8 facts) and the hybrid (1.00 → 0.01).
  Mean on layer 0 costs the GLA 0.34 at 8 facts, so selectivity in layer 0 carries most of its remaining recall.
  Every other GLA layer: |Δ| ≤ 0.01. Hybrid: keep L1 costs 0.16–0.58 but mean L1 costs nothing. r08's hybrid needs
  layer 1's *amount* of forgetting, not its selectivity, whereas r04's hybrid needed both (mean L1 −0.07 to −0.28).
  The same function is reached by different solutions.
- **Across runs, the gate bias barely moves from its init:**

  | run | bias init | bias after training |
  |---|---:|---|
  | r04–r06 | 0 | −0.11 to +0.46 |
  | r07 | 6 | 5.6 to 5.9 |
  | r08 | 2 | 1.8 to 2.1 |

  All learning goes through W·x. So **the init bias effectively fixes each layer's baseline γ for all of training**.
  Layer 0 must forget within a few tokens. Starting at 0.88 (r08), it only got part of the way, with the wrong
  selectivity. Starting at 0.9975 (r07), it barely moved. Starting at 0.5 (r04), it found the r04 solution.

**Decision:** the working hypothesis is now "the init bias sets each layer's timescale, and recall needs a short
timescale in layer 0 plus long ones above it". r09 (bias 0, zero weight) gives layer 0 r04's baseline, so it
should succeed for the GLA if the hypothesis is right. A failure would point at the random initial weight. If r09
succeeds, the natural recommended init is a *spread* of biases (low in early layers or some heads, high
elsewhere), in the spirit of multi-timescale initialisations (e.g. Mamba's Δ init). That would be r10.

**2026-10-07 — r09 prepared: bias 0 with a zero gate weight (isolates r04's random gate weight).**
- `configs/zerow0/sweep_*.yaml` are r08's configs with `decay_bias_init: 2.0 → 0.0`. The gate weight stays zero
  (`legacy_gate_init: false`), so γ₀ = 0.5 for every token. r04's gate was bias 0 plus the generic random weight
  N(0, 0.02²), giving γ₀ ≈ 0.5 with a small input dependence (|W·x| ~ 0.3) that also differs between heads. A test
  checks that r09 and r04 build identical gate biases (0) and differ only in the weight (zero vs random), and that
  the train block and fingerprint match r08 except `decay_bias_init`.
- The four seed-0 runs now form a 2 × 2-ish grid over the gate init:

  | | zero weight | small random weight |
  |---|---|---|
  | bias 0 (γ₀ 0.5) | **r09** | r04: GLA 0.88, hybrid 1.00 |
  | bias 2 (γ₀ 0.88) | r08: GLA 0.14, hybrid 1.00 | — |
  | bias 6 (γ₀ 0.9975) | r07: GLA 0.36, hybrid 0.36 | — |

- **Pre-registered reading** (GLA per-query recall at 32 facts):
  - **r09 ≥ ~0.80** → the starting γ is what matters. A pure GLA needs to start forgetting (γ₀ ≈ 0.5) and learn to
    keep, not the reverse. The random weight is incidental.
  - **r09 ≤ ~0.45** → the small random gate weight matters: input dependence or head symmetry breaking at init.
  - **The hybrid** should train fine either way (unsaturated). If it doesn't, the bias-2 result needs rethinking.
- The hybrid is trained too (~1.3 h extra) to keep the grid complete for both architectures.

**2026-10-07 — r08 plan A: an unsaturated gate fixes the hybrid but not the pure GLA.**
r08 = r07 with the gate bias 6 → 2 (γ₀ 0.88, zero weight). Seed 0; the transformer is r04's.

| facts | GLA r04 / r07 / r08 | hybrid r04 / r07 / r08 |
|---:|---|---|
| 2 | 0.999 / 0.978 / 0.851 | 1.000 / 0.979 / 1.000 |
| 8 | 0.989 / 0.854 / 0.531 | 1.000 / 0.848 / 1.000 |
| 32 | 0.882 / 0.355 / **0.143** | 1.000 / 0.357 / **1.000** |
| 64 | 0.489 / 0.082 / 0.079 | 0.997 / 0.113 / 0.988 |
| 128 | 0.222 / 0.045 / 0.049 | 0.990 / 0.060 / 0.986 |

- **Hybrid: saturation was the cause.** The hybrid recovers completely and trains as fast as r04's (0.50 at step
  1.5k, 0.99 at 2.5k; r04: 0.53 / 0.98). This fits pass 9: the hybrid needs its linear layers to *forget* (short
  memory in layer 0, selective resets in layer 1). Starting at 0.88 with a responsive gradient, they can learn
  that. From 0.9975 they couldn't.
- **Pure GLA: not explained by saturation.** By the pre-registered rule (≤ 0.45 at 32 facts) saturation is not the
  whole story. r08's GLA climbs slowly (assoc 0.07 at 1.5k → 0.19 at 8k, still accelerating at 7–8k) and then sits
  at ~0.18 until the plateau stop at 12k. r04's GLA was also slow but reached 0.55 by 7.5k.
- **The control is fine:** state_track is 1.00. GLA holds a single overwritten value to 0.97 at 8192 tokens, so it
  can keep long memory for one variable. What fails is holding many bindings at once.
- **Why the two architectures differ (hypothesis):** the hybrid's attention does the long-range recall, so its
  linear layers only need to learn to forget, which bias 2 allows. The pure GLA must also build long-memory layers
  (r04 layers 2 and 4: γ = 1.000, retention ≈ 0). r04 reached γ ≈ 1 through large input-dependent W·x (bias only
  +0.1, ‖W‖ ≈ 2.4), not through the bias. r08 and r07 both start with W = 0, and r04 had a random W. That is the
  remaining difference between r04 and r08 besides the starting γ.
- **Caveat:** one seed. But r04–r06 agree tightly at 32 facts (0.88–0.97), so 0.14 is far outside seed noise.

**Decision:** the paper's recommendation splits by architecture. For the hybrid, "don't saturate the gate" is
sufficient. For the pure GLA we need one more ablation: r09 = zero W, bias 0 (γ₀ = 0.5, input-independent at
init). It differs from r04 only in the initial gate weight. First, passes 8 and 9 on r08 (eval only, ~15 min) to
see which layers r08's GLA failed to build.

**2026-10-07 — r08 prepared: the same intended init, but unsaturated (bias 2).**
- `configs/bias2/sweep_*.yaml` are r07's configs with one change: `decay_bias_init: 6.0 → 2.0` for GLA and the
  hybrid. That puts γ₀ at 0.88 and σ'(2) at 0.105, 42× the gradient at bias 6. `legacy_gate_init: false` and the
  zero gate weight stay. Seed 0, lr, data, schedule and size match r04 and r07. A test checks that the train block
  matches r07's, that the fingerprint differs only in `decay_bias_init`, and that built models start with bias 2
  and zero weight. The transformer is again r04's, via `--reuse`.
- **Pre-registered reading** (GLA per-query recall at 32 facts: r04 0.88, r07 0.36):
  - **≥ ~0.80** → saturation was the cause. A responsive start is enough, and the zero initial weight and
    γ₀ < 1 are fine. Recommend "start the gate unsaturated".
  - **≈ r07 (≤ ~0.45)** → saturation is not the whole story. Next test: zero vs random initial gate weight
    (r04's other difference).
  - **In between** → partial. Check pass 8 for whether layer 0 learned to forget.
- **After plan A:** run passes 8 and 9 on r08 (audit cell, which now includes `("r08", "configs/bias2")`), so its
  gates can be compared directly with r04 and r07.

**2026-10-07 — Pass 9 results: recall depends on layer 0 forgetting, in every model.**
Data: `runs/r0{4,5,6,7}/pass9_clamp.csv`, n = 500, 8 / 32 / 64 facts. Δ = clamped − unclamped per-query recall on
the same prompts. Paired CIs are all within ±0.01 of Δ, except where noted.

| clamp | GLA r04 / r05 / r06 (Δ at 32 facts) | hybrid r04 / r05 / r06 (Δ at 32 facts) | r07 GLA / hybrid (Δ at 8 facts) |
|---|---|---|---|
| keep, all layers | −0.87 / −0.92 / −0.96 → chance | −0.99 / −0.99 / −0.99 → chance | −0.24 / −0.22 |
| keep L0 | −0.87 / −0.92 / −0.96 → chance | −0.99 / −0.99 / −0.99 → chance | −0.24 / −0.22 |
| mean L0 | −0.18 / −0.08 / −0.17 | −0.00 / −0.00 / −0.00 | −0.02 / −0.21 |
| keep L1 | −0.01 / −0.35 / −0.03 | −0.72 / −0.79 / −0.85 | 0.00 / 0.00 |
| mean L1 | −0.04 / −0.03 / 0.00 | −0.07 / −0.11 / −0.15 (−0.21 to −0.28 at 8 facts) | 0.00 / 0.00 |
| keep L2 | −0.01 / −0.09 / 0.00 | (attention) | 0.00 |
| keep L3 | −0.02 / −0.29 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 |
| keep L4 | 0.00 / 0.00 / 0.00 | (attention) | 0.00 |
| all `mean` on L2–L4 | ≤ 0.01 | ≤ 0.00 | ≤ 0.01 |

- **Layer 0's forgetting is necessary.** Pinning layer 0 at "keep" sends all six legacy models (GLA and hybrid,
  three seeds) to chance (~0.01) at every load. "Keep" on all layers does nothing beyond that.
- **Amount vs selectivity, from the gentler `mean` clamp:**
  - **Hybrid layer 0** needs only the *amount* of forgetting (mean clamp costs nothing). It is a short-memory layer.
  - **GLA layer 0** also needs *selectivity*: mean clamp costs 0.03–0.25.
  - **Hybrid layer 1** depends on both: keep costs 0.41–0.90, mean costs 0.07–0.28. This is the layer that resets at
    fact values and holds through distractors.
  - **Hybrid layer 3** is unused (Δ = 0 either way).
- **Deeper GLA layers are seed-dependent.** r05 also uses the *amount* of forgetting in layers 1–3 (keep −0.09 to
  −0.35, mean ≤ −0.03). r04 and r06 barely use them. Same function, different solutions, as pass 8 suggested.
- **r07 control:** keep clamps on layers 1–4 are no-ops, as predicted, since those gates are already ≈ 0.9975. Layer 0
  is not: r07 learned a little distractor forgetting there (γ 0.975), and removing it costs 0.15–0.24. So r07's
  remaining recall also rests on layer-0 forgetting. It just learned far too little of it.
- **Caveat:** a `keep` clamp moves a layer far from its trained regime (r04 L0 mean γ 0.3 → 0.9975), so a collapse
  to chance partly reflects the network being knocked off its operating point. The `mean` clamps are the cleaner
  evidence, and they also show real, layer-specific costs.

**Decision:** the mechanism holds up causally. Recall in these models is built on a fast-forgetting first layer,
and in places on selective forgetting. The configured init (bias 6) saturates the sigmoid, so the gate never
learns either. Proposed r08: bias 2, zero weight (γ₀ ≈ 0.88, σ'(2) = 0.105, 42× the gradient at bias 6). If r08
recovers r04-level recall, saturation, not the zero weights or the starting γ, is the cause, and the paper can
recommend an init rather than just warn.

**2026-10-07 — Pass 9 built: gate-clamp intervention (eval only).**
`iota/clamp.py` replaces one GLA layer's gate with a constant per head at eval time and measures per-query recall
on pass-1-style prompts (8 / 32 / 64 facts, n = 500). Δ is measured against the unclamped model on the same
prompts, with a paired bootstrap CI over examples. Two clamps per layer, plus `keep` on all layers at once:
- **`keep`:** γ = σ(6) ≈ 0.9975, the configured init. Removes the layer's forgetting *and* its selectivity.
- **`mean`:** γ = the head's own average γ on these prompts. Keeps how much the layer forgets, removes what it
  chooses to forget.

Reading: a drop under `keep` only means the *amount* of forgetting matters; a drop under `mean` too means the
*selectivity* matters. On r07 every `keep` clamp should be a no-op (built-in control). Tests check that the clamp
imposes exactly the requested γ, touches no other layer, undoes itself on exit, is a no-op on an intended-init
model, and that `mean` uses each head's own mean. Notebook audit: `AUDIT_PASSES = "9"` over r04–r07.

**2026-10-07 — Pass 8 results: r07's gates are pinned near 1; the legacy models learned to forget.**
Data: `runs/r0{4,5,6,7}/pass8_gates.csv` on `kaggle-results`, 500 prompts, 32 facts (8 facts gives the same
picture). γ = mean ± std over tokens × heads. "Retention" = log10 of the share of a fact's write still in the
state at the first question (0 = all of it, −3 = a thousandth).

*GLA, r04 (legacy init) vs r07 (configured init):*

| layer | r04 γ fact value | r04 γ distractor | r04 retention | r07 γ fact value | r07 γ distractor | r07 retention |
|---|---|---|---:|---|---|---:|
| 0 | 0.40 ± 0.34 | 0.28 ± 0.21 | −141 | 1.000 ± 0.000 | 0.975 ± 0.059 | −1.2 |
| 1 | 1.000 ± 0.000 | 0.93 ± 0.14 | −3.7 | 0.997 ± 0.009 | 1.000 ± 0.001 | −0.09 |
| 2 | 1.000 | 1.000 | 0.00 | 0.999 | 1.000 | −0.11 |
| 3 | 0.997 ± 0.006 | 0.92 ± 0.10 | −3.8 | 0.992 ± 0.023 | 0.998 ± 0.010 | −0.56 |
| 4 | 1.000 | 1.000 | −0.01 | 0.985 ± 0.027 | 0.999 ± 0.002 | −0.35 |

- **Saturation confirmed, with a correction.** Every r07 gate, in both the GLA and the hybrid, sits at 0.98–1.00
  with std ≤ 0.06. The gate bias barely moved (6 → 5.6–5.9). But the gate *weights* did learn (‖W‖ 1.2–4.3 per
  head, the same size as r04's), so the gate is not literally frozen. Rather, a bias of ~6 keeps σ near 1 whatever
  W·x adds. The prediction "‖W‖ ≈ 0" was wrong; "γ ≈ 1 everywhere" was right.
- **r07 does not forget facts; it forgets nothing.** Facts keep 6–100% of their write until the question. Its
  failure is clutter: ~200 distractor tokens and every fact pile up in one state with no way to drop anything.
- **What all six legacy models learned (r04–r06, GLA and hybrid):**
  - **Layer 0 forgets fast:** γ 0.12–0.45, retention ≤ −140, so it only sees the last few tokens. It works like a
    second short convolution.
  - **Selective forgetting in some layers:** r04 GLA layers 1 and 3 keep facts at 1.00 but let distractors decay
    (0.93, 0.92). r06 GLA layer 1 shows the same (0.91 vs 0.77). In the hybrid, layer 0 keeps fact values longer
    than filler in all three seeds (0.25–0.31 vs 0.12–0.19).
  - **Long-memory layers:** GLA layers with γ ≈ 1.000 and retention ≈ 0, like r07's. r05 instead spreads γ over
    0.6–0.75, and its layer 3 has bimodal heads, some always 0 and some always 1. There is more than one solution.
- **Correction to the r07 entry:** in r04–r06, **no linear layer of the hybrid keeps facts until the question**
  (retention −33 to −195 in all three layers and all seeds). The hybrid's recall must come from its attention
  layers, and its linear layers do short-range processing. So the earlier hypothesis ("the hybrid's recall was
  carried by its GLA layers") is wrong. Revised: with the legacy init the hybrid's linear layers become local
  processors that feed attention; with the configured init they become uniform accumulators, and the hybrid's
  attention never learns recall. Why that blocks attention is open.

**Decision:** the mechanism is "the configured init pins γ near 1 and the model never learns to forget", not
"the model forgets facts". This is still correlational. Next: a gate-clamp intervention on r04 (eval only). Clamp
one layer's γ to σ(6) at a time, and measure the recall drop. That shows which layers' forgetting recall actually
needs.

**2026-10-07 — Pass 8 built: decay-gate statistics (tests the r07 mechanism, no training).**
`iota/gates.py` hooks every GLA layer's gate and records γ = σ(g_proj(x)) on pass-1-style prompts (8 and 32
facts, n = 500). It splits γ by token role: fact key, **fact value**, **distractor**, question, answer. For each
fact value it also records how much of the write survives to the first question (mean log10 of the product of
γ), plus each layer's gate bias and weight norm.
- **Predictions if the saturation story is right:**
  - r07: γ ≈ 0.9975 on every role, std ≈ 0, bias still ≈ 6, ‖W‖ near 0.
  - r04–r06: γ varies with the input, with γ(distractor) and γ(fact value) differing and a wide spread.
- Tests check the role labels against the dataset's answer spans, that a fresh intended-init model reads exactly
  σ(6) everywhere with std 0, that a fresh legacy model sits around 0.5 and varies, and the retention formula for a
  constant gate.
- Notebook `PLAN="audit"` with `AUDIT_PASSES = "8"` runs r04, r05, r06 (main configs) and r07 (`configs/fixinit`).

**2026-10-07 — r07 plan A: the configured gate init kills recall, for GLA and the hybrid.**
r07 is r04 (seed 0, same lr, data and schedule) with one change: the decay gate keeps its configured init (bias 6,
zero weight, so γ₀ ≈ 0.9975) instead of being overwritten (bias 0, random weight, γ₀ ≈ 0.5). The transformer is
r04's checkpoint, reused, and its numbers match r04 to the third decimal, which confirms the pairing.

| facts | GLA r04 → r07 | hybrid r04 → r07 | transformer (both) |
|---:|---|---|---|
| 8 | 0.989 → 0.854 | 1.000 → 0.848 | 0.975 |
| 16 | 0.964 → 0.718 | 1.000 → 0.717 | 0.945 |
| 32 | 0.882 → 0.355 | 1.000 → 0.357 | 0.842 |
| 64 | 0.489 → 0.082 | 0.997 → 0.113 | 0.620 |
| 128 | 0.222 → 0.045 | 0.990 → 0.060 | 0.347 |

- **Training curves (held-out assoc):** r07 GLA starts faster (0.10 vs 0.01 at step 500) but is flat at
  0.36–0.38 from step ~3.5k to the stop at 10.5k. r04 GLA starts slow and climbs to 0.84. r07 hybrid is flat at
  ~0.37 by step ~8k; r04 hybrid hit 0.98 by step 2.5k.
- **The control is unaffected:** state_track is 1.00 for every model. GLA holds 0.93 at 8192 tokens.
- **The hybrid falls to exactly the GLA curve** (0.357 vs 0.355 at 32 facts, 0.717 vs 0.718 at 16). Its two
  attention layers do not take over recall, even though a 5-layer transformer learns it to 0.84. Hypothesis: the
  hybrid's recall in r04–r06 was carried by its GLA layers, and the attention layers never learned a recall
  circuit of their own.
- **Likely mechanism (unverified): a saturated sigmoid gate.** At bias 6 the gate's gradient is σ'(6) ≈ 0.0025,
  101× smaller than σ'(0) = 0.25 at the legacy init. With zero weight it starts input-independent and can barely
  move, so γ stays ≈ 0.9975 everywhere. That gives near-uniform accumulation with no selective forgetting, and a
  hard ceiling on how many bindings the state can separate. The legacy init starts in the gate's responsive range
  and learns input-dependent forgetting. To check: measure γ per layer and per token type on the r04 vs r07
  checkpoints.
- **Caveats:** one seed (the effect is 0.5 at 32 facts, far outside r04–r06's seed spread); lr not re-tuned for
  the new init; plateau early stop. The plateau sits flat for ~7k steps, so more steps would not obviously help.

**Decision:** the "init bug" is a finding, not a footnote. Every r01–r06 result depends on the γ₀ ≈ 0.5 init,
and the documented init gives the opposite conclusion about linear-attention recall. The paper needs a
gate-init section. Next: a gate diagnostic to test the saturation mechanism (cheap, no training).

**2026-10-06 — Pass 7 on r04–r06: answering questions does not damage recall. Hypothesis dropped.**
Numbers: [`figures/seeds/SEEDS.md`](figures/seeds/SEEDS.md) and `figures/seeds/pass7_history.csv` (n = 500 per cell
per seed). Δ = condition − oracle, paired per item. The hypothesis predicted **neutral > oracle**, especially for GLA.

| model | 32 facts, 15 prior Qs: none* / oracle / neutral / generated | 64 facts, 15 prior Qs: oracle / neutral |
|---|---|---|
| GLA | 0.917 / 0.937 / 0.920 / 0.927 | 0.779 / 0.760 |
| dense | 0.815 / 0.899 / 0.825 / 0.847 | 0.697 / 0.661 |
| hybrid | 1.00 everywhere | 1.00 |

\* "none" = the 0-prior cell, which uses different items, so it is an unpaired reference.

- **Every sign is the wrong way for the hypothesis.** Correctly answered questions never hurt, in any architecture,
  cell or seed. For dense attention they *help*, by up to 0.074 (3/3 seeds' CIs exclude 0 at 32 facts / 15 Qs).
  For GLA, oracle − neutral is +0.00 to +0.02 and mostly inside the CIs. The hybrid sits at ceiling, so it is
  uninformative.
- **Order doesn't matter** (reordered within ±0.005). **The model's own answers** fall between oracle and neutral.
- **Why answered questions help: elimination, a training-distribution prior.** Training prompts never ask the same
  key twice (`rng.sample` in `dsl.py`), so a model can learn that an already-asked key is not the target. Split the
  errors into "copies the value of an asked key" vs "any other wrong value":
  - **Dense, 32 facts / 15 Qs:** copy-errors 0.08–0.12 → 0.02–0.03.
  - **GLA, same cell:** copy-errors 0.02–0.07 → 0.00–0.03.
  - **Other errors:** stay flat or rise by ~0.01–0.02 in **both** architectures, as expected if the remaining
    confusion just moves to the keys that are left.
- **No recurrent-specific damage.** Dense attention only appends on a question, yet it shows the same small rise in
  "other" errors as GLA. So the dense → hybrid → linear ladder gives no recurrent-specific signal.
- **Caveat:** elimination could in principle mask a small GLA write cost. Ruling that out cleanly would need a model
  trained with repeated-key queries. Given effects of ≤ 0.02, that is not worth a training run now.

**Decision** (the pre-registered rule): oracle-clean histories do not hurt beyond matched filler, so drop the
"queries write into memory and damage it" direction. Keep the eval (cheap, tested) as a negative result and as a
note on eval design: multi-query training teaches elimination, so sequential-use evals must control for it.
Next: r07.

**2026-10-05 — Audit results: passes 5 + 6 on r04–r06 (three seeds, n = 500 per cell).**
Every number: [`figures/seeds/SEEDS.md`](figures/seeds/SEEDS.md), `figures/seeds/pass5_grid.csv`,
`figures/seeds/pass6_freerun.csv`. Mean per-query accuracy [min–max over seeds].

*Pass 5, joint load × distance grid (8 queries, true length within ±11 tokens of the column):*

| bindings | GLA 1024 → 8192 | dense 1024 → 2048 | hybrid 1024 → 2048 |
|---:|---|---|---|
| 8 | 0.994 → 0.959 | 0.931 → 0.110 | 0.992 → 0.316 |
| 32 | 0.923 → 0.870 | 0.763 → 0.061 | 0.970 → 0.178 |
| 64 | 0.759 → 0.706 | 0.581 → 0.049 | 0.878 → 0.149 |
| 128 | 0.447 [0.34–0.54] → 0.412 | 0.379 [0.29–0.51] → 0.064 | 0.856 → 0.220 |

- **GLA: load and distance are nearly separable, and load dominates.** Going 8 → 128 bindings at 1024 tokens costs
  0.55. Going 1024 → 8192 tokens costs 0.035–0.053 at *every* load. What breaks the linear model is how many facts
  it holds, not how far back they are.
- **Dense and hybrid fail on length at every load.** Both are still fine at 1024 tokens (past the 640 they trained
  on), drop to 0.05–0.32 at 2048 and to ≤ 0.03 at 4096 and beyond. This is pass 2's result, now shown not to depend
  on load. The hybrid's recurrent layers do not rescue it: its attention layers set its length limit.
- **Caveat:** even the shortest column (1024) is past the training length, so every attention cell in this grid
  extrapolates. That is why the hybrid scores 0.856 at 128 bindings here but 0.984 in pass 1. At 1024 tokens and
  128 bindings, GLA (0.447) and dense (0.379) overlap across seeds, so the grid does **not** flip pass 1's
  "dense > GLA at 128". For an in-distribution load × distance panel we would need a ≤ 640 column (128 bindings
  alone take ~770 tokens, so that column could only go to 64 bindings).

*Pass 6, free-running vs teacher-forced (pass 1's prompts; the model's own answers stay in the context):*
- **Hybrid:** identical (gap 0.000 on every seed).
- **GLA:** gap ≤ 0.012 on any seed.
- **Dense:** loses the most: 0.949 → 0.913 at 16 bindings (worst single seed 0.038).
- So teacher forcing does not inflate any headline number, and the GLA is barely hurt by its own mistakes staying
  in context. That is a first hint for pass 7's *generated* condition: earlier errors are unlikely to be what
  damages linear recall.

*A hint that pass 7 tests properly:* at 64 bindings the GLA scores 0.60 in pass 1 (386 tokens, 16 queries) but
0.76 in pass 5 (1024 tokens, 8 queries), so it does better on a prompt 2.6× longer. Two things differ: the
number of queries and how densely the facts are packed. Pass 7 holds both fixed and varies only the history.

**Decision:** the paper's capacity and length claims stand as measured; describe the grid as an extrapolation
grid. Next: pass 7 on r04–r06 (notebook `PLAN="audit"`, `AUDIT_PASSES = "7"`), then r07.

**2026-10-05 — r07 prepared: the gate-init ablation, paired with r04.**
- `configs/fixinit/sweep_*.yaml` are r04's configs (seed 0, same lr, data, schedule and size) with one change:
  `legacy_gate_init: false` for GLA and hybrid. A test checks that the train block and fingerprint differ from
  the main configs in exactly that way. With the same seed every other weight starts identical and the data
  stream is the same, so r07 − r04 is a paired comparison.
- `IOTA_CONFIG_DIR=configs/fixinit` selects them (training, eval fallback, profile). The main configs are
  untouched, so the r04–r06 checkpoints stay valid for pass 7.
- The transformer has no gate, so its fixinit config matches r04's exactly, and `--reuse
  transformer=BanerjeeRohan44/iota-r04` copies r04's checkpoint into the r07 repo instead of retraining. Reuse refuses any checkpoint whose fingerprint doesn't match (tested).
- lr stays at the legacy-init tuned values: this is a one-factor ablation, not a re-tune. If the fixed init trains
  much worse at that lr, that is itself the finding, and a re-tune is the follow-up.
- Plan B now runs passes 2, 4 (n = 1000, as r04) and 5, 6, 7 (n = 500, as the audit), so every r04 number has an
  r07 partner.

**2026-10-05 — Pass 7 built: matched histories (paper direction, Stage 1 screen).**
Question: does answering earlier questions change later recall? Every query/answer token also updates a
recurrent state, so a "read" is a write. Design (`iota/history.py`): per item, a fixed fact prefix
(SET lines + distractors, exactly 512 tokens), a held-out target key, and a history region of exactly T
tokens before the same final query at the same absolute position:
- **neutral:** T distractor tokens
- **oracle:** n_prior other questions with correct answers
- **generated:** the same questions with the model's own greedy answers
- **reordered:** the oracle blocks permuted

Cells: 8/32/64 bindings × 0/3/7/15 prior questions (q < n), ≤ ~610 tokens total, so everything is
in-distribution. Metrics: final-answer greedy accuracy, true-answer log-prob, error-copies-a-history-value
rate, and paired Δ vs oracle with an item-bootstrap CI. Dense attention only appends on a question, the
hybrid partly overwrites and linear fully overwrites, so the three archs form a natural control ladder.
Tests check the invariants: identical prefix, length and final-query position; target never asked earlier;
reordered is a permutation; neutral has no questions; generated differs only inside answer spans.
`aggregate_seeds` reports per-seed Δ and how many seeds' CIs exclude 0. Decision rule (from the draft): if
oracle-clean histories don't hurt beyond matched filler, drop the "query writes damage memory" hypothesis.

**2026-10-05 — Correction: the GLA decay-gate init never took effect (found in the paper-draft audit).**
- `GatedLinearAttention.__init__` sets the gate bias to `decay_bias_init` (6.0 → γ ≈ 0.9975) with zero weight.
  `LMBackbone` then applies its generic init to *every* linear layer, which overwrites that with **bias 0 and
  random weight (γ = 0.5 at init)**. Confirmed by building the r04–r06 configs: every gate bias is 0.0.
- So **every linear and hybrid model in r01–r06 trained with γ₀ = 0.5**, not the configured 0.9975. The
  2026-06-19 entry's "decay-gate init fix" only ever reached the standalone layer that the unit test checks,
  never a full model. Whatever made GLA learn recall in June, it was not that init.
- The results stand as measurements, but must be described with the init they actually used. Configs and the
  paper's method section must not claim γ₀ ≈ 0.9975.
- **Fix, without rewriting history:** a new model key `legacy_gate_init`, defaulting to `true` (also when the key
  is absent), reproduces the historical behaviour bit-for-bit (verified: same seed → identical weights to old
  `main` for all three archs). `legacy_gate_init: false` applies the intended init. The checkpoint fingerprint
  treats a missing key as `true`, so r01–r06 checkpoints stay valid. Tests cover both paths.
- Planned ablation: retrain GLA and hybrid with `legacy_gate_init: false` (3 seeds) to measure whether γ₀
  changes the load/distance trade-off or the seed lottery.

**2026-10-05 — Audit evals for the paper, no retraining needed.**
- **Pass 5, joint load × distance grid:** {8, 32, 64, 128} bindings × {1024, 2048, 4096, 8192} tokens, with 8
  queries in every cell. Building it exposed a bookkeeping bias: `seq_len` budgets whitespace *words*, but numbers
  split into digit tokens, so more bindings mean more tokens (128 bindings at "1024" was ~1270 real tokens).
  Grid cells now regenerate until the true length is within ±11 tokens of target. (Pass 1's existing cells are
  unchanged and keep their recorded true lengths.)
- **Pass 6, free-running vs teacher-forced:** on Pass 1's prompts, the model's own answers stay in the context for
  later queries. Query 0 is identical under both protocols (tested); a model that memorised its data scores the
  same either way (tested).
- Notebook `PLAN="audit"` runs passes 5+6 on r04, r05, r06 in turn (wiping local checkpoints between runs).
  `aggregate_seeds` and `SUMMARY.md` tabulate both.
- Also verified for the draft: validation prompts, eval prompts and 60k sampled training prompts do not overlap
  (val∩eval = 0, train∩eval = 0).

**2026-10-05 — r06 plan B + the final three-seed figure (`figures/seeds/`).**
Pass 2 with three seeds: GLA recall **0.953 [0.92–0.99] at 8192**, 0.991 at 2048; transformer 0.111 / 0.010;
hybrid 0.316 / 0.012. Every run (r04, r05, r06) passed the sanity gate. `scripts/aggregate_seeds.py --runs r04
r05 r06` → `figures/seeds/` (committed): money_figure_seeds.png/pdf (mean, bands = seed range), SEEDS.md
(every per-seed value), aggregated CSVs.

**Final result (three seeds, ~2.67M params / 5 layers each):**
1. **Hybrid (2 of 5 attention layers) ≥ 0.97 recall at every load up to 128 bindings, in every seed**, at ~40%
   of dense decode memory/latency at 64k context.
2. **Linear vs dense cross over:** linear > dense up to 32 bindings in every seed; dense > linear at 128 in every
   seed (margin 0.01–0.13); 64 is the crossover zone.
3. **Length:** linear recall 0.95 at 12.8× training length in every seed; both RoPE-attention models collapse
   past ~1024.
4. **Decode cost:** linear keeps a constant 0.33 MB state at ~5.5 ms/token; dense keeps a 640 MB KV cache at
   56 ms/token at 64k context.

**Caveats:** single scale (~2.7M); the pure transformer plateaus at ~0.80–0.85 in-distribution (load-driven,
not key length, so a trainability observation at this scale); lr tuned at 4 layers; GLA still creeping up at
its 15000-step ceiling; the control's far-length behaviour (8192) is seed-dependent.

**2026-10-05 — r06 plan A (seed 2): with three seeds the capacity crossover is real.**
Gate passes (in-dist assoc: hybrid 1.00, GLA 0.946, transformer 0.797; control 1.00 for all).
Per-seed paired difference (GLA − transformer, per-query recall, same prompts):

| n_bindings | s0 | s1 | s2 | mean T / GLA / hybrid |
|---:|---:|---:|---:|---|
| 32 | +0.04 | +0.06 | +0.13 | 0.851 / 0.929 / 1.000 |
| 64 | −0.13 | +0.03 | −0.06 | 0.653 / 0.600 / 0.990 |
| 128 | −0.13 | −0.06 | −0.01 | 0.393 / 0.329 / 0.983 |

- **GLA > dense up to 32 bindings in every seed; dense > GLA at 128 in every seed (margin 0.01–0.13); 64 is
  the crossover zone (2 of 3 seeds favour dense).**
- **Hybrid ≥ 0.97 at every load in every seed.**
- **Control:** GLA ≥ 0.98 at 2048 in every seed vs ≤ 0.21 for both attention models; beyond that GLA varies
  (8192: 0.98 / 0.50 / 0.59).
- Pending: r06 plan B (pass 2), then the final three-seed figure.

**2026-10-05 — r05 plan B: recall length-generalisation holds on both seeds.**
Pass 2 (recall at 8 bindings), mean [range] over r04 + r05: GLA 0.991 [0.99–0.99] at 2048 and **0.970
[0.95–0.99] at 8192**; transformer 0.057 / 0.011, hybrid 0.278 / 0.013. Both RoPE models collapse past ~1024
in both seeds. The seed-dependence seen at 8192 (0.98 vs 0.50) is specific to the single-value *control*;
recall itself generalises in both seeds. Pass 4 repeats on seed 1. Decode cost is identical (architecture-only).

**2026-10-04 — r06 prepared (seed 2) + multi-seed figure.**
- `seed: 2` in all three configs: a third replicate (r04 = 0, r05 = 1, r06 = 2). Nothing else changes.
- `scripts/aggregate_seeds.py --runs r04 r05 r06` pulls each run's CSVs from `kaggle-results`, averages
  every eval cell across seeds, and draws the money figure with **bands = min–max across seeds**. The caption
  states the seed count per panel; decode cost is copied, not averaged (it is architecture-only). `SEEDS.md`
  lists every per-seed value next to the mean, so a disagreement is never hidden.
- Preview on r04 + r05: at 64 bindings the transformer [0.62–0.73] and GLA [0.49–0.75] bands overlap; the
  hybrid stays at [0.98–1.00].

**2026-10-04 — r05 plan A (seed-1 replicate of r04): seed variance is large; the headline must narrow.**

Paired with r04 (seed 0), same prompts, per-query recall:

| n_bindings | transformer s0 / s1 | gated_linear s0 / s1 | hybrid s0 / s1 |
|---:|---:|---:|---:|
| 16 | 0.945 / 0.949 | 0.964 / 0.983 | 1.00 / 1.00 |
| 32 | 0.842 / 0.871 | 0.882 / 0.935 | 1.00 / 1.00 |
| 64 | 0.620 / 0.728 | **0.489 / 0.754** | 0.997 / 0.982 |
| 128 | 0.347 / 0.512 | 0.222 / 0.456 | 0.990 / 0.973 |

Control vs length: GLA 1.00 / 0.98 at 2048 in both seeds, but 0.98 → **0.50** at 8192. Both attention models
collapse past ~1024 in both seeds (transformer at 1024: 0.955 / 0.214).

- **Seed swings reach 0.26 at high load** (GLA @ 64), bigger than the GLA-vs-dense gap. At 64 the order
  flips with the seed (s0: dense ahead by 0.13; s1: GLA ahead by 0.03).
- **Robust across both seeds:**
  - the hybrid holds ≥ 0.97 at every load
  - GLA ≥ dense up to 32 bindings
  - dense modestly ahead at 128
  - GLA ≫ attention at 2× training length
  - decode memory/latency (architecture-only, seed-independent)
- **Not robust:** "linear degrades faster than dense at 64", and "GLA length-generalises perfectly to 8192".
- Key-length (pass 4) pattern repeats: transformer ~10 points worse on 3-digit keys; GLA shows no 3-digit penalty.
- Next: a third seed (r06) to put a real spread on the 64/128 cells, and r05 plan B (pass 2) for paired length
  numbers. Decode cost does not need re-running (it depends on architecture only).

**2026-10-03 — r05 prepared: seed replicate of r04.** `seed: 1` in all three configs; nothing else changes.
The seed now picks the training-example stream as well as the weight init (before, every run read the same
examples, so a seed only changed the init). Seed 0 is byte-identical to before (tested), so r01–r04 stay
reproducible. The held-out eval set and every eval pass keep the same prompts, so r04 and r05 are paired.

**2026-10-03 — r04 pass 4 (key-length diagnostic): the key-resolution hypothesis is mostly rejected.**

| n_bindings | transformer 1 / 2 / 3-digit keys | gated_linear 1 / 2 / 3 | hybrid 1 / 2 / 3 |
|---:|---|---|---|
| 16 | 0.95 / 0.95 / 0.92 | 0.97 / 0.96 / 0.97 | 1.00 / 1.00 / 1.00 |
| 32 | 0.87 / 0.85 / 0.81 | 0.92 / 0.87 / 0.90 | 1.00 / 1.00 / 1.00 |
| 64 | 0.67 / 0.64 / 0.55 | 0.62 / 0.45 / 0.55 | 1.00 / 1.00 / 1.00 |

- 3-digit keys cost the transformer only 6–12 points. Even 1-digit keys, which the conv sees whole, fall
  from 0.95 → 0.67 with load, so its drop is genuinely load-driven, not a key-resolution artifact.
- GLA shows no 3-digit penalty; it is worst on 2-digit keys (70% of keys, the most look-alike neighbours).
  That is consistent with interference between similar keys in a fixed-size state (plausible, not proven).
- The hybrid is flat at ~1.00 for every key length and load.
- **Framing for the write-up:** the dense ceiling is a *trainability* observation, not a capability claim.
  At ~2.7M params and an identical budget, pure attention did not learn high-load recall fully; the hybrid
  did by step 4500. The literature shows attention *can* solve MQAR, so claim only what we measured.

**2026-10-03 — r04 plan B: the full four-panel figure. The first complete, defensible result.**

Decode (T4, batch 1; exact memory kept per sequence / median ms per token):

| context | transformer | hybrid | gated_linear |
|---:|---:|---:|---:|
| 1024 | 10.4 MB / 5.2 ms | 4.3 MB / 5.5 ms | 0.33 MB / 5.6 ms |
| 8192 | 80 MB / 8.2 ms | 32 MB / 7.0 ms | 0.33 MB / 5.5 ms |
| 65536 | 640 MB / 56 ms | 256 MB / 25 ms | 0.33 MB / 5.5 ms |

Below ~4k context every model sits at ~5 ms/token (per-step launch overhead dominates); above it the KV-cache
models grow linearly and GLA stays flat. Pass 2 confirms r03: GLA 0.95 at 8192, both RoPE models ~0.01.

**Headline (all models ~2.67M params / 5 layers, n=1000 per point):** gated linear attention matches dense up
to 32 bindings, then degrades faster (64: 0.49 vs 0.62; 128: 0.22 vs 0.35). A hybrid with 2 of 5 attention
layers holds ≥ 0.99 up to 128 bindings at ~40% of dense decode memory and ~45% of its per-token latency at
64k context. On the single-value control linear is never worse, it generalises to 12.8× its training length
where RoPE attention collapses, and it decodes with a constant 0.33 MB state, ~2000× smaller than dense's KV
cache at 64k context.

Pass 4 (key-length diagnostic) did not run (the notebook copy still had `--passes 2`); run it alone (~15 min).
Caveats for a write-up: single seed; lr tuned at 4 layers; GLA still creeping up at its 15000-step ceiling;
the pure transformer plateaus at ~0.81 in-distribution (pass 4 tests the key-resolution hypothesis).

**2026-10-03 — r04 plan A (depth/param-matched, 5 layers each): the size confound is gone; a clean
crossover at 32–64 bindings; the pure transformer still caps at ~0.81.**

| n_bindings | transformer r03 (4L) → r04 (5L) | gated_linear r03 → r04 | hybrid r04 |
|---:|---:|---:|---:|
| 8 | 0.979 → 0.975 | 0.985 → 0.989 | 1.000 |
| 16 | 0.952 → 0.945 | 0.958 → 0.964 | 1.000 |
| 32 | 0.875 → **0.842** | 0.866 → **0.882** | 1.000 |
| 64 | 0.736 → **0.620** | 0.591 → **0.489** | 0.997 |
| 128 | 0.521 → 0.347 | 0.255 → 0.222 | 0.990 |
| sanity (in-dist assoc) | 0.847 → 0.809 | 0.811 → 0.828 | 0.999 |

- **The hybrid's lead is architectural, not size:** a matched-size transformer (2.665M, 5 layers) is no
  better than the 4-layer one; the hybrid reaches 1.00 by step 4500.
- **Crossover:** GLA ≥ transformer up to 32 bindings (0.882 vs 0.842), transformer > GLA at 64 (0.62 vs
  0.49) and 128 (0.35 vs 0.22). Control: GLA 0.98–1.00 at every length; both RoPE models fail past ~1024.
- **Open:** the pure transformer plateaus at ~0.81–0.85 in-distribution at both sizes, while the
  literature has attention solving MQAR cleanly. Hypothesis: key resolution. Keys are 1–3 digits; a 4-tap
  conv cannot see a whole 3-digit key with its value, so partial matches collide more as more look-alike
  keys share the context. That looks like a capacity drop but isn't memory.
  **Test:** new pass 4 (`--passes 2,4`) splits Pass-1 recall by key digit count. It needs no retraining and
  runs with r04 plan B.

**2026-10-02 — Decode benchmark (fills the BUILD_PLAN §6 prefill/decode gap).**
- Every mixer now has a one-token `step` (attention: preallocated KV cache + RoPE at position t; GLA: one
  update of the (S, z) state; both: a rolling buffer for the short conv), plus `init_decode_cache` /
  `decode_step` on every model. No new weights or buffers, so existing checkpoints load unchanged. A test
  checks that token-by-token decoding reproduces the full forward to 1e-5 for all archs, with and without
  the conv (measured: ≤ 3e-7).
- `run_decode_profile` → `decode_profile.csv`: the exact bytes each model must keep, and the median ms per
  generated token, at context 128 … 65536 (synthetic context; cost depends on size, not contents). It runs
  inside the profile stage, so r04 plan B picks it up.
- CPU numbers (5-layer configs): at 32768 context, transformer 320 MB of KV cache, hybrid 128 MB (2 attention
  layers), **GLA 0.33 MB at every length**.
- Figure: panels C/D are now decode memory and decode latency (the old prefill panel is the fallback, and
  its numbers stay in SUMMARY.md).

**2026-10-02 — r03 plan B: length generalisation is the strongest result; the cost panel does not measure
what the thesis needs.**

Pass 2, recall at n_bindings = 8 vs length (trained ≤ 640 tokens):

| tokens | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|
| transformer | 0.980 | 0.953 | **0.242** | 0.015 | 0.010 |
| gated_linear | 0.988 | 0.987 | **0.985** | 0.972 | **0.942** |
| hybrid | 1.000 | 0.996 | **0.384** | 0.026 | 0.010 |

- **GLA keeps ~0.94–0.99 recall out to 12.8× its training length;** both RoPE-attention models collapse
  between 1024 and 2048 tokens. Same pattern as the Pass-3 control.
- **The cost panel (forward pass, batch 1) does not show "linear is cheaper".** VRAM is nearly identical
  (8192 tokens: 105 / 90 / 103 MB), because SDPA's memory-efficient kernel never materialises the T×T matrix.
  Latency favours dense (72 vs 313 ms), because dense uses a fused CUDA kernel and our GLA is a pure-PyTorch
  chunk loop. This measures *implementations*, not architectures. Linear attention's real advantage is
  **decode**: a constant-size state vs a KV cache that grows with context. BUILD_PLAN §6 asked for
  prefill and decode separately, and we only measure prefill. That is a known gap, now visible.

**2026-10-02 — r04 prepared: depth/param-matched.** Transformer and GLA go from 4 → 5 layers (2.665M / 2.670M
vs hybrid 2.668M). Data, conv, lr (tuned at 4 layers in r03), schedule and seed are unchanged, so depth/size
is the only difference from r03.

**2026-10-02 — r03 plan A: the first run to pass the sanity gate. A real (modest) linear-vs-dense gap, a
dominant hybrid, and a clean length result.**
Training (T4): hybrid hit 1.00 by step 6000 and stopped at 10000; the transformer **plateaued at ~0.84
recall from step 3000 to 14000**; GLA climbed slowly to 0.83 and was still creeping up (+0.002 per 1000
steps) when it hit the 15000 ceiling. Sanity (in-distribution): assoc 1.00 / 0.85 / 0.81
(hybrid / transformer / GLA), control 1.00 for all → gate passes.

Pass 1, capacity (per-query, n=1000, CI ≈ ±0.01):

| n_bindings | transformer | gated_linear | hybrid |
|---:|---:|---:|---:|
| 2 / 8 / 16 | 0.998 / 0.979 / 0.952 | 0.998 / 0.985 / 0.958 | 1.00 / 1.00 / 1.00 |
| 32 | 0.875 | 0.866 | 1.00 |
| 64 | **0.736** | **0.591** | 0.996 |
| 128 (extrapolated) | **0.521** | **0.255** | 0.989 |

Pass 3, control (state_track) vs length: **GLA 1.00 at every length up to 8192.** The transformer and hybrid
(RoPE attention) are 1.00 up to 512, then 0.83 / 0.77 at 1024, ~0.08 at 2048, ~0.01–0.2 beyond. They fail
past ~1.6× the 640-token training length.

What this supports:
- **Linear ≈ dense up to 32 bindings, then linear degrades faster** (−0.15 at 64, −0.27 at 128). That is the
  predicted direction, but a modest gap.
- **The hybrid (2 of 5 layers attention) beats everything at every load.**
- **The control rules out "linear is just worse":** on single-value memory, linear is never worse, and it is
  far better at length extrapolation, where RoPE attention collapses.

What it does NOT yet support, the open confound:
- **The dense baseline is weaker than the hybrid** (0.85 vs 1.00 in-distribution) **and smaller** (4 layers,
  2.14M params vs 5 layers, 2.67M). "Hybrid recovers dense-level accuracy" needs a param- and depth-matched
  comparison before it is a claim. The transformer's flat plateau (3000 → 14000) says more steps won't fix it.

**2026-10-02 — r03 lr probe (with short conv): the transformer is fixed; the recipe is locked.**

| arch | lr 7.5e-4 (assoc / state) | lr 1.5e-3 | chosen |
|---|---|---|---|
| transformer | 0.82 / 1.00 | **0.83 / 1.00** | 1.5e-3 |
| hybrid | **1.00 / 1.00** (step 3000) | 1.00 / 1.00 (step 3500) | 7.5e-4 (tie → reached 1.0 first) |
| gated_linear | 0.08 / 1.00 | **0.23 / 1.00** | 1.5e-3 |

- **The short conv fixed the dense baseline:** transformer recall went from 0.18 (r02, no conv) to 0.83 at the
  same budget. GLA also improved (0.07 → 0.23). The hybrid was already at 1.00 and still is.
- **The control is learned by all three at every lr.**
- **Recipe for plan A, identical protocol for all three:** the chosen lr, grad_clip 1.0, easy 1000 / ramp
  2000 (the probe's schedule), and one common 15000-step ceiling with plateau early-stop. This replaces the
  per-arch leftover schedules from earlier fixes.
- GLA's pooled recall (0.23) is dominated by high-load examples (up to 64 bindings, 16 queries). Whether that
  is a capacity limit or slow learning is exactly what Pass 1's per-n_bindings curve will show.

**2026-10-01 — Decision (option 1): short conv on for all three, re-tune as r03.**
- `short_conv: 4` in every sweep config (all mixers: attention and GLA). This is a scope change: the
  contender is now "gated linear attention + short conv" (the standard modern design), not "pure" linear.
  It is the same for all three, so the comparison stays fair.
- The checkpoint fingerprint now covers every model key, not just the curriculum, so a no-conv checkpoint
  can never be silently reused (tested).
- lr grid → {7.5e-4, 1.5e-3}: 3e-3 lost for every arch in r02. New run id **r03** (fresh HF repo), so the
  r02 no-conv probe stays a clean record. CPU smoke with conv passes end to end; 64 tests pass.

**2026-10-01 — r02 lr probe (Kaggle T4, 3 h): the new control works; the pure transformer still can't learn recall.**

| arch | lr 7.5e-4 (assoc / state) | lr 1.5e-3 | lr 3e-3 |
|---|---|---|---|
| transformer | 0.10 / 1.00 | **0.18 / 0.99** | 0.02 / 0.68 |
| hybrid | **1.00 / 1.00** (by step 3000) | 1.00 / 1.00 | 0.05 / 0.95 |
| gated_linear | **0.07 / 1.00** | 0.04 / 1.00 | 0.02 / 1.00 |

- **The overwrite control is learned by all three** (GLA 1.00 at every lr). It is now a real control, and the
  "linear can't forget" risk did not materialise.
- **lr 3e-3 is worst for every arch**, which drops it from the grid.
- **The transformer has the r01 signature again.** Easy-phase loss reaches 0.10 (it learns 2-binding
  recall), then jumps to about 1.0–1.4 once length and load ramp up and stays there. The hybrid, with the
  *same* attention layers plus GLA layers in front, learns everything by step 3000.
  Hypothesis: multi-digit keys (`1 0 0`) need neighbouring tokens fused before attention can match them;
  GLA layers supply that local mixing and pure attention has to discover it through RoPE alone.
- **CPU test of the hypothesis** (d128, 2 layers, identical 3000-step budget): adding a 4-tap short causal
  conv (`short_conv: 4`, the Based/Mamba/Zoology ingredient) took transformer recall from 0.16 → **0.73** at
  step 1000 and 0.26 (final, no conv) → **0.83** by step 1500. `short_conv` now exists for every mixer
  (default off, causality-tested).
- GLA's recall stays low at 4000 steps. Whether that is slow learning or a real capacity limit can only be
  read from the per-n_bindings breakdown in Pass 1 after full training.

**2026-09-30 — r02 design: fix the three r01 flaws (approved), CPU-validated.**
- **Control → overwrite.** `state_track` now uses `ops_kinds: [set]` (`x = 88`): hold one value across
  distance and keep the latest, with no arithmetic. CPU probe (d128, 2 layers): transformer 0.01 → **1.00**
  on the control. Risk to watch: overwriting the same key needs a *learned forget* in linear attention. If
  GLA fails this control while acing recall, fall back to single-binding recall as the control.
- **Keys → random + shuffled** from [0,128). There is no counting shortcut, and every eval key has been
  seen in training. The CPU transformer's recall climbs steadily (0.14 → 0.32 by step 4000): harder
  (multi-digit key matching), not stuck.
- **Ceilings → n_bindings ≤ 64, n_queries ≤ 16.** The capacity pass is in-distribution to 64; only 128
  (~870 tok) extrapolates.
- **LR probe** (`run_all --stage tune`, notebook `PLAN="tune"`): every arch × lr {7.5e-4, 1.5e-3, 3e-3},
  identical 4000-step budget, grad_clip 1.0 for all (the transformer's 0.5 was a one-off). This yields
  `tune.csv`, from which each sweep config's lr is set. Estimated at ~3–3.5 h on a T4.
- The small CPU GLA learned nothing in 3000 steps (neither task). That fits its known slow start and is
  not informative; the full-size GPU probe decides.
- Pipeline smoke (with the tune stage) passes end to end on CPU; 62 tests pass; Phase 2 gate 10,000/10,000.

**2026-09-30 — r01 plan A: the pipeline works; the experiment design still has three flaws.**
Trained on a Kaggle T4 (hybrid 79 min, transformer 70 min, GLA 111 min). Sanity gate (in-distribution, n=500):

| model | assoc per-query | state (control) per-query |
|---|---:|---:|
| hybrid | 0.988 | 0.016 |
| transformer | **0.300** | 0.004 |
| gated_linear | 1.000 | 0.008 |

1. **The control is not a control.** `state_track` never rose above chance for *any* model, even in the
   easy phase (2 ops). The task asks for chained multi-digit modular arithmetic done silently
   (`10 − 22 + 54 mod 97 = 42`, digits split), which is an arithmetic test, not a state-holding test.
   So it cannot show "linear ≈ dense on single-slot memory".
2. **The dense baseline is broken, not beaten.** Transformer loss jumped from 0.35 to about 1.3 when the
   difficulty ramp started and never recovered. Its Pass-1 per-query accuracy is ≈2/n_bindings at every
   load (0.58, 0.29, 0.13, 0.065 at nb = 4, 8, 16, 32), the signature of picking among the bound values
   without doing the key→value lookup. The hybrid has the same attention layers and learned fine, so this
   is optimisation (recipe or grad_clip 0.5), not architecture.
3. **Pass 1 past 16 bindings measures extrapolation, not capacity.** Keys are always `0..n-1` in order,
   so "GET k" can be solved by counting to the k-th SET line. Training never sees keys ≥ 16 or more than
   6 queries. Both GLA *and* the full-attention hybrid fall off the same cliff right at the training edge
   (nb 16 → 32: 0.99 → 0.41 and 0.96 → 0.44). If it were state capacity, the hybrid would hold. GLA stores
   16 bindings perfectly, so its real capacity limit has not been reached yet.

No figure from r01. Plan B (length + cost) was not run: it would measure a broken baseline.

**2026-09-30 — Kaggle → GitHub link, fresh-run prep.**
- `scripts/sync_results.py`: after every stage (and after each model in training), the
  run's CSVs, run jsons, logs, figure and an auto-generated `SUMMARY.md` are committed to
  the `kaggle-results` branch. Kaggle and Claude's sandbox can both reach GitHub, while
  Claude cannot reach Kaggle or the HF Hub, so GitHub is the shared channel.
- `run_all --smoke`: the whole pipeline in minutes, into `experiments/smoke/`. It fails
  loudly if the GitHub link is broken.
- New `sanity` stage writes `sanity_indist.csv`, the per-mode gate.
- Fixed: Session B's plot stage dropped Session A's panels. Kaggle wipes the disk
  between sessions, and the CSVs were pushed to HF but never pulled back.
- Fixed: an eval OOM at batch 32 was recorded as an architecture result. The batch now
  halves down to 1 first.
- Profiling now matches the spec: 3 warmups, median of 5 synced runs.
- New notebook `notebooks/kaggle_train.ipynb` (the old one was a Phase-2 stub).
- 59 CPU tests pass; the Phase 2 data gate passes (10,000/10,000).

**2026-07-24 — Raise ceilings, resumable driver, figure + profiling.**
The capacity pass evaluates to 128 bindings / 16 queries, but models trained on ≤8 / ≤3.
A 16× extrapolation risked flattening all three models and erasing the crossover.
Raised to ≤16 bindings / ≤6 queries. Added `run_all.py`, which detects stale checkpoints
trained on an old curriculum. Built `plot.py`, `profile.py`, and the cluster-bootstrap CI
for the per-query metric.

**2026-07-16 — The inverted sweep (the big lesson).**
The first full sweep showed *linear beating the transformer*. The cause was a confound.
Recall with 128 bindings needs about 773 tokens, but models trained only to 256 tokens
and the capacity pass ran at 512. So attention models failed on **length extrapolation**
before capacity ever mattered. Fixes:
- train to seq 640 and hold the capacity pass at seq 256
- the `state_track` control had been **at chance the whole time**, hidden by the pooled
  metric; the trainer now reports and early-stops on the balanced per-mode mean

**2026-07-10 → 07-13 — Transformer instability.**
The transformer crashed at the difficulty ramp (0.486 → 0.156). Lowering lr to 1.2e-3
stopped the crash but plateaued at 0.59. The fix was lr 1.5e-3 with grad_clip 0.5. Also:
eval loads from weights and config if the run json is lost, and there is an
in-distribution sanity script.

**2026-06-20 — The sweep curriculum didn't train.**
The first GPU run left all three models at about 1%. The easy §0 gate had not covered
the full curriculum. Three causes:
- modular multiplication in the control (unlearnable at 2M params)
- a hard query/answer layout
- lr too high for the ramp

Fixes: an additive-only control, interleaved MQAR, an easy phase followed by a ramp, and
per-query early-stop. GLA needs lr 3e-3 and a long easy phase (it learns 3–5× slower), and
patience only counts after the ramp.

**2026-06-19 — Phases 3–5 + the §0 gate.**
- Tokenizer (vocab 99) and three models (2.1 / 2.1 / 2.7M params).
- The transformer reached 98.8% on easy recall.
- The gate: all three learn easy recall (0.95 / 0.94 / 1.00).
- Two real GLA bugs found: a backward NaN from `0*inf`, and a decay gate initialised so
  low it forgot everything.

**2026-06-18 — Phases 0–2.** Scaffold, DSL generator, independent oracle + verifier.
10,000/10,000 agreement.

## Known gaps / open questions

- ~~Cost panel is forward-pass only~~ → fixed: decode benchmark (2026-10-02).
- **One seed per model.** CIs cover eval sampling, not training variance. If the crossover
  is marginal, run a second seed before claiming it.
- **Per-arch lr differs** (GLA 3e-3 vs 1.5e-3). This is allowed by the fairness rule, but
  we need to state how each was tuned.
- **GLA gate init** (2026-10-05): every r01–r06 run used γ₀ = 0.5, not the configured 0.9975; ablation = r07: the configured init collapses recall (2026-10-07).
- **Phase 9 (Gradio demo)** not started. It waits for a trustworthy figure.
