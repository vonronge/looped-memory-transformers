# Results

> **Audit & Re-Evaluation Notice (2026-11-27):** Prior to the 2026-11-27 fixes, 1-hop late-session questions in `loopmem/data.py` were dealt in a deterministic stride-4 order (`i % 4`) without shuffling, allowing models with un-frozen late-session memory writes (`CB`, `CC`) to answer by question-slot position rather than entity lookup (`shuf-entity 5-8` matching `sessions 5-8`). In addition, non-Sleep memory writes used pre-loop `x0 + pre` instead of post-loop `x0 + loop_out`, `Sleep N` ran `N - 1` offline loops with `usage_deflect=True` on `Sleep-B`, `N_FACTS` was set to 200 while presenting 100, and 2-hop asked 12-13 late questions per session instead of 25. Every pre-fix score below is explicitly labeled `pre-fix, uses question-order shortcut`, and every checkpoint on disk has been re-evaluated on the fixed shuffled-question data generator with `shuf-entity 5-8` (`recall_58_shuf`) and `entity-bound 5-8` (`recall_58 - recall_58_shuf`) shown beside every recall column.

## Pass rule (written before training)

We evaluate two matched flavors on the identical world stream and fixed step budget:

- **Vanilla (`A, B, C, D, REF`)**: Looped transformer with continuous dense 1,024-slot `PermanentMemory` (no sparse associative-memory tables).
- **Chocolate (`CA, CB, CC, CD, CREF`)**: Looped transformer incorporating a Tensor-Core sparse associative-memory table inside every LLM block (`InLLMSparseAssocTable`) plus a 1,024-slot Multi-Head Kanerva `SparseAssociativeMemory` across sessions.

Within each flavor, the permanent-memory looped arm (`B` or `CB`) passes only if all of these hold:

1. On the 3-seed average, it beats its matched `A`, `C`, and `D` controls on sessions 5-8 recall by at least 10 points.
2. All 3 of its seeds beat the best other arm in that flavor.
3. Its sessions 5-8 recall is clearly above chance.
4. A bootstrap 95% interval over the 500 test episodes for (`B` minus best other arm) is above zero.

A flavor is VOID, not a win, if its `A` or `D` control is clearly above chance on sessions 5-8 (a leak), or if any control fails to learn in-context questions (`recall_14 <= 20%`). The L-sweep is descriptive only.

Chance is 1 / 240 attribute tokens = 0.4167%.

## Compute per arm (test L=4, typical session length 180)

| arm | flavor | layer passes per token | memory reads per token | approx FLOPs per token |
| --- | --- | --- | --- | --- |
| A | vanilla | 12 | 0 | 104,795,136 |
| B | vanilla | 12 | 4 | 104,027,272 |
| C | vanilla | 6 | 4 | 57,527,944 |
| D | vanilla | 12 | 4 | 104,027,272 |
| REF | vanilla | 12 | 4 | 104,027,272 |
| CA | chocolate | 12 | 0 | 104,795,136 |
| CB | chocolate | 12 | 4 | 101,659,784 |
| CC | chocolate | 6 | 4 | 53,390,984 |
| CD | chocolate | 12 | 4 | 101,659,784 |
| CREF | chocolate | 12 | 4 | 101,659,784 |

## Completed runs (`runs/*_seed*`, locked 8,000-step suite)

| folder | arm | flavor | seed | sessions 1-4 recall | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 recall | shuf-entity 5-8 | entity-bound 5-8 | steps | training minutes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/A_seed0` | A | vanilla | 0 | 100.00% | 0.43% | 0.45% | 0.45% | +0.00% | 8000 | 38.1 |
| `runs/CA_seed0` | CA | chocolate | 0 | 100.00% | 0.42% | 0.46% | 0.46% | +0.00% | 8000 | 56.0 |
| `runs/B_seed0` | B | vanilla | 0 | 100.00% | 86.80% | 11.78% | 1.38% | +10.40% | 8000 | 60.3 |
| `runs/CB_seed0` | CB | chocolate | 0 | 99.99% | 75.63% | 1.38% | 1.37% | +0.01% | 8000 | 70.6 |
| `runs/C_seed0` | C | vanilla | 0 | 100.00% | 39.25% | 1.92% | 1.68% | +0.24% | 8000 | 46.8 |
| `runs/CC_seed0` | CC | chocolate | 0 | 100.00% | 100.00% | 1.42% | 1.42% | +0.00% | 8000 | 48.1 |
| `runs/D_seed0` | D | vanilla | 0 | 100.00% | 0.42% | 0.45% | 0.45% | +0.00% | 8000 | 56.3 |
| `runs/CD_seed0` | CD | chocolate | 0 | 100.00% | 0.43% | 0.45% | 0.45% | +0.00% | 8000 | 68.2 |
| `runs/REF_seed0` | REF | vanilla | 0 | 100.00% | 100.00% | 68.70% | 0.77% | +67.93% | 8000 | 99.8 |
| `runs/CREF_seed0` | CREF | chocolate | 0 | 100.00% | 100.00% | 3.03% | 1.41% | +1.62% | 8000 | 126.4 |
| `runs/A_seed1` | A | vanilla | 1 | 100.00% | 0.43% | 0.45% | 0.45% | +0.00% | 8000 | 37.7 |
| `runs/CA_seed1` | CA | chocolate | 1 | 100.00% | 0.43% | 0.46% | 0.44% | +0.02% | 8000 | 55.6 |
| `runs/B_seed1` | B | vanilla | 1 | 100.00% | 76.79% | 1.40% | 1.41% | -0.01% | 8000 | 60.2 |
| `runs/CB_seed1` | CB | chocolate | 1 | 100.00% | 20.34% | 3.42% | 3.42% | +0.01% | 8000 | 69.9 |
| `runs/C_seed1` | C | vanilla | 1 | 100.00% | 95.08% | 63.77% | 0.78% | +62.99% | 8000 | 46.8 |
| `runs/CC_seed1` | CC | chocolate | 1 | 100.00% | 100.00% | 1.42% | 1.42% | +0.00% | 8000 | 48.0 |
| `runs/D_seed1` | D | vanilla | 1 | 100.00% | 0.43% | 0.45% | 0.45% | -0.00% | 8000 | 55.9 |
| `runs/CD_seed1` | CD | chocolate | 1 | 100.00% | 0.43% | 0.45% | 0.45% | +0.00% | 8000 | 67.5 |
| `runs/A_seed2` | A | vanilla | 2 | 100.00% | 0.43% | 0.45% | 0.45% | +0.00% | 8000 | 37.7 |
| `runs/CA_seed2` | CA | chocolate | 2 | 100.00% | 0.43% | 0.45% | 0.45% | +0.00% | 8000 | 55.3 |
| `runs/B_seed2` | B | vanilla | 2 | 100.00% | 11.44% | 5.09% | 2.14% | +2.95% | 8000 | 60.2 |
| `runs/CB_seed2` | CB | chocolate | 2 | 100.00% | 67.89% | 1.53% | 1.52% | +0.01% | 8000 | 70.4 |
| `runs/C_seed2` | C | vanilla | 2 | 100.00% | 73.49% | 4.95% | 1.35% | +3.60% | 8000 | 3.3 |
| `runs/CC_seed2` | CC | chocolate | 2 | 100.00% | 100.00% | 1.43% | 1.43% | -0.01% | 8000 | 13.8 |
| `runs/D_seed2` | D | vanilla | 2 | 100.00% | 0.43% | 0.45% | 0.45% | +0.00% | 8000 | 56.7 |
| `runs/CD_seed2` | CD | chocolate | 2 | 100.00% | 0.42% | 0.45% | 0.45% | +0.00% | 8000 | 69.0 |

_Note: `C` seed 2 (`3.3` min) and `CC` seed 2 (`13.8` min) were paused and resumed near the end of 8,000 steps before cumulative `elapsed_sec` checkpoint tracking was added; their full wall times matched seeds 0-1 (~47-48 min)._

## 3-seed averages & Pass / Fail / Void

### Vanilla (no sparse associative-memory table)

- A: sessions 1-4 100.00%, pre-fix 5-8 0.43% (pre-fix, uses question-order shortcut), sessions 5-8 0.45%, shuf-entity 5-8 0.45%, entity-bound 5-8 +0.00%
- B: sessions 1-4 100.00%, pre-fix 5-8 58.35% (pre-fix, uses question-order shortcut), sessions 5-8 6.09%, shuf-entity 5-8 1.64%, entity-bound 5-8 +4.45%
- C: sessions 1-4 100.00%, pre-fix 5-8 69.27% (pre-fix, uses question-order shortcut), sessions 5-8 23.55%, shuf-entity 5-8 1.27%, entity-bound 5-8 +22.28%
- D: sessions 1-4 100.00%, pre-fix 5-8 0.43% (pre-fix, uses question-order shortcut), sessions 5-8 0.45%, shuf-entity 5-8 0.45%, entity-bound 5-8 -0.00%
- REF (seed 0, ceiling): sessions 1-4 100.00%, pre-fix 5-8 100.00% (pre-fix, uses question-order shortcut), sessions 5-8 68.70%, shuf-entity 5-8 0.77%, entity-bound 5-8 +67.93%
- Chance: 0.42%

- Best other arm on sessions 5-8: C at 23.55% (shuf-entity 5-8 1.27%)
- B minus A/C/D (3-seed mean): A +5.64 points, C -17.46 points, D +5.64 points
- All 3 B seeds beat the best other arm: False
- B above chance: True (B 6.09%, chance 0.42%)
- Bootstrap 95% interval for (B - C) over 500 test episodes: [-17.62, -17.30] points (mean -17.46)
**FAIL.** B did not beat every other arm by 10 points on the 3-seed average; not every B seed beat the best other arm; the bootstrap interval was not entirely above zero.

### Chocolate (with in-LLM + cross-session sparse associative-memory tables)

- CA: sessions 1-4 100.00%, pre-fix 5-8 0.42% (pre-fix, uses question-order shortcut), sessions 5-8 0.46%, shuf-entity 5-8 0.45%, entity-bound 5-8 +0.01%
- CB: sessions 1-4 100.00%, pre-fix 5-8 54.62% (pre-fix, uses question-order shortcut), sessions 5-8 2.11%, shuf-entity 5-8 2.10%, entity-bound 5-8 +0.01%
- CC: sessions 1-4 100.00%, pre-fix 5-8 100.00% (pre-fix, uses question-order shortcut), sessions 5-8 1.42%, shuf-entity 5-8 1.43%, entity-bound 5-8 -0.00%
- CD: sessions 1-4 100.00%, pre-fix 5-8 0.42% (pre-fix, uses question-order shortcut), sessions 5-8 0.45%, shuf-entity 5-8 0.45%, entity-bound 5-8 +0.00%
- CREF (seed 0, ceiling): sessions 1-4 100.00%, pre-fix 5-8 100.00% (pre-fix, uses question-order shortcut), sessions 5-8 3.03%, shuf-entity 5-8 1.41%, entity-bound 5-8 +1.62%
- Chance: 0.42%

- Best other arm on sessions 5-8: CC at 1.42% (shuf-entity 5-8 1.43%)
- CB minus CA/CC/CD (3-seed mean): CA +1.65 points, CC +0.69 points, CD +1.66 points
- All 3 CB seeds beat the best other arm: False
- CB above chance: False (CB 2.11%, chance 0.42%)
- Bootstrap 95% interval for (CB - CC) over 500 test episodes: [0.61, 0.76] points (mean 0.69)
**FAIL.** CB did not beat every other arm by 10 points on the 3-seed average; not every CB seed beat the best other arm; CB was not clearly above chance.

### Chocolate (`CB`) vs Vanilla (`B`) head-to-head

- Pre-fix 3-seed mean sessions 5-8 recall (pre-fix, uses question-order shortcut): Chocolate `CB` 54.62% vs Vanilla `B` 58.35%
- Re-evaluated 3-seed mean sessions 5-8 recall: Chocolate `CB` 2.11% (shuf-entity 5-8 2.10%) vs Vanilla `B` 6.09% (shuf-entity 5-8 1.64%) (-3.98 points)
- Bootstrap 95% interval for (`CB` - `B`) over 500 test episodes: [-4.09, -3.87] points (mean -3.98)

## Loop-depth sweep (sessions 5-8 recall, 3-seed mean)

- Vanilla `B` (pre-fix, uses question-order shortcut): L=1: 54.95%, L=2: 57.80%, L=4: 58.35%, L=6: 58.15%, L=8: 57.70%
- Vanilla `B` re-evaluated (L=4 shuf-entity 5-8: 1.64%): L=1: 6.14%, L=2: 6.19%, L=4: 6.09%, L=6: 6.03%, L=8: 5.99%
- Chocolate `CB` (pre-fix, uses question-order shortcut): L=1: 32.62%, L=2: 53.59%, L=4: 54.62%, L=6: 54.57%, L=8: 54.20%
- Chocolate `CB` re-evaluated (L=4 shuf-entity 5-8: 2.10%): L=1: 2.17%, L=2: 2.13%, L=4: 2.11%, L=6: 2.09%, L=8: 2.09%

## Stage 1: WSD Checkpoint Rescue (`runs/extend/`, 8k -> 14000, skipped, moved to 84M/Colab)

Continues the 3 late-grokking 8k checkpoints (`CB s1`, `B s2`, `C s0`) with a 200-step linear re-warmup (`1e-5 -> 3.5e-4`), flat WSD plateau, and late cosine decay.

Not run / pending: CB seed 1, B seed 2, C seed 0.

## Stage 2: v2 Memory-Aware Write + Loop-Step Emb (`runs/v2_12k/`, 12000 steps WSD, skipped, moved to 84M/Colab)

Fresh random init with v2 looped architecture (`prelude[0] -> mem_read -> prelude[1] -> pre` plus `loop_step` embeddings) and WSD schedule, plus `CD s0` leak check.

Not run / pending: CD seed 0, CB seed 0, B seed 0, CB seed 1, B seed 1, CB seed 2, B seed 2.

## Stage 3: ~83.7M Scaling Pilot (`runs/scale_84m/`, `d=768, slots=2048`, 1-hop)

3.2x parameter / 4x slot-capacity pilot (`16` sparse heads x `128` slots x `d_v=48`, `512`-entry in-LLM tables, `--v2`, WSD). Pre-fix checkpoints trained before `write_src` and late-question shuffle fixes; see `shuf-entity 5-8` and `entity-bound 5-8` alongside recall.

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/scale_84m/CB_seed0` | CB | chocolate | 0 | 83.7M | 7.00% | 100.00% | 0.52% | 0.61% | -0.08% | 0.71% / 0.67% / 0.52% / 0.51% | 10000 | 225.8 |
| `runs/scale_84m/B_seed0` | B | vanilla | 0 | 83.7M | 4.38% | 63.30% | 1.11% | 1.11% | +0.00% | 1.04% / 1.08% / 1.11% / 1.01% | 10000 | 281.9 |

## Stage 4: Cross-Session 2-Hop Pilot, Un-Bridged (`runs/multihop_pilot/`, `--hops 2`, 25.8M)

Cold-start 2-hop composition (`E1 -> E2` in session $i$, `E2 -> Attr` in session $j \neq i$, `QUERY E1 -> Attr` in S5-S8) trained with late-session `memory.write` enabled (`9.62%-11.12%` pre-fix, uses question-order shortcut and late-write multiset elimination; re-evaluated `4.56%-5.43%` with `-0.04%` to `+0.00%` entity binding). _Note: `CB` seed 0 had two concurrent processes race on `ckpt_latest.pt` before per-run `flock` locking was added._

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/multihop_pilot/CD_seed0` | CD | chocolate | 0 | 25.7M | 99.99% | 0.35% | 0.36% | 0.35% | +0.00% | n/a | 3000 | 44.1 |
| `runs/multihop_pilot/CB_seed0` | CB | chocolate | 0 | 25.7M | 100.00% | 9.62% | 4.94% | 4.94% | +0.00% | 4.70% / 4.93% / 4.94% / 4.74% | 10000 | 181.3 |
| `runs/multihop_pilot/CC_seed0` | CC | chocolate | 0 | 25.7M | 100.00% | 11.12% | 5.43% | 5.47% | -0.03% | n/a | 10000 | 90.3 |
| `runs/multihop_pilot/B_seed0` | B | vanilla | 0 | 25.9M | 100.00% | 10.70% | 4.56% | 4.60% | -0.04% | 4.51% / 4.64% / 4.56% / 4.62% | 10000 | 120.9 |

## Stage 4b: Cross-Session 2-Hop v3 Pilot, From Scratch (`runs/multihop_v3/`, 25.8M)

Cold-start 2-hop runs with `--freeze-late-writes --aux-1hop --no-usage-deflect` on 25.8M (`CD s0` 3k leak check + `CB s0` 10k WSD).

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/multihop_v3/CD_seed0` | CD | chocolate | 0 | 25.7M | 100.00% | 0.40% | 0.41% | 0.41% | +0.01% | n/a | 3000 | 24.3 |
| `runs/multihop_v3/CB_seed0` | CB | chocolate | 0 | 25.7M | 15.27% | 4.41% | 4.46% | 4.43% | +0.03% | 3.79% / 4.37% / 4.46% / 4.31% | 10000 | 79.8 |

Not run / pending: CC seed 0, B seed 0.

## Stage 4c: Cross-Session 2-Hop v3, Stage-2 Bridge Warm-Start (`runs/multihop_v3_2stage/`, 8k -> 12k)

Warm-started from 8k 1-hop checkpoints (`B_seed0`, `CB_seed0`) to 12k steps with `--hops 2 --aux-1hop --freeze-late-writes`.

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/multihop_v3_2stage/B_seed0` | B | vanilla | 0 | 25.9M | 100.00% | 3.84% | 3.75% | 1.70% | +2.05% | 1.10% / 3.18% / 3.75% / 3.68% | 12000 | 26.3 |
| `runs/multihop_v3_2stage/CB_seed0` | CB | chocolate | 0 | 25.7M | 100.00% | 4.62% | 4.80% | 4.80% | -0.00% | 4.76% / 4.80% / 4.80% / 4.72% | 12000 | 32.1 |

## Stage 4d: Cross-Session 2-Hop v3, Extended Stage-2 Bridge (`runs/multihop_v3_2stage_20k/`, 12k -> 20k)

Continued `multihop_v3_2stage/B_seed0` from 12k to 20k steps with `--hops 2 --aux-1hop --freeze-late-writes` (single seed 0).

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/multihop_v3_2stage_20k/B_seed0` | B | vanilla | 0 | 25.9M | 100.00% | 9.70% | 10.02% | 0.91% | +9.11% | 0.86% / 11.09% / 10.02% / 7.63% | 20000 | 78.1 |

## Stage 4e: Cross-Session 2-Hop v3, Stage-3 Pure 2-Hop Fine-Tune (`runs/multihop_v3_3stage/`, 20k -> 24k)

Continued `multihop_v3_2stage_20k/B_seed0` from 20k to 24k steps on pure 2-hop (`--hops 2 --freeze-late-writes`, without `--aux-1hop`). Tested on seed 0 only (`CB_seed0` did not grok in Stage 4b/4c).

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/multihop_v3_3stage/B_seed0` | B | vanilla | 0 | 25.9M | 100.00% | 25.34% | 29.28% | 2.23% | +27.05% | 15.22% / 29.43% / 29.28% / 29.25% | 24000 | 104.1 |

## Cloud 84M: 1-Hop Sweep (`runs/cloud_84m_1hop/`, `d=768, slots=2048`, 20k WSD)

Colab L4 83.7M 1-hop sweep (`--v2`, `--lr 3.5e-4`, `--compile`). Pre-fix checkpoints trained with deterministic stride-4 late question order; `CC` seed 0 was preempted at step 9,900 with no checkpoint pulled.

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/cloud_84m_1hop/CD_seed0` | CD | chocolate | 0 | 83.7M | 6.44% | 0.37% | 0.34% | 0.35% | -0.01% | n/a | 4000 | 85.6 |
| `runs/cloud_84m_1hop/CB_seed0` | CB | chocolate | 0 | 83.7M | 1.31% | 100.00% | 0.85% | 0.87% | -0.02% | 0.85% / 0.90% / 0.85% / 0.72% | 20000 | 441.5 |

Interrupted mid-run (preempted before `DONE`, no checkpoint pulled): `runs/cloud_84m_1hop/CC_seed0` (CC seed 0, step 9900/20000, pre-fix last val 1-4 100.00% / 5-8 100.00%, uses question-order shortcut, shuf-entity 5-8 n/a, no checkpoint saved).

Not run / pending: B seed 0, CB seed 1, CC seed 1, B seed 1, CB seed 2, CC seed 2, B seed 2.

## Cloud 84M: 2-Hop Sweep, Un-Bridged (`runs/cloud_84m_2hop/`, `d=768, slots=2048`, 20k WSD)

Colab L4 83.7M cold-start 2-hop runs prior to `--freeze-late-writes --aux-1hop` (`10.32%-10.60%` pre-fix, uses question-order shortcut and late-write multiset elimination; re-evaluated `3.28%-3.82%` with `-0.02%` entity binding). `B` seed 0 was preempted at step 5,000 with no checkpoint pulled.

| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/cloud_84m_2hop/CD_seed0` | CD | chocolate | 0 | 83.7M | 3.86% | 0.38% | 0.37% | 0.36% | +0.01% | n/a | 4000 | 82.7 |
| `runs/cloud_84m_2hop/CB_seed0` | CB | chocolate | 0 | 83.7M | 4.83% | 10.60% | 3.82% | 3.84% | -0.02% | 3.85% / 3.86% / 3.82% / 4.00% | 20000 | 416.5 |
| `runs/cloud_84m_2hop/CC_seed0` | CC | chocolate | 0 | 83.7M | 6.54% | 10.32% | 3.28% | 3.31% | -0.02% | n/a | 20000 | 275.9 |

Interrupted mid-run (preempted before `DONE`, no checkpoint pulled): `runs/cloud_84m_2hop/B_seed0` (B seed 0, step 5000/20000, pre-fix last val 1-4 5.39% / 5-8 0.39%, uses question-order shortcut, shuf-entity 5-8 n/a, no checkpoint saved).

Not run / pending: CB seed 1, CC seed 1, B seed 1, CB seed 2, CC seed 2, B seed 2.

## Parked Experiment: Offline Sleep Consolidation (`runs/sleep/`, 16000 steps vs `B`/`CB` 16k reruns)

Optional arm based on Lee, McLeish, Goldstein, Fanti (*"Do Language Models Need Sleep?"*, arXiv:2605.26099): Wake reads facts and answers questions with **1 pass** of `core` (`L_wake = 1`); after each fact batch (no new input), Sleep runs $N \in \{1, 2, 4, 8\}$ offline consolidation loops over the stored context writing into permanent memory before clearing context completely. Note: existing checkpoints in `runs/sleep/` were trained prior to Fixes 1-4 (when Sleep `N` ran `N - 1` offline loops, `Sleep-B` still had `usage_deflect=True`, and late questions used the stride-4 order shortcut); both pre-fix numbers (labeled `pre-fix, uses question-order shortcut`) and post-fix shuffled-question re-evaluations are shown side by side.

| folder | arm | flavor | sleep N | seed | wake 1-4 | old facts (S1-S3) | by origin batch (B1 / B2 / B3 / B4) | B1 survival (+0->+3 batches) | pre-fix 5-8 (pre-fix, uses question-order shortcut) | held-out 5-8 | shuf-entity 5-8 | entity-bound 5-8 | peak VRAM | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/sleep/Sleep-B_N1_seed0` | Sleep-B | vanilla | 1 | 0 | 100.00% | 0.47% | 0.47% / 0.47% / 0.48% / 0.64% | 0.45% -> 0.50% -> 0.49% -> 0.49% | 1.16% | 0.52% | 0.54% | -0.03% | 1.44 GB | 16000 | 61.6 |
| `runs/sleep/Sleep-CB_N1_seed0` | Sleep-CB | chocolate | 1 | 0 | 100.00% | 4.29% | 4.20% / 4.33% / 4.35% / 4.05% | 5.81% -> 4.80% -> 4.48% -> 4.29% | 96.04% | 4.23% | 1.44% | +2.80% | 1.25 GB | 16000 | 90.3 |
| `runs/sleep/Sleep-B_N2_seed0` | Sleep-B | vanilla | 2 | 0 | 100.00% | 29.19% | 25.45% / 31.20% / 30.91% / 24.15% | 63.16% -> 35.52% -> 27.19% -> 24.78% | 90.52% | 27.93% | 1.11% | +26.82% | 1.88 GB | 16000 | 85.3 |
| `runs/sleep/Sleep-CB_N2_seed0` | Sleep-CB | chocolate | 2 | 0 | 100.00% | 9.87% | 10.35% / 9.33% / 9.94% / 9.82% | 24.30% -> 17.92% -> 14.20% -> 10.26% | 99.88% | 9.86% | 1.33% | +8.53% | 1.59 GB | 16000 | 157.4 |
| `runs/sleep/Sleep-B_N4_seed0` | Sleep-B | vanilla | 4 | 0 | 100.00% | 3.78% | 4.12% / 4.06% / 3.15% / 2.60% | 4.23% -> 3.73% -> 4.02% -> 3.98% | 79.16% | 3.48% | 1.47% | +2.01% | 2.76 GB | 16000 | 132.5 |
| `runs/sleep/Sleep-CB_N4_seed0` | Sleep-CB | chocolate | 4 | 0 | 100.00% | 5.48% | 5.94% / 5.28% / 5.22% / 5.26% | 8.56% -> 7.05% -> 6.04% -> 5.85% | 97.17% | 5.42% | 1.22% | +4.21% | 2.28 GB | 16000 | 177.4 |
| `runs/sleep/Sleep-B_N8_seed0` | Sleep-B | vanilla | 8 | 0 | 100.00% | 12.80% | 9.96% / 12.82% / 15.62% / 13.30% | 8.70% -> 8.96% -> 8.94% -> 8.93% | 91.60% | 12.93% | 1.31% | +11.61% | 4.51 GB | 16000 | 226.8 |
| `runs/sleep/Sleep-CB_N8_seed0` | Sleep-CB | chocolate | 8 | 0 | 100.00% | 99.96% | 99.94% / 99.97% / 99.97% / 99.98% | 100.00% -> 100.00% -> 99.98% -> 99.96% | 99.98% | 99.96% | 0.40% | +99.56% | 3.66 GB | 16000 | 272.1 |
| `runs/sleep/Sleep-B_N1_seed1` | Sleep-B | vanilla | 1 | 1 | 100.00% | 3.34% | 3.89% / 2.94% / 3.19% / 3.13% | 5.48% -> 5.41% -> 4.27% -> 4.24% | 78.36% | 3.29% | 1.37% | +1.92% | 1.44 GB | 16000 | 230.3 |
| `runs/sleep/Sleep-CB_N1_seed1` | Sleep-CB | chocolate | 1 | 1 | 100.00% | 7.35% | 7.78% / 6.69% / 7.58% / 6.49% | 17.73% -> 12.68% -> 10.01% -> 7.20% | 99.14% | 7.14% | 1.34% | +5.79% | 1.24 GB | 16000 | 276.4 |
| `runs/sleep/Sleep-B_N2_seed1` | Sleep-B | vanilla | 2 | 1 | 100.00% | 4.28% | 3.88% / 4.01% / 4.95% / 4.78% | 6.02% -> 4.59% -> 4.28% -> 4.29% | 83.07% | 4.41% | 1.31% | +3.09% | 1.88 GB | 16000 | 297.7 |
| `runs/sleep/Sleep-CB_N2_seed1` | Sleep-CB | chocolate | 2 | 1 | 100.00% | 4.43% | 4.43% / 4.39% / 4.46% / 4.18% | 8.39% -> 5.03% -> 4.51% -> 4.34% | 95.11% | 4.37% | 1.40% | +2.97% | 1.59 GB | 16000 | 328.7 |
| `runs/sleep/Sleep-B_N4_seed1` | Sleep-B | vanilla | 4 | 1 | 100.00% | 7.85% | 7.93% / 6.78% / 8.83% / 7.77% | 14.18% -> 10.67% -> 7.90% -> 7.53% | 97.79% | 7.83% | 1.35% | +6.48% | 2.75 GB | 16000 | 329.0 |
| `runs/sleep/Sleep-CB_N4_seed1` | Sleep-CB | chocolate | 4 | 1 | 100.00% | 4.38% | 4.46% / 4.35% / 4.32% / 4.22% | 6.46% -> 4.41% -> 4.44% -> 4.38% | 97.27% | 4.34% | 1.40% | +2.93% | 2.28 GB | 16000 | 426.2 |
| `runs/sleep/Sleep-B_N8_seed1` | Sleep-B | vanilla | 8 | 1 | 99.99% | 1.49% | 1.57% / 1.58% / 1.30% / 1.39% | 2.23% -> 1.38% -> 1.53% -> 1.54% | 18.30% | 1.46% | 1.44% | +0.02% | 4.51 GB | 16000 | 389.3 |
| `runs/sleep/Sleep-CB_N8_seed1` | Sleep-CB | chocolate | 8 | 1 | 100.00% | 5.45% | 5.46% / 5.44% / 5.45% / 5.43% | 8.00% -> 6.57% -> 5.66% -> 5.18% | 98.81% | 5.44% | 1.40% | +4.04% | 3.65 GB | 16000 | 636.4 |
| `runs/sleep/Sleep-B_N1_seed2` | Sleep-B | vanilla | 1 | 2 | 100.00% | 2.47% | 3.32% / 1.61% / 2.49% / 2.78% | 4.49% -> 4.59% -> 4.02% -> 3.99% | 56.70% | 2.55% | 1.38% | +1.16% | 1.44 GB | 16000 | 229.7 |
| `runs/sleep/Sleep-CB_N1_seed2` | Sleep-CB | chocolate | 1 | 2 | 100.00% | 99.06% | 99.25% / 98.68% / 99.25% / 97.86% | 100.00% -> 99.98% -> 99.83% -> 99.18% | 100.00% | 98.76% | 0.41% | +98.35% | 1.32 GB | 16000 | 389.5 |
| `runs/sleep/Sleep-B_N2_seed2` | Sleep-B | vanilla | 2 | 2 | 100.00% | 10.05% | 7.90% / 11.22% / 11.03% / 9.26% | 13.31% -> 10.97% -> 10.58% -> 10.18% | 84.17% | 9.86% | 1.39% | +8.47% | 1.88 GB | 16000 | 296.2 |
| `runs/sleep/Sleep-CB_N2_seed2` | Sleep-CB | chocolate | 2 | 2 | 100.00% | 4.85% | 4.94% / 4.74% / 4.86% / 4.75% | 5.52% -> 5.18% -> 5.11% -> 4.93% | 96.11% | 4.83% | 1.33% | +3.50% | 1.69 GB | 16000 | 436.2 |
| `runs/sleep/Sleep-B_N4_seed2` | Sleep-B | vanilla | 4 | 2 | 100.00% | 46.27% | 26.38% / 56.98% / 55.45% / 53.86% | 28.59% -> 27.44% -> 26.71% -> 26.30% | 81.13% | 48.17% | 0.93% | +47.24% | 2.75 GB | 16000 | 325.0 |
| `runs/sleep/Sleep-CB_N4_seed2` | Sleep-CB | chocolate | 4 | 2 | 100.00% | 99.77% | 99.67% / 99.85% / 99.78% / 99.72% | 100.00% -> 99.98% -> 99.82% -> 99.68% | 100.00% | 99.76% | 0.41% | +99.35% | 2.28 GB | 16000 | 428.7 |
| `runs/sleep/Sleep-B_N8_seed2` | Sleep-B | vanilla | 8 | 2 | 100.00% | 27.89% | 24.94% / 24.70% / 34.04% / 34.98% | 25.18% -> 24.17% -> 23.97% -> 23.96% | 81.06% | 29.67% | 1.08% | +28.59% | 4.51 GB | 16000 | 410.8 |
| `runs/sleep/Sleep-CB_N8_seed2` | Sleep-CB | chocolate | 8 | 2 | 100.00% | 5.60% | 5.61% / 5.59% / 5.60% / 5.47% | 8.22% -> 7.34% -> 6.66% -> 5.72% | 96.86% | 5.57% | 1.30% | +4.27% | 3.65 GB | 16000 | 637.1 |

- **Sleep-B N=1 (N=1 control)** (3-seed mean): pre-fix 5-8 45.41% (pre-fix, uses question-order shortcut), held-out 5-8 2.12%, shuf-entity 5-8 1.10%, entity-bound 5-8 +1.02%, old facts (S1-S3) 2.10%, max peak VRAM 1.44 GB
- **Sleep-B N=2** (3-seed mean): pre-fix 5-8 85.92% (pre-fix, uses question-order shortcut), held-out 5-8 14.06%, shuf-entity 5-8 1.27%, entity-bound 5-8 +12.79%, old facts (S1-S3) 14.51%, max peak VRAM 1.88 GB
- **Sleep-B N=4** (3-seed mean): pre-fix 5-8 86.03% (pre-fix, uses question-order shortcut), held-out 5-8 19.83%, shuf-entity 5-8 1.25%, entity-bound 5-8 +18.58%, old facts (S1-S3) 19.30%, max peak VRAM 2.76 GB
- **Sleep-B N=8** (3-seed mean): pre-fix 5-8 63.66% (pre-fix, uses question-order shortcut), held-out 5-8 14.68%, shuf-entity 5-8 1.28%, entity-bound 5-8 +13.41%, old facts (S1-S3) 14.06%, max peak VRAM 4.51 GB
- **Sleep-CB N=1 (N=1 control)** (3-seed mean): pre-fix 5-8 98.39% (pre-fix, uses question-order shortcut), held-out 5-8 36.71%, shuf-entity 5-8 1.06%, entity-bound 5-8 +35.65%, old facts (S1-S3) 36.90%, max peak VRAM 1.32 GB
- **Sleep-CB N=2** (3-seed mean): pre-fix 5-8 97.03% (pre-fix, uses question-order shortcut), held-out 5-8 6.35%, shuf-entity 5-8 1.35%, entity-bound 5-8 +5.00%, old facts (S1-S3) 6.38%, max peak VRAM 1.69 GB
- **Sleep-CB N=4** (3-seed mean): pre-fix 5-8 98.15% (pre-fix, uses question-order shortcut), held-out 5-8 36.51%, shuf-entity 5-8 1.01%, entity-bound 5-8 +35.50%, old facts (S1-S3) 36.54%, max peak VRAM 2.28 GB
- **Sleep-CB N=8** (3-seed mean): pre-fix 5-8 98.55% (pre-fix, uses question-order shortcut), held-out 5-8 36.99%, shuf-entity 5-8 1.03%, entity-bound 5-8 +35.96%, old facts (S1-S3) 37.00%, max peak VRAM 3.66 GB

## Post-fix Sleep Consolidation Suite (`runs/sleep_v2/`, 16000 steps)

Clean 24-run rerun of Sleep-B / Sleep-CB at current `master` (shuffled late questions in train & eval, exact $N$ offline sleep loops, `usage_deflect=False` on `Sleep-B`, `N_FACTS=100`). Does not overwrite `runs/sleep/`.

| folder | arm | flavor | sleep N | seed | wake 1-4 | old facts (S1-S3) | by origin batch (B1 / B2 / B3 / B4) | B1 survival (+0->+3 batches) | held-out 5-8 | shuf-entity 5-8 | entity-bound 5-8 | peak VRAM | steps | min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `runs/sleep_v2/Sleep-B_N1_seed0` | Sleep-B | vanilla | 1 | 0 | 100.00% | 71.18% | 71.06% / 70.93% / 71.54% / 71.48% | 94.78% -> 86.38% -> 78.92% -> 70.58% | 71.25% | 0.67% | +70.58% | 1.64 GB | 16000 | 281.1 |
| `runs/sleep_v2/Sleep-CB_N1_seed0` | Sleep-CB | chocolate | 1 | 0 | 100.00% | 4.73% | 5.04% / 4.63% / 4.51% / 5.09% | 25.89% -> 8.06% -> 6.33% -> 4.90% | 4.82% | 2.42% | +2.40% | 1.50 GB | 16000 | 322.5 |
| `runs/sleep_v2/Sleep-B_N2_seed0` | Sleep-B | vanilla | 2 | 0 | 100.00% | 83.30% | 82.70% / 83.15% / 84.04% / 83.31% | 98.10% -> 93.51% -> 88.53% -> 83.03% | 83.30% | 0.64% | +82.67% | 2.08 GB | 16000 | 329.2 |
| `runs/sleep_v2/Sleep-CB_N2_seed0` | Sleep-CB | chocolate | 2 | 0 | 100.00% | 100.00% | 100.00% / 100.00% / 100.00% / 100.00% | 100.00% -> 100.00% -> 100.00% -> 100.00% | 100.00% | 0.40% | +99.60% | 1.84 GB | 16000 | 373.5 |
| `runs/sleep_v2/Sleep-B_N4_seed0` | Sleep-B | vanilla | 4 | 0 | 100.00% | 94.48% | 94.04% / 94.93% / 94.46% / 94.66% | 86.88% -> 90.82% -> 94.09% -> 93.80% | 94.52% | 0.52% | +94.00% | 2.96 GB | 16000 | 434.0 |
| `runs/sleep_v2/Sleep-CB_N4_seed0` | Sleep-CB | chocolate | 4 | 0 | 100.00% | 100.00% | 100.00% / 100.00% / 100.00% / 100.00% | 100.00% -> 100.00% -> 100.00% -> 100.00% | 100.00% | 0.40% | +99.60% | 2.53 GB | 16000 | 475.9 |
| `runs/sleep_v2/Sleep-B_N8_seed0` | Sleep-B | vanilla | 8 | 0 | 100.00% | 19.34% | 19.31% / 19.34% / 19.37% / 21.40% | 35.42% -> 30.05% -> 23.48% -> 19.38% | 19.86% | 1.35% | +18.51% | 4.71 GB | 16000 | 641.7 |
| `runs/sleep_v2/Sleep-CB_N8_seed0` | Sleep-CB | chocolate | 8 | 0 | 100.00% | 3.27% | 3.61% / 3.04% / 3.17% / 3.24% | 15.88% -> 5.68% -> 4.12% -> 3.56% | 3.26% | 3.25% | +0.02% | 3.91 GB | 16000 | 685.4 |
| `runs/sleep_v2/Sleep-B_N1_seed1` | Sleep-B | vanilla | 1 | 1 | 100.00% | 0.69% | 0.69% / 0.72% / 0.66% / 0.67% | 0.80% -> 0.78% -> 0.72% -> 0.67% | 0.69% | 0.72% | -0.04% | 1.64 GB | 16000 | 279.2 |
| `runs/sleep_v2/Sleep-CB_N1_seed1` | Sleep-CB | chocolate | 1 | 1 | 100.00% | 4.75% | 5.07% / 4.54% / 4.62% / 4.91% | 25.25% -> 7.94% -> 6.42% -> 5.37% | 4.79% | 2.53% | +2.26% | 1.50 GB | 16000 | 323.5 |
| `runs/sleep_v2/Sleep-B_N2_seed1` | Sleep-B | vanilla | 2 | 1 | 100.00% | 3.43% | 3.42% / 3.33% / 3.54% / 3.58% | 3.73% -> 3.62% -> 3.52% -> 3.47% | 3.47% | 0.49% | +2.98% | 2.08 GB | 16000 | 337.8 |
| `runs/sleep_v2/Sleep-CB_N2_seed1` | Sleep-CB | chocolate | 2 | 1 | 100.00% | 100.00% | 100.00% / 100.00% / 100.00% / 99.99% | 100.00% -> 100.00% -> 100.00% -> 100.00% | 100.00% | 0.40% | +99.60% | 1.84 GB | 16000 | 374.1 |
| `runs/sleep_v2/Sleep-B_N4_seed1` | Sleep-B | vanilla | 4 | 1 | 100.00% | 1.22% | 1.26% / 1.21% / 1.20% / 1.18% | 1.36% -> 1.27% -> 1.25% -> 1.25% | 1.21% | 0.45% | +0.77% | 2.96 GB | 16000 | 438.3 |
| `runs/sleep_v2/Sleep-CB_N4_seed1` | Sleep-CB | chocolate | 4 | 1 | 100.00% | 99.98% | 99.98% / 99.98% / 99.98% / 99.98% | 100.00% -> 100.00% -> 99.98% -> 99.98% | 99.98% | 0.40% | +99.58% | 2.53 GB | 16000 | 474.2 |
| `runs/sleep_v2/Sleep-B_N8_seed1` | Sleep-B | vanilla | 8 | 1 | 100.00% | 1.15% | 1.26% / 1.14% / 1.04% / 1.02% | 1.62% -> 1.47% -> 1.38% -> 1.28% | 1.12% | 1.13% | -0.01% | 4.71 GB | 16000 | 625.4 |
| `runs/sleep_v2/Sleep-CB_N8_seed1` | Sleep-CB | chocolate | 8 | 1 | 100.00% | 1.31% | 1.46% / 1.22% / 1.26% / 1.34% | 2.33% -> 1.94% -> 1.64% -> 1.42% | 1.32% | 1.33% | -0.01% | 3.91 GB | 16000 | 668.7 |
| `runs/sleep_v2/Sleep-B_N1_seed2` | Sleep-B | vanilla | 1 | 2 | 100.00% | 0.67% | 0.62% / 0.65% / 0.75% / 0.70% | 0.70% -> 0.67% -> 0.63% -> 0.60% | 0.68% | 0.67% | +0.01% | 1.64 GB | 16000 | 278.8 |
| `runs/sleep_v2/Sleep-CB_N1_seed2` | Sleep-CB | chocolate | 1 | 2 | 100.00% | 100.00% | 100.00% / 100.00% / 100.00% / 100.00% | 100.00% -> 100.00% -> 100.00% -> 100.00% | 100.00% | 0.40% | +99.60% | 1.50 GB | 16000 | 324.6 |
| `runs/sleep_v2/Sleep-B_N2_seed2` | Sleep-B | vanilla | 2 | 2 | 100.00% | 72.10% | 71.71% / 72.38% / 72.20% / 73.31% | 97.42% -> 90.18% -> 81.21% -> 71.38% | 72.40% | 0.74% | +71.66% | 2.08 GB | 16000 | 336.6 |
| `runs/sleep_v2/Sleep-CB_N2_seed2` | Sleep-CB | chocolate | 2 | 2 | 100.00% | 100.00% | 100.00% / 100.00% / 100.00% / 100.00% | 100.00% -> 100.00% -> 100.00% -> 100.00% | 100.00% | 0.40% | +99.60% | 1.84 GB | 16000 | 377.0 |
| `runs/sleep_v2/Sleep-B_N4_seed2` | Sleep-B | vanilla | 4 | 2 | 100.00% | 2.58% | 2.67% / 2.74% / 2.34% / 2.80% | 14.14% -> 3.99% -> 3.51% -> 2.81% | 2.64% | 2.65% | -0.01% | 2.96 GB | 16000 | 373.6 |
| `runs/sleep_v2/Sleep-CB_N4_seed2` | Sleep-CB | chocolate | 4 | 2 | 100.00% | 100.00% | 100.00% / 100.00% / 100.00% / 100.00% | 100.00% -> 100.00% -> 100.00% -> 100.00% | 100.00% | 0.40% | +99.60% | 2.53 GB | 16000 | 427.5 |
| `runs/sleep_v2/Sleep-B_N8_seed2` | Sleep-B | vanilla | 8 | 2 | 100.00% | 0.65% | 0.58% / 0.70% / 0.69% / 0.64% | 0.66% -> 0.65% -> 0.59% -> 0.56% | 0.65% | 0.66% | -0.01% | 4.71 GB | 16000 | 447.8 |

- **Sleep-B N=1 (N=1 control)** (3-seed mean ± std): held-out 5-8 24.21% ± 40.74, shuf-entity 5-8 0.69% ± 0.03, entity-bound 5-8 23.52% ± 40.76, old facts (S1-S3) 24.18% ± 40.70, B1 survival 32.09% ± 54.29 -> 29.27% ± 49.45 -> 26.76% ± 45.17 -> 23.95% ± 40.38, peak VRAM 1.64 ± 0.00 GB
- **Sleep-B N=2** (3-seed mean ± std): held-out 5-8 53.06% ± 43.29, shuf-entity 5-8 0.62% ± 0.13, entity-bound 5-8 52.44% ± 43.18, old facts (S1-S3) 52.94% ± 43.24, B1 survival 66.42% ± 54.29 -> 62.44% ± 50.97 -> 57.75% ± 47.11 -> 52.63% ± 42.97, peak VRAM 2.08 ± 0.00 GB
- **Sleep-B N=4** (3-seed mean ± std): held-out 5-8 32.79% ± 53.47, shuf-entity 5-8 1.21% ± 1.25, entity-bound 5-8 31.59% ± 54.05, old facts (S1-S3) 32.76% ± 53.45, B1 survival 34.13% ± 46.13 -> 32.03% ± 50.93 -> 32.95% ± 52.96 -> 32.62% ± 52.99, peak VRAM 2.96 ± 0.00 GB
- **Sleep-B N=8** (3-seed mean ± std): held-out 5-8 7.21% ± 10.96, shuf-entity 5-8 1.05% ± 0.35, entity-bound 5-8 6.16% ± 10.69, old facts (S1-S3) 7.05% ± 10.65, B1 survival 12.57% ± 19.80 -> 10.72% ± 16.74 -> 8.48% ± 12.99 -> 7.07% ± 10.66, peak VRAM 4.71 ± 0.00 GB
- **Sleep-CB N=1 (N=1 control)** (3-seed mean ± std): held-out 5-8 36.54% ± 54.96, shuf-entity 5-8 1.78% ± 1.20, entity-bound 5-8 34.75% ± 56.16, old facts (S1-S3) 36.49% ± 55.00, B1 survival 50.38% ± 42.97 -> 38.67% ± 53.12 -> 37.58% ± 54.05 -> 36.75% ± 54.77, peak VRAM 1.50 ± 0.00 GB
- **Sleep-CB N=2** (3-seed mean ± std): held-out 5-8 100.00% ± 0.00, shuf-entity 5-8 0.40% ± 0.00, entity-bound 5-8 99.60% ± 0.00, old facts (S1-S3) 100.00% ± 0.00, B1 survival 100.00% ± 0.00 -> 100.00% ± 0.00 -> 100.00% ± 0.00 -> 100.00% ± 0.00, peak VRAM 1.84 ± 0.00 GB
- **Sleep-CB N=4** (3-seed mean ± std): held-out 5-8 99.99% ± 0.01, shuf-entity 5-8 0.40% ± 0.00, entity-bound 5-8 99.59% ± 0.01, old facts (S1-S3) 99.99% ± 0.01, B1 survival 100.00% ± 0.00 -> 100.00% ± 0.00 -> 99.99% ± 0.01 -> 99.99% ± 0.01, peak VRAM 2.53 ± 0.00 GB

In progress / paused: `runs/sleep_v2/Sleep-CB_N8_seed2` (Sleep-CB N=8 seed 2, step 11400/16000, last val 1-4 100.00% / 5-8 1.35%, shuf-entity 5-8 1.36%).

