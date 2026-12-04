# Looped Memory Transformers: Kanerva Sparse Consolidation, Offline Sleep, and Shortcut-Free Evaluation

Official PyTorch implementation, shortcut-falsification test suite, complete run telemetry (`metrics.json` and `train.log` across all 67 pre-fix and 24 post-fix runs), deterministic metric verifier, and LaTeX manuscript accompanying the `cs.LG` paper:

> **Persistent Cross-Session Memory in Looped Transformers: Offline Sleep Consolidation, Kanerva Sparsity, and Shortcut-Free Evaluation**  
> Frederick von Rönge (2026)  
> ORCID: [0009-0001-5768-2140](https://orcid.org/0009-0001-5768-2140) | Website: [https://frederick.vonronge.com](https://frederick.vonronge.com)

---

## Overview

Bridging transient in-context attention and persistent state across disjoint sessions (where all KV caches, short-convolution states, and positional indices reset to zero at every session boundary) exposes both **methodological evaluation traps** and **dynamical consolidation bottlenecks**:

1. **Zero-Binding Shortcut Taxonomy & 67-Checkpoint Forensic Audit (`Proposition 1` & `Proposition 2`):**
   - **1-Hop Stride-4 Tape Shortcut (`Proposition 1`):** Deterministic stride-4 query schedules paired with active late-session memory writes allow sparse memory models to act as position-indexed tape recorders, collapsing from `54.6%-100.0%` to `0.5%-2.1%` when query order is shuffled (`0.00%` entity binding).
   - **2-Hop Multinomial Attribute-Bag Elimination Ceilings (`Proposition 2`):** Exact dynamic-programming Bayes bounds for entity-blind attribute-bag memorization (`4.54%` static multiset mode, `5.57%` within-session teacher-forced elimination under frozen late writes, and `11.39%` cross-session elimination under active late writes).
   - **Causal-Prefix-Free Cross-Session Entity Swap (`recall_{58,xswap}`):** Swaps queried entities across disjoint late sessions (`S5 <-> S6`, `S7 <-> S8`) so zero true target entities appear anywhere in the causal self-attention prefix.
2. **Wake-Sleep Phase Separation in Dense vs. Multi-Head Kanerva Sparse Memory (`Sleep-B` vs. `Sleep-CB`):**
   - **Online Wake (`L_wake = 1`):** Processes every session in a single shared-core pass (`6` block passes, `1` memory read), cutting wake query FLOPs/token by `51.1%` relative to online `L = 4` looped baselines.
   - **Offline Sleep (`N in {1, 2, 4, 8}` input-free loops after fact sessions `S1-S4`):** Before wiping transient context, executes `N` consolidation loops reading and repairing permanent slot collisions.
   - **Inverted-U Consolidation Plateau & Zero Retroactive Interference:** Parameter-matched (`25.72M` vs. `25.87M`) multi-head straight-through top-2 Kanerva sparse memory (`Sleep-CB`, `192 KiB` persistent state, `16x` smaller than `3.00 MiB` dense Hopfield-softmax `Sleep-B`) consolidates on `1/3` seeds at `N = 1` (`36.54%` mean), **`3/3` seeds at both `N = 2` (`100.00%` mean) and `N = 4` (`99.99%` mean)** (`6/6` seeds across `N in {2, 4}`, `0.44%` entity-swapped, `100.00%` Batch-1 survival after three subsequent 25-fact batches, `1.84 GB` peak VRAM, `27.2%` fewer episode FLOPs/token), and collapses at `N = 8` (`0/3` grokked, `1.98%` mean).
3. **Exploratory Cross-Session 2-Hop Readout Sweep:**
   - On a 3-stage curriculum (`dense arm B, seed 0`) with `L`-invariant pre-loop early writes, pure test-time readout looping (`L = 1 -> 2`) doubles cross-session 2-hop recall from `15.22%` to `29.43%` (`xswap = 2.32%`) symmetrically across forward (`15.15% -> 30.84%`) and reverse (`15.30% -> 28.02%`) temporal chain orders.

---

## Repository Layout

- `loopmem/`: Standalone PyTorch implementation of looped transformers (`2` prelude + `2` weight-tied core + `2` coda blocks, causal `k=3` depthwise short convolutions + RoPE), dense `PermanentMemory` ("Vanilla": `A, B, C, D, REF, Sleep-B`), token-local `InLLMSparseAssocTable` + external Multi-Head Kanerva `SparseAssociativeMemory` ("Chocolate": `CA, CB, CC, CD, CREF, Sleep-CB`), procedural 1-hop and 2-hop multi-session worlds, and shortcut-free evaluation controls.
- `tests/`: 29 CPU unit tests verifying strict cross-session KV/conv/position isolation, episode-seeded query randomization across 1,000 episodes, post-loop memory-write core gradients, parameter matching (`<= 0.55%` spread), and FLOP accounting.
- `runs/`: Complete `metrics.json` and `train.log` telemetry across all 67 pre-fix audit runs (`runs/*_seed*`, `runs/scale_84m/`, `runs/cloud_84m_*/`, `runs/multihop_*/`, `runs/sleep/`) and all 24 post-fix consolidation runs (`runs/sleep_v2/`).
- `verify_paper_metrics.py` & `verified_metrics.json`: Deterministic verification of exact Proposition 2 multinomial DP bounds, model parameter/state/FLOP tables, cross-session entity-swap (`xswap`) controls, and 2-hop forward/reverse chain stratification.
- `generate_figures.py`: Generates the three native `6.5 in` (`Type 42`, Okabe-Ito colorblind-safe) vector PDF figures in `paper/figures/`.
- `paper/`: Camera-ready LaTeX source (`main.tex`, `arxiv_cslg.sty`, `references.bib`), vector figures, and compiled `main.pdf`.

---

## Quickstart

```bash
pip install torch numpy matplotlib

# 1. Run all 29 CPU unit tests (causality, session isolation, anti-shortcut shuffling, FLOPs)
python -m unittest discover -s tests -p 'test_*.py' -v

# 2. Recompute exact Proposition 2 DP bounds, model parameter counts, state sizes, and FLOPs/token
python verify_paper_metrics.py

# 3. Regenerate all 3 vector PDF figures in paper/figures/
python generate_figures.py
```

### Training Post-Fix Offline Sleep Consolidation (`Sleep-CB` / `Sleep-B`)

```bash
# Train Kanerva sparse Sleep-CB at N = 2 offline consolidation loops (16,000 steps, ~1.84 GB VRAM)
python -m loopmem.train --arm Sleep-CB --n-sleep-loops 2 --seed 0 \
  --max-steps 16000 --freeze-late-writes --subdir sleep_v2

# Train matched post-fix single-write control (N = 1)
python -m loopmem.train --arm Sleep-CB --n-sleep-loops 1 --seed 0 \
  --max-steps 16000 --freeze-late-writes --subdir sleep_v2

# Train dense Hopfield-softmax Sleep-B at N = 2 (usage deflection disabled)
python -m loopmem.train --arm Sleep-B --n-sleep-loops 2 --seed 0 \
  --max-steps 16000 --freeze-late-writes --no-usage-deflect --subdir sleep_v2
```

---

## Citation

```bibtex
@article{vonronge2026loopedmemory,
  title   = {Persistent Cross-Session Memory in Looped Transformers: Offline Sleep Consolidation, Kanerva Sparsity, and Shortcut-Free Evaluation},
  author  = {von R{\"o}nge, Frederick},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
