# attnoracle: is attention-mass the right objective for KV eviction?

*Pre-registered before any result. Committed first.*

The attention output at query i is `o_i = Σ_j w_ij v_j`, with `w_ij = softmax_j(q_i·k_j/√d)`. Token j's
contribution to that output **vector** is `w_ij v_j`, whose magnitude is `w_ij·‖v_j‖` — attention
weight **times value norm**, not the weight alone. Yet essentially the entire KV-cache-eviction
literature scores token importance by attention **weight/mass only**: H2O (accumulated attention
scores), SnapKV (pooled attention weights), Quest (upper-bound attention scores), StreamingLLM (keep
sink + recent window), PyramidKV, Scissorhands, FastGen. Separately, the attention-sink / massive-
activation line shows sink tokens carry enormous mass but function as an attention "no-op."

**The exact gap:** nobody has, per head and layer, brute-forced the TRUE optimal K-subset that
minimizes reconstruction error of the actual attention **output**, measured how far the mass heuristic
is from that optimum, tested whether the missing `w_ij·‖v_j‖` term is the cause, or whether sink
tokens are systematically over-retained by mass. This study does, with an exact oracle.

## Ground-truth anchor (positive control, run first)

Hook every layer with `attn_implementation="eager"`; capture per-head attention weights `w` and value
vectors `v` (per KV-head, GQA groups expanded); recompute `o_i = Σ_j w_ij v_j` and assert it matches
the model's real attention-block output to **< 1e-4 relative L2** for every (layer, query). Until this
passes, no subset analysis is trusted. *(Verified at setup: rel-L2 = 0.00e+00 on Qwen2.5-1.5B layer 5.)*

## Exact oracle

For query i with n candidate past tokens and budget K, enumerate all C(n,K) subsets S; for each compute
the **renormalized** output `o_S = (Σ_{j∈S} w_ij v_j) / (Σ_{j∈S} w_ij)` (what deployed eviction does)
and error `‖o_S − o_full‖ / ‖o_full‖`; the minimizer is the certified optimum. Brute force is exact and
tractable for n ≤ 24 (C(24,12)=2.7M, vectorized in numpy per (layer,head,query)) — the rigorous core.
For larger n (≤48) a branch-and-bound solver with an admissible bound, **validated to return the
identical optimum as brute force on all n ≤ 24 cases** before use. Beyond the certified regime: labeled
heuristic-with-gap-bound, never claimed exact.

## Methods compared (per layer, head, query, K), renormalized objective primary

- **A — mass:** top-K by `w_ij` (the H2O/SnapKV rule under test).
- **B — value-norm-aware:** top-K by `w_ij·‖v_j‖` (the proposed one-line fix).
- **C — optimal:** brute-force / branch-and-bound (oracle).
- **D — StreamingLLM:** keep token 0 (sink) + most-recent (K−1).
- **E — random subset** (mean over draws): floor.

## Predictions (falsifiable)

- **P1 (value-norm wins materially).** At K=25% on Qwen2.5-1.5B mid layers, B lowers mean relative-L2
  reconstruction error by **≥15%** vs A (renormalized), bootstrap 95% CI excluding a 5% reduction.
  *Falsifier:* mean reduction <5% or CI includes 0 → mass near-optimal, hypothesis fails (vindication).
- **P2 (cheap fix closes most of the gap).** B's residual optimality gap to C is **< 0.5×** A's gap
  (B recovers >half the distance to optimal). *Falsifier:* B closes <25% of the A→C gap → value-vector
  cancellation, not the norm term, dominates; no cheap drop-in fix (irreducibly combinatorial).
- **P3 (sinks are the archetype).** Sink tokens (position 0, sometimes 1–3) rank top-3 by mass in
  **>40%** of (layer,head) cells yet rank **below the per-head median by contribution norm** `w·‖v‖`
  in those cells. *Falsifier:* sinks rank similarly by mass and contribution → the StreamingLLM sink
  intuition does not translate to output contribution.
- **P4 (mechanism = value-norm dispersion).** Per-cell `CV(‖v_j‖)` predicts the per-cell A−B error gap
  with Spearman **ρ > 0.5**; near-uniform-value heads show A≈B≈C. *Falsifier:* ρ < 0.2 → mechanism wrong.
- **P5 (L2 is a faithful downstream proxy).** Relative-L2 reconstruction ranking tracks the downstream
  next-token logit-KL ranking with Spearman **ρ > 0.7**. *Falsifier:* ρ < 0.4 or the L2 winner is the
  downstream loser → reframe around downstream KL (honest pivot).

## Independent verification

- Second, code-disjoint oracle re-implementation (pure-python/no-torch) must agree with the numpy oracle
  on the optimal subset AND error value for random synthetic and real cases.
- Branch-and-bound == brute force on 100% of n ≤ 24 cases.
- Downstream cross-check: apply each method as REAL eviction during short generation, measure next-token
  KL and top-1 vs full cache; confirm L2 ranking tracks downstream (P5).

## Honest fallbacks

If B doesn't beat A (P1 false) → mass is vindicated (clean negative). If B closes little of the gap
(P2) → optimal selection is irreducibly combinatorial. If sinks don't diverge (P3) → the sink
over-retention intuition doesn't translate (my sibling work suggests the sink is high-contribution
despite low ‖v‖ — this is a live possibility). If L2 mispredicts downstream (P5) → reframe around KL.
Every dud is a first-class, reproducible result. M4-only, no NVIDIA GPU.
