# The "value-norm fix" for KV eviction is a trap — but mass isn't globally optimal either

Every KV-cache-eviction method keeps the top-K tokens by **attention weight / mass**: H2O (accumulated
attention scores), SnapKV (pooled weights), Quest (upper-bound scores), StreamingLLM (sink + recent
window), PyramidKV, Scissorhands, FastGen. Token j's contribution to the attention output **vector**
`o_i = Σ_j w_ij v_j` is `w_ij v_j`, magnitude `w_ij·‖v_j‖` — weight **times value norm**, not weight
alone. That suggests an obvious one-line fix: score tokens by `w_ij·‖v_j‖`.

We built the exact **brute-force-optimal K-subset oracle** (per head/layer/query, minimizing
reconstruction error of the true renormalized attention output) and tested the fix. **Result: the
value-norm fix does not help — it hurts at tight budgets and small models — because it optimizes the
wrong objective. But mass is not globally optimal either: its gap to the exact optimum grows with
context length, so headroom exists; the value-norm rule simply doesn't fill it.**

*Scope up front: this is an exact per-head study at **short context (n ≤ 24 candidate tokens, one query
position)**, on Qwen2.5-0.5B/1.5B. We do NOT claim results at the n=10²–10⁴ of real deployment — and
the within-range trend (below) is our reason for caution.*

## The value-norm fix does not help (and hurts at small n / tight budget)

Mean relative-L2 error of the **renormalized** attention output (what deployed eviction computes),
Qwen2.5-1.5B, K=25%, 480 (layer, head, query) cells:

| method | mean rel-L2 |
|---|---|
| C — brute-force optimal (oracle) | 0.259 |
| **A — mass** (H2O/SnapKV rule) | 0.285 |
| B — value-norm `w·‖v‖` (the "fix") | 0.293 |
| D — StreamingLLM (sink + recent) | 0.491 |
| E — random | 1.811 |

- **B (value-norm) does not beat A (mass).** It is *worse* by 2.9% at n=16/K=25% (CI [−5.4,−0.7]),
  and **−17% on the smaller 0.5B** (CI [−21.9,−12.9]) — a real capacity effect. At K=50% it's a slight
  *win* (+1.4%) and by n=20–24 the difference is a non-significant wash (see the n-trend). Net: the
  value-norm rule is never a reliable improvement and is often a loss. **P1 (≥15% better) and P2
  (closes the optimality gap) are falsified.**
- **Downstream agrees in the mean.** Applying each rule as real single-layer eviction and measuring
  next-token KL vs full cache: mass 0.00102 < value-norm 0.00158 (+55%) < StreamingLLM 0.00291. But
  the *per-cell* L2↔KL Spearman is only **ρ=0.12** (well below the pre-registered 0.7): L2 predicts the
  mean method ordering, not per-cell downstream error. **P5 (ρ>0.7) is falsified**; the mean-ordering
  claim survives, the strong per-cell-proxy claim does not.

## Why the intuition is a trap: right rule, wrong objective

The `w·‖v‖` rule *is* optimal — but for the **non-renormalized masked sum** `Σ_{j∈S} w_j v_j`, where
dropping token j costs exactly `w_j‖v_j‖`. Deployed eviction **renormalizes** the softmax over the kept
tokens; under that objective keeping the highest-**mass** tokens is right, because renormalization
re-weights by mass. Measured directly: value-norm beats mass on the non-renormalized objective (+2% to
+9%) and loses on the renormalized one — same rule, opposite verdicts.

## But mass isn't globally optimal — the gap grows with context (why we don't claim vindication)

Running the same oracle at increasing n (1.5B, K=25%):

| n | mass gap to optimal | value-norm vs mass (renorm) |
|---|---|---|
| 16 | 10.0% | −2.9% (CI excl 0) |
| 20 | 11.0% | −1.7% (CI incl 0) |
| 24 | 15.8% | −0.8% (CI incl 0) |

**Mass's gap to the exact optimum grows monotonically (10% → 16%)**, and the value-norm penalty decays
to a wash. So at short context mass is close to optimal, but the *room above mass widens* as context
grows — the value-norm rule just doesn't capture it. Extrapolating a "mass is optimal" verdict to
deployment scale would be unjustified; finding a rule that beats mass at long context is **open**. What
this study establishes is narrower and solid: **the obvious value-norm correction is not that rule.**

## Sinks are high-mass *and* high-contribution (not a low-value no-op)

The pre-registration guessed sinks would be the failure archetype (top by mass, low by contribution).
**Falsified.** Sinks (token 0) rank top-3 by mass in 80–82% of cells but sit below the median
contribution `w·‖v‖` in only 11–13%. The sink's value vector is small in norm, but its enormous mass
makes its output contribution large — so mass correctly retains it. (Matches the sibling finding that
the attention sink's value is load-bearing, not a no-op.)

## Pre-registration scorecard (committed before results, `PREREG.md`)

| | Prediction | Outcome |
|---|---|---|
| **P1** | value-norm ≥15% better than mass | ❌ falsified — not better (worse at small n/tight budget, wash otherwise) |
| **P2** | value-norm closes >half the gap to optimal | ❌ falsified — it widens the gap |
| **P3** | sinks top-mass but below-median contribution | ❌ falsified — sinks are high-mass *and* high-contribution |
| **P4** | value-norm win explained by CV(‖v‖) | N/A — no win to mechanize |
| **P5** | L2↔downstream-KL Spearman ρ>0.7 | ❌ falsified — ρ=0.12 (mean ordering holds, per-cell proxy weak) |

Every pre-registered prediction was falsified. The durable finding is the negative-with-mechanism:
**the value-norm fix is a trap (wrong objective), and mass — while near-optimal at short context — has
growing headroom that this fix does not fill.**

## Rigor

- **Ground-truth anchor:** recomputed `Σ_j w_ij v_j` matches the model's real attention output to
  **~1e-7** rel-L2 (float32 epsilon; captured tensors are the model's attention).
- **Exact oracle:** vectorized C(n,K) enumeration of renormalized subsets; **independently validated**
  against a code-disjoint pure-Python optimum to **6.66e-12** over 200 random cases.
- Both objectives (renormalized primary, masked-sum secondary); two models; K∈{25%,50%}; n∈{16,20,24};
  all heads; 8 prompts (prose/code/JSON/repetitive); bootstrap 95% CIs; n-trend disclosed.
- M4-only (PyTorch MPS/CPU, eager attention), no NVIDIA GPU. Every falsified prediction is reported.

## Reproduce

```bash
pip install torch transformers numpy                  # M4 / Apple Silicon
python3 src/oracle.py Qwen/Qwen2.5-1.5B-Instruct 1.5b_n16_k25 16 0.25   # methods vs exact oracle
python3 src/verify_oracle.py                          # numpy oracle == pure-python optimum (6.66e-12)
python3 src/downstream.py                             # P5: L2 vs next-token KL (mean ordering + Spearman)
```

## License

MIT.
