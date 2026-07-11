# Attention mass is the right objective for KV eviction — the "value-norm fix" is a trap

Every KV-cache-eviction method keeps the top-K tokens by **attention weight / mass**: H2O (accumulated
attention scores), SnapKV (pooled weights), Quest (upper-bound scores), StreamingLLM (sink + recent
window), PyramidKV, Scissorhands, FastGen. The premise is that mass ≈ importance for the output. But
token j's contribution to the attention output **vector** `o_i = Σ_j w_ij v_j` is `w_ij v_j`, whose
magnitude is `w_ij·‖v_j‖` — weight **times value norm**, not weight alone. That suggests an obvious
one-line fix: score tokens by `w_ij·‖v_j‖`.

We built the exact **brute-force-optimal K-subset oracle** (per head/layer/query, minimizing
reconstruction error of the true renormalized attention output) and tested the fix. **It's a trap: the
value-norm rule hurts, and plain mass is near-optimal.**

## Result: mass ≈ optimal; the value-norm fix hurts

Mean relative-L2 error of the **renormalized** attention output (what deployed eviction computes),
Qwen2.5-1.5B, K=25% budget, over 480 (layer, head, query) cells:

| method | mean rel-L2 |
|---|---|
| **C — brute-force optimal** (oracle) | 0.259 |
| **A — mass** (H2O/SnapKV rule) | 0.285 |
| B — value-norm `w·‖v‖` (the "fix") | 0.293 |
| D — StreamingLLM (sink + recent) | 0.491 |
| E — random subset | 1.811 |

- **Mass is near-optimal** — only a ~10% relative gap to the exact optimum, and far better than
  StreamingLLM's fixed sink+recent window.
- **The value-norm fix is *worse* than mass** on the deployed renormalized objective (−2.9%, CI
  [−5.4%, −0.7%], excludes 0), and **much worse on the smaller model** (0.5B: **−17%**) — a
  capacity-dependent mismatch. Both P1 (≥15% better) and P2 (closes the optimality gap) are falsified.
- **Downstream confirms it (P5).** Applying each rule as real single-layer eviction and measuring
  next-token logit-KL vs the full cache: mass 0.00102 < value-norm 0.00158 (**+55% KL**) < StreamingLLM
  0.00291. The L2 ranking tracks downstream quality; the full-reconstruction control gives KL 1.4e-7.

## Why the intuition is a trap: right rule, wrong objective

The `w·‖v‖` rule *is* optimal — but for the **non-renormalized masked sum** `Σ_{j∈S} w_j v_j`, where
dropping token j costs exactly `w_j‖v_j‖`. Deployed eviction **renormalizes** the softmax over the kept
tokens, and under that objective keeping the highest-**mass** tokens is right, because renormalization
re-weights by mass. Measured directly: value-norm beats mass on the non-renormalized objective (+2% to
+9% across configs) and loses on the renormalized one — the same rule, opposite verdicts. The field's
heuristic is correct for the objective the field actually optimizes.

## Sinks are high-mass *and* high-contribution (not a low-value no-op)

The pre-registration guessed sinks would be the failure archetype — top-ranked by mass but low by
contribution. **Falsified.** Sinks (token 0) rank top-3 by mass in 80–82% of cells but sit below the
median contribution `w·‖v‖` in only 11–13%. The sink's value vector is small in norm, but its enormous
mass makes its output contribution large — so mass correctly retains it. (This matches the sibling
finding that the attention sink's value is load-bearing, not an attention no-op.)

## Pre-registration scorecard (committed before results, `PREREG.md`)

| | Prediction | Outcome |
|---|---|---|
| **P1** | value-norm ≥15% better than mass | ❌ **falsified** — value-norm is *worse* (−3% to −17%) |
| **P2** | value-norm closes >half the gap to optimal | ❌ **falsified** — it *widens* the gap (1.32×) |
| **P3** | sinks top-mass but below-median contribution | ❌ **falsified** — sinks are high-mass *and* high-contribution |
| **P4** | value-norm win explained by CV(‖v‖) | N/A — no win to mechanize |
| **P5** | L2 reconstruction tracks downstream KL | ✅ A<B<D in both L2 and next-token KL |

The headline is a **vindication**: the near-universal mass heuristic is empirically justified against an
exact oracle and downstream, and the obvious value-norm correction is counterproductive.

## Rigor

- **Ground-truth anchor:** recomputed `Σ_j w_ij v_j` matches the model's real attention output to
  **0.00e+00** rel-L2 (captured tensors *are* the model's attention).
- **Exact oracle:** vectorized C(n,K) enumeration of renormalized subsets; **independently validated**
  against a code-disjoint pure-Python optimum to **6.66e-12** over 200 random cases.
- Both objectives (renormalized primary, masked-sum secondary); two models (0.5B/1.5B); K∈{25%,50%};
  n∈{16,20}; all heads; 8 prompts (prose/code/JSON/repetitive); bootstrap 95% CIs over cells.
- M4-only (PyTorch MPS/CPU, eager attention), no NVIDIA GPU. Falsified predictions reported as
  first-class results.

## Reproduce

```bash
pip install torch transformers numpy                  # M4 / Apple Silicon
python3 src/oracle.py Qwen/Qwen2.5-1.5B-Instruct 1.5b_n16_k25 16 0.25   # methods vs exact oracle
python3 src/verify_oracle.py                          # numpy oracle == pure-python optimum
python3 src/downstream.py                             # P5: L2 ranking tracks next-token KL
```

## License

MIT.
