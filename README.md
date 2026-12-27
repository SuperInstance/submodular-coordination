# submodular-coordination

**Multi-agent submodular coordination with optimality certificates** —
greedy, lazy greedy, and distributed (round-robin agent) greedy,
each returning a per-instance upper-bound bracket on the optimum,
plus a submodularity audit that can refute your objective with a
counterexample. Zero-dependency Rust.

## Why this exists (negative space)
Agents claiming tasks/sensors/evidence under a shared budget is
submodular maximization whenever marginal value diminishes — and
Rust had no small crate for it at scouting time (2026-12-27), while
the multi-agent variant is active research (MA-OSMA,
arXiv:2502.05028). The usual pitch is "(1−1/e) approximation, trust
the theorem." This crate's product is the receipt: an upper bound
`OPT ≤ f(S) + Σ k largest marginal gains` checkable from function
evaluations alone, audited against brute-force optimum in tests.

## Theory in one paragraph
`f` submodular = diminishing returns: `gain(i|A) ≥ gain(i|B)` for
`A ⊆ B`. Greedy then achieves `≥ (1−1/e)·OPT` under a cardinality
budget (Nemhauser–Wolsey–Fisher). The certificate is the same
diminishing-returns inequality telescoped: any feasible `T` satisfies
`f(T) ≤ f(S) + Σ_{i∈T\S} gain(i|S)`, bounded by the k largest gains.
Lazy greedy keeps stale gains as upper bounds and skips most
re-evaluations, returning the identical set. Distributed greedy lets
agents claim round-robin under per-agent budgets (partition matroid).

## Quick start
```rust
use submodular_coordination::{greedy, coverage};
let f = coverage(vec![vec![0,1], vec![1,2], vec![2,3], vec![0,3]], 4);
let r = greedy(&f, 4, 2);
assert_eq!(r.value, 4.0);
assert!(r.upper_bound >= r.value); // OPT is bracketed
```

## API guide
- `greedy` / `lazy_greedy` / `distributed_greedy` → value, set/claims,
  `upper_bound`, evaluation count; `certified_ratio()`.
- `upper_bound_certificate(&f, &set, n, k)` — standalone bracket.
- `brute_force_optimum` — ground truth, n≤24.
- `audit_submodular` — sampled refutation with counterexample.
- `coverage`, `facility_location` — canonical objectives.

## Proving-ground numbers
40 seeded coverage instances (n=14, k=4): greedy ≥ (1−1/e)·OPT and
certificate ≥ OPT on every one. Lazy = naive set with strictly fewer
evaluations (n=60, k=10). Distributed 4 agents×2 vs centralized k=8
vs brute OPT (20 instances): **measured coordination loss under full
information is exactly zero** — round-robin claiming with a shared
view *is* centralized greedy; loss must come from stale views, which
is the next experiment, not a claim made here. Audit refutes
`f(S)=|S|²` (supermodular) and passes coverage/facility-location.
Identical output Thor (aarch64) ↔ ProArt (x86_64).

## Honest limitations
- Sampling audit can refute submodularity, never prove it.
- Full-information coordination only; stale-view / communication-
  constrained variants (the hard part of MA-OSMA) are future work,
  and arXiv:2502.05028's bounds are cited, not reproved.
- Closure-based `f` re-evaluates from scratch; expensive objectives
  should cache inside the closure.

## Near-miss routing (when NOT to use this)
- Choosing experiments adaptively with a GP surrogate → `bayesopt-core`.
- Sensitivity/UQ of a model → `sensitivity-uq`.
- Budget as a linear type across APIs → `linear-budget`, `cost-algebra`.
- Negotiation between self-interested agents → `proof-carrying-negotiation`.

## What goes with it
`escrow-budget` (budget conservation under delegation faults),
`proof-carrying-negotiation` (certified agreements), `sparsest-cut-cert`
(graph structure to coordinate over), `anytime-valid` (peek-proof
monitoring of the coordinated system).

## Help improve
Wanted: stale-view distributed greedy with measured loss curves,
matroid-intersection constraints, streaming sieve with certificates.
Every claim needs a test with numbers.

## References
Nemhauser, Wolsey, Fisher (1978); Minoux (1978) lazy greedy;
Krause & Golovin survey; arXiv:2502.05028 (MA-OSMA — motivation).
MIT, zero dependencies.
