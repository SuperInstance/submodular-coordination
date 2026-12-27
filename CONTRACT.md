# CONTRACT — submodular-coordination

## Predicts
- For submodular `f` with `f(empty)=0`: greedy value >= (1-1/e)·OPT
  under cardinality budget (theorem; audited vs brute force in tests).
- `upper_bound` in every result satisfies `OPT <= upper_bound`
  (marginal-gain certificate), so `certified_ratio` is a valid
  per-instance lower bound on the true approximation ratio.
- `lazy_greedy` returns the identical set to `greedy` (submodular f)
  with fewer evaluations (both verified, not asserted).
- `audit_submodular` either passes sampled diminishing-returns checks
  or returns a concrete counterexample triple.

## Input contract
Set function as closure over sorted item slices, items `0..n`;
brute force capped at n<=24 (returns None above). Guarantees are
void if `f` is not submodular — audit first; the audit can refute
but sampling cannot prove.

## NOT for
- Non-submodular objectives (audit will likely refute; guarantees
  don't apply), continuous DR-submodular, streaming/distributed
  settings with stale views (round-robin here has full information —
  measured coordination loss under full info is zero, stated plainly).
- Reproving MA-OSMA asymptotics (arXiv:2502.05028 cited).

## Cost
Greedy O(k·n) evaluations; lazy typically far fewer (counted);
brute force O(2^n). Zero dependencies, forbid(unsafe).
