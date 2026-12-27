use submodular_coordination::{
    brute_force_optimum, coverage, distributed_greedy, greedy, lazy_greedy,
};
fn main() {
    // Deterministic coverage instance, n=16 items, universe 24.
    let sets: Vec<Vec<usize>> = (0..16)
        .map(|i| (0..24).filter(|e| (e * 7 + i * 3) % 5 < 2).collect())
        .collect();
    let f = coverage(sets, 24);
    let g = greedy(&f, 16, 8);
    let l = lazy_greedy(&f, 16, 8);
    let d = distributed_greedy(&f, 16, 4, 2);
    let (_, opt) = brute_force_optimum(&f, 16, 8).unwrap();
    println!(
        "greedy={} lazy={} distributed={} opt={} upper={:.6}",
        g.value, l.value, d.value, opt, g.upper_bound
    );
    println!(
        "evals naive={} lazy={} set={:?}",
        g.evaluations, l.evaluations, g.set
    );
}
