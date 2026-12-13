# Reference Equivalence Tests (`coloc`)

- `test_pairwise_equivalence.py` verifies exact numerical agreement between `enter_coloc.stats.pairwise` and brute-force high-precision closed-form Wakefield ABF + `H0..H4` posteriors, including extreme-magnitude anti-cancellation cases.
- `generate_reference.R` reproduces the exact reference JSON using official R `coloc::coloc.abf` when R and `coloc` are installed.
