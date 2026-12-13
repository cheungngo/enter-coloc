# %% [markdown]
# # Enter-Coloc v1.0.0 — Reproducible Colab / HPC Quickstart
# Runs all five audited stages, the 6-phase Go/No-Go benchmark suite, and
# generates a standalone LocusCompare2-style HTML audit report + Merkle ledger.

# %%
import json
import numpy as np

from enter_coloc import EnterColocPipeline, render_locuscompare_html
from enter_coloc.benchmarks import run_six_phase_benchmarks, simulate_multi_ancestry_shared

# %% [markdown]
# ## 1. Run End-to-End Five-Stage Multi-Ancestry Colocalization

# %%
strata = simulate_multi_ancestry_shared(n_snps=50, causal_snp=25, seed=303)
eur = strata["EUR"]
Z = np.vstack([eur.z_trait1, eur.z_trait2])

pipe = EnterColocPipeline()
report = pipe.run_locus(
    locus_id="ROSMAP_AD_LOCUS_01",
    z_matrix=Z,
    ld_matrix=eur.ld_matrix,
    trait_names=["AD_GWAS", "dlPFC_eQTL"],
    ancestry_strata=strata,
)

print("Evidence Tier:", report.evidence_tier.value)
print("PP_shared:", report.stage2.global_lattice.pp_shared.unwrap())
print("CAT(0) kappa_anc:", report.stage3.cat0_cert.kappa_anc if report.stage3 else None)
print("6-Method Concordance:", f"{report.stage5_concordance.n_passed}/{report.stage5_concordance.n_total}")
print("Merkle Root:", pipe.ledger.merkle_root)

# %% [markdown]
# ## 2. Export Audit Plot & Canonical Merkle Ledger

# %%
render_locuscompare_html(report, eur.z_trait1, eur.z_trait2, eur.ld_matrix, output_path="enter_coloc_audit.html")
pipe.ledger.write_atomic("enter_coloc_merkle_ledger.json")

# %% [markdown]
# ## 3. Run Six-Phase Go/No-Go Benchmarks

# %%
bench = run_six_phase_benchmarks(smoke=True)
print(json.dumps(bench, indent=2))
