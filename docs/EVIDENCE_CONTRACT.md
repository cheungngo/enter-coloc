# Evidence Contract (`enter-coloc` v2.0.0)

## 1. Epistemic Witness Lifting (`Oai290-A`: $\perp_{\text{MISS}} \neq 0.0$)

Missing, unmeasured, underpowered, or unrun statistics are represented via `Lifted[T]` with `ObservationState` (`OBSERVED`, `MISSING`, `NOT_RUN`).
- Missing values **never** coerce to `0.0`, `False`, or fabricated `H0 = 1.0`.
- AST rules `EC001`–`EC012` (`governance/ast_guard.py`) statically forbid `.unwrap() if ... else 0.0`, silent `nan_to_num(..., nan=0.0)`, and fabricated default posteriors in `src/enter_coloc/`.

## 2. Five-Axis Partial-Order Evidence (`types/evidence.py`)

`MultiAxisEvidence` separates orthogonal evidentiary dimensions rather than collapsing them into a single scalar score:
1. `configuration` (`ColocConfiguration`: `UNRESOLVED`, `NO_SIGNAL`, `SINGLE_TRAIT_ONLY`, `DISTINCT_SIGNALS`, `SHARED_SIGNAL`)
2. `genetic_evidence` (`GeneticEvidence`: `NO_ESTABLISHED_ASSOCIATION` $\le$ `ASSOCIATION` $\le$ `FINEMAPPED` / `COLOCALIZED` $\le$ `FINEMAPPED_COLOCALIZED`)
3. `analysis_quality` (`AnalysisQuality`: `VALID`, `UNDERPOWERED`, `INCOMPLETE`, `LD_MISMATCH`, `FAILED_QC`)
4. `effector_status` (`EffectorInterpretation`: `NOT_EVALUATED`, `INSUFFICIENT_PANEL`, `UNRESOLVED`, `MULTIPLE_CANDIDATES`, `SINGLE_SUPPORTED_CANDIDATE`)
5. `clinical_evidence` (`ClinicalEvidence`: `NO_CLINICAL_INFERENCE` default; `BAR_INCREMENT = 0` strictly prohibits automatic clinical promotion)

`is_evidence_leq(a, b)` and `are_evidence_incomparable(a, b)` enforce the exact product partial order so incomparable states (e.g., `FINEMAPPED` vs `COLOCALIZED`) are never spuriously ordered.

## 3. Tier-1 Regional vs. Tier-2 Effector Separation

- **Tier-1 Regional Verdict** evaluates regional colocalization and fine-mapping under the 32-state `Oai280-C` gate (`evaluate_coloc_gate`).
- **Tier-2 Effector Verdict** (`adjudicate_tier2_effector`) fails closed unless the ±1 Mb all-gene xQTL panel is complete and SMR-HEIDI heterogeneity passes (`P_HEIDI > 0.05`).

## 4. Honest Backend Provenance (`BackendKind`)

Every method vote carries an explicit `BackendKind` (`OFFICIAL_R_COLOC`, `OFFICIAL_R_SUSIE`, `OFFICIAL_R_HYPRCOLOC`, `PYTHON_EXACT_ABF`, `PYTHON_APPROX_SURROGATE`, `UNAVAILABLE`) and `honest_label` so Python surrogates are never mislabeled as official R package outputs.
