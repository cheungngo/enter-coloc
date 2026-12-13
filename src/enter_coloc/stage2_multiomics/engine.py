"""Unified Stage 2: Coupled Multi-Omics Variational Boosting + Exact 2^K Lattice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from enter_coloc.stage2_multiomics.boosting import (
    BoostingConfig,
    BoostingResult,
    run_proximity_adaptive_boosting,
)
from enter_coloc.stage2_multiomics.lattice import (
    LatticeConfig,
    SubsetLatticeResult,
    exact_2k_subset_lattice,
)
from enter_coloc.stage2_multiomics.sharepro import (
    ShareProConfig,
    ShareProResult,
    run_sharepro_variational,
)


@dataclass(frozen=True)
class CalibratedCoS:
    """A boosting CoS calibrated by exact 2^K subset-lattice posterior."""

    set_id: str
    trait_indices: tuple[int, ...]
    snp_indices: tuple[int, ...]
    lead_snp_index: int
    lattice: SubsetLatticeResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "set_id": self.set_id,
            "trait_indices": list(self.trait_indices),
            "snp_indices": list(self.snp_indices),
            "lead_snp_index": int(self.lead_snp_index),
            "lattice": self.lattice.to_dict(),
        }


@dataclass(frozen=True)
class Stage2MultiOmicsResult:
    """Complete Stage 2 multi-omics colocalization result."""

    boosting: BoostingResult
    sharepro: ShareProResult
    global_lattice: SubsetLatticeResult
    calibrated_cos: tuple[CalibratedCoS, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "boosting": self.boosting.to_dict(),
            "sharepro": self.sharepro.to_dict(),
            "global_lattice": self.global_lattice.to_dict(),
            "calibrated_cos": [c.to_dict() for c in self.calibrated_cos],
        }


def run_stage2_multiomics(
    z_matrix: np.ndarray,
    ld_matrix: np.ndarray,
    trait_names: Sequence[str] | None = None,
    boosting_cfg: BoostingConfig | None = None,
    sharepro_cfg: ShareProConfig | None = None,
    lattice_cfg: LatticeConfig | None = None,
) -> Stage2MultiOmicsResult:
    """Execute Stage 2: Boosting -> SharePro Effect Groups -> Exact 2^K Lattice Calibration."""
    Z = np.asarray(z_matrix, dtype=np.float64)
    R = np.asarray(ld_matrix, dtype=np.float64)

    # Step 2A: Proximity-adaptive gradient boosting for CoS & uCoS
    boost_res = run_proximity_adaptive_boosting(
        Z, R, trait_names=trait_names, config=boosting_cfg
    )

    # Step 2B: Initialize SharePro sparse-projection LD effect groups from boosting leads
    init_peaks = [cs.lead_snp_index for cs in boost_res.cos_sets] + [
        u.lead_snp_index for u in boost_res.ucos_sets
    ]
    sp_res = run_sharepro_variational(
        Z, R, init_peaks=init_peaks if init_peaks else None, config=sharepro_cfg
    )

    # Step 2C: Calibrate each candidate CoS against exact 2^K subset-lattice posterior
    calibrated: list[CalibratedCoS] = []
    for cs in boost_res.cos_sets:
        sub_z = Z[list(cs.trait_indices), :]
        lat = exact_2k_subset_lattice(sub_z, config=lattice_cfg)
        calibrated.append(
            CalibratedCoS(
                set_id=cs.set_id,
                trait_indices=cs.trait_indices,
                snp_indices=cs.snp_indices,
                lead_snp_index=cs.lead_snp_index,
                lattice=lat,
            )
        )

    global_lat = exact_2k_subset_lattice(Z, config=lattice_cfg)

    return Stage2MultiOmicsResult(
        boosting=boost_res,
        sharepro=sp_res,
        global_lattice=global_lat,
        calibrated_cos=tuple(calibrated),
    )
