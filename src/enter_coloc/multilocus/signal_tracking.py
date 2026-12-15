"""Signal-specific cross-window identity tracking (enter-coloc v2.1.0)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence


def _digest_items(items: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(x) for x in items)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SignalIdentity:
    """Content-addressed identity of a fine-mapped signal in a specific window."""

    locus_id: str
    trait: str
    window_label: str
    lead_variant: str
    credible_set_variants: tuple[str, ...]
    credible_set_digest: str
    variant_universe_digest: str
    posterior_profile_digest: str

    @classmethod
    def build(
        cls,
        *,
        locus_id: str,
        trait: str,
        window_label: str,
        lead_variant: str,
        credible_set_variants: Sequence[str],
        variant_universe_digest: str,
        posterior_profile_digest: str = "",
    ) -> "SignalIdentity":
        cs_tuple = tuple(sorted(set(credible_set_variants)))
        return cls(
            locus_id=locus_id,
            trait=trait,
            window_label=window_label,
            lead_variant=lead_variant,
            credible_set_variants=cs_tuple,
            credible_set_digest=_digest_items(cs_tuple),
            variant_universe_digest=variant_universe_digest,
            posterior_profile_digest=posterior_profile_digest,
        )


@dataclass(frozen=True)
class SignalTrackingReport:
    """Summary of signal persistence, Jaccard CS overlap, and splitting across windows."""

    locus_id: str
    trait: str
    n_windows: int
    lead_persistence_fraction: float
    mean_pairwise_cs_jaccard: float
    consistent_signal_tracked: bool
    lead_variants_by_window: Mapping[str, str]
    flags: tuple[str, ...] = ()


def track_signals_across_windows(
    signals: Sequence[SignalIdentity],
    *,
    jaccard_threshold: float = 0.25,
) -> SignalTrackingReport:
    """Track whether the same credible-set signal persists across sensitivity windows."""
    if not signals:
        return SignalTrackingReport(
            locus_id="",
            trait="",
            n_windows=0,
            lead_persistence_fraction=0.0,
            mean_pairwise_cs_jaccard=0.0,
            consistent_signal_tracked=False,
            lead_variants_by_window={},
            flags=("NO_SIGNALS_TO_TRACK",),
        )

    locus_id = signals[0].locus_id
    trait = signals[0].trait
    leads = {s.window_label: s.lead_variant for s in signals}
    lead_counts: dict[str, int] = {}
    for lv in leads.values():
        lead_counts[lv] = (lead_counts[lv] + 1) if lv in lead_counts else 1
    lead_persist = max(lead_counts.values()) / len(signals)

    jaccards: list[float] = []
    for i in range(len(signals)):
        si = set(signals[i].credible_set_variants)
        for j in range(i + 1, len(signals)):
            sj = set(signals[j].credible_set_variants)
            union = len(si | sj)
            jaccards.append((len(si & sj) / union) if union > 0 else 0.0)
    mean_j = float(sum(jaccards) / len(jaccards)) if jaccards else 1.0

    flags: list[str] = []
    if lead_persist < 0.5:
        flags.append("LEAD_VARIANT_DRIFT_ACROSS_WINDOWS")
    if mean_j < jaccard_threshold:
        flags.append("LOW_CREDIBLE_SET_OVERLAP_ACROSS_WINDOWS")

    return SignalTrackingReport(
        locus_id=locus_id,
        trait=trait,
        n_windows=len(signals),
        lead_persistence_fraction=lead_persist,
        mean_pairwise_cs_jaccard=mean_j,
        consistent_signal_tracked=(mean_j >= jaccard_threshold and lead_persist >= 0.5),
        lead_variants_by_window=leads,
        flags=tuple(flags),
    )
