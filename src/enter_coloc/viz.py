"""Interactive LocusCompare2-style standalone HTML/SVG audit plot generator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.stats import norm

from enter_coloc.pipeline import LocusAuditReport


def render_locuscompare_html(
    report: LocusAuditReport,
    z_gwas: np.ndarray,
    z_eqtl: np.ndarray,
    ld_matrix: np.ndarray,
    snp_ids: Sequence[str] | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Render a self-contained LocusCompare2-style SVG/HTML colocalization audit report."""
    zg = np.asarray(z_gwas, dtype=np.float64)
    ze = np.asarray(z_eqtl, dtype=np.float64)
    R = np.asarray(ld_matrix, dtype=np.float64)
    P = zg.size
    ids = list(snp_ids) if snp_ids is not None else [f"rs{i}" for i in range(P)]

    lead_lifted = report.stage2.global_lattice.lead_snp_index
    if lead_lifted.is_observed:
        lead = int(lead_lifted.unwrap())
        r2_lead = np.clip(R[lead] ** 2, 0.0, 1.0)
    else:
        lead = int(np.nanargmax(np.abs(zg))) if np.any(np.isfinite(zg)) else 0
        r2_lead = np.clip(R[lead] ** 2, 0.0, 1.0)

    def neglog10p(z_arr: np.ndarray) -> np.ndarray:
        out = np.full(z_arr.size, np.nan, dtype=np.float64)
        mask = np.isfinite(z_arr)
        pvals = np.maximum(2.0 * norm.sf(np.abs(z_arr[mask])), 1e-300)
        out[mask] = -np.log10(pvals)
        return out

    x_vals = neglog10p(ze)
    y_vals = neglog10p(zg)
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)
    x_max = float(np.max(x_vals[valid])) * 1.1 if np.any(valid) else 10.0
    y_max = float(np.max(y_vals[valid])) * 1.1 if np.any(valid) else 10.0
    x_max = max(x_max, 2.0)
    y_max = max(y_max, 2.0)

    def r2_color(r2: float) -> str:
        if r2 >= 0.8:
            return "#dc2626"
        if r2 >= 0.6:
            return "#f97316"
        if r2 >= 0.4:
            return "#22c55e"
        if r2 >= 0.2:
            return "#38bdf8"
        return "#1e3a8a"

    w, h, pad = 540, 380, 52
    circles: list[str] = []
    for i in range(P):
        if not valid[i]:
            continue
        cx = pad + (x_vals[i] / x_max) * (w - 2 * pad)
        cy = h - pad - (y_vals[i] / y_max) * (h - 2 * pad)
        col = "#7c3aed" if i == lead else r2_color(float(r2_lead[i]))
        rad = 6.5 if i == lead else 4.2
        title = html.escape(f"{ids[i]} | -log10P(eQTL)={x_vals[i]:.2f}, -log10P(GWAS)={y_vals[i]:.2f}, r2={r2_lead[i]:.2f}")
        circles.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{col}" stroke="#0f172a" stroke-width="0.8">'
            f"<title>{title}</title></circle>"
        )

    vote_rows = []
    for v in report.stage5_concordance.votes:
        sc = f"{v.score.unwrap():.4g}" if v.score.is_observed else "⊥_MISS"
        badge = "PASS" if v.passed else "FAIL"
        color = "#15803d" if v.passed else "#b91c1c"
        vote_rows.append(
            f"<tr><td>{html.escape(v.method)}</td><td>{sc}</td>"
            f"<td style='color:{color};font-weight:600'>{badge}</td></tr>"
        )

    pp_str = (
        f"{report.stage2.global_lattice.pp_shared.unwrap():.4f}"
        if report.stage2.global_lattice.pp_shared.is_observed
        else "⊥_MISS"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Enter-Coloc Audit · {html.escape(report.locus_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; max-width: 960px; margin: 0 auto; }}
  .grid {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; align-items: start; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 6px; text-align: left; }}
  .meta {{ font-size: 13px; color: #475569; margin-bottom: 14px; }}
  .pill {{ display: inline-block; padding: 3px 9px; border-radius: 999px; background: #dbeafe; color: #1e40af; font-weight: 600; font-size: 12px; }}
</style>
</head>
<body>
<div class="card">
  <h2>Enter-Coloc Locus Audit: {html.escape(report.locus_id)} <span class="pill">{html.escape(report.evidence_tier.value)}</span></h2>
  <div class="meta">
    Exact 2<sup>K</sup> PP<sub>shared</sub> = <strong>{pp_str}</strong> ·
    Polarity Cone = <strong>{html.escape(report.stage2.global_lattice.polarity_cone.value)}</strong> ·
    BAR_INCREMENT = <strong>{report.bar_increment}</strong> ·
    Merkle Hash = <code>{html.escape(report.merkle_entry_hash[:16])}…</code>
  </div>
  <div class="grid">
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="background:#fff;border:1px solid #cbd5e1;border-radius:8px;">
      <line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="#334155" />
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h - pad}" stroke="#334155" />
      <text x="{w / 2:.0f}" y="{h - 14}" text-anchor="middle" font-size="12" fill="#334155">xQTL -log10(P)</text>
      <text x="16" y="{h / 2:.0f}" text-anchor="middle" font-size="12" fill="#334155" transform="rotate(-90 16 {h / 2:.0f})">GWAS -log10(P)</text>
      {"".join(circles)}
    </svg>
    <div>
      <h3>6-Method LocusCompare2 Concordance ({report.stage5_concordance.n_passed}/{report.stage5_concordance.n_total})</h3>
      <table>
        <thead><tr><th>Method</th><th>Score</th><th>Gate</th></tr></thead>
        <tbody>{"".join(vote_rows)}</tbody>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
    return doc
