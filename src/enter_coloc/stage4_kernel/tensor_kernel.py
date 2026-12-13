"""Stage 4B: Paving-Certified Batched 3D [block × trait × effect_group] Tensor Kernel.

Extends gpu-coloc's 100×100 batched coloc.bf_bf log-sum-exp reductions to 3D
[block × trait × effect_group] tensors using PyTorch GPU kernels when available,
with automatic NumPy FP64 CPU fallback and FP32/FP64 parity verification (<1e-5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp

from enter_coloc.stage4_kernel.paving import PavingAuditCertificate, oai300_paving_audit


def _try_import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
        return torch
    except ImportError:
        return None


@dataclass(frozen=True)
class BatchedKernelConfig:
    """Configuration for Stage 4 batched tensor colocalization kernel."""

    prior_p1: float = 1e-4
    prior_p2: float = 1e-4
    prior_p12: float = 1e-5
    prefer_gpu: bool = True
    use_fp32_on_certified_tiles: bool = True
    fp32_parity_tol: float = 1e-5
    chunk_size: int = 100


@dataclass(frozen=True)
class BatchedKernelResult:
    """Outputs from batched 3D [block × trait × effect_group] colocalization kernel."""

    pp_h4: np.ndarray            # shape (B, K, K, G) pairwise/group H4 posterior
    pp_h3: np.ndarray            # shape (B, K, K, G) pairwise/group H3 posterior
    elbo_3d: np.ndarray          # shape (B, K, G) batched variational ELBO summary
    backend: str                 # "torch-cuda", "torch-cpu", or "numpy-cpu"
    paving_certs: tuple[PavingAuditCertificate, ...]
    fp32_max_abs_diff: float
    parity_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "shape_pp_h4": list(self.pp_h4.shape),
            "shape_elbo_3d": list(self.elbo_3d.shape),
            "n_blocks_audited": len(self.paving_certs),
            "all_paving_passed": all(c.passed for c in self.paving_certs),
            "fp32_max_abs_diff": float(self.fp32_max_abs_diff),
            "parity_passed": bool(self.parity_passed),
        }


def _coloc_bf_bf_numpy(
    lbf_tensor: np.ndarray,
    prior_p1: float,
    prior_p2: float,
    prior_p12: float,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched NumPy coloc.bf_bf log-sum-exp over 4D [B, K, G, P] log-BF tensor.

    NaN entries (⊥_MISS) are mapped to -inf inside log-sum-exp so unobserved SNPs
    contribute zero probability mass without injecting artificial Z=0.0 signals.
    """
    X = np.asarray(lbf_tensor, dtype=dtype)
    B, K, G, P = X.shape
    # Mask missing SNPs cleanly in log-space (-inf => exp(-inf) = 0 in logsumexp)
    finite = np.isfinite(X)
    X_safe = np.where(finite, X, dtype(-1e30))

    # Marginal log-sum-exp per (b, k, g): shape (B, K, G)
    lse_marg = logsumexp(X_safe, axis=-1).astype(dtype)
    elbo_3d = np.logaddexp(dtype(0.0), lse_marg + dtype(np.log(prior_p1))).astype(dtype)

    log_p1 = dtype(np.log(prior_p1))
    log_p2 = dtype(np.log(prior_p2))
    log_p12 = dtype(np.log(prior_p12))

    pp_h4 = np.zeros((B, K, K, G), dtype=dtype)
    pp_h3 = np.zeros((B, K, K, G), dtype=dtype)

    for k1 in range(K):
        for k2 in range(K):
            if k1 == k2:
                pp_h4[:, k1, k2, :] = dtype(1.0)
                pp_h3[:, k1, k2, :] = dtype(0.0)
                continue
            # Shared-SNP log-BF sum: shape (B, G, P)
            both_fin = finite[:, k1, :, :] & finite[:, k2, :, :]
            sum_pair = np.where(
                both_fin,
                X_safe[:, k1, :, :] + X_safe[:, k2, :, :],
                dtype(-1e30),
            )
            lse_12 = logsumexp(sum_pair, axis=-1).astype(dtype)  # shape (B, G)

            l0 = np.zeros((B, G), dtype=dtype)
            l1 = log_p1 + lse_marg[:, k1, :]
            l2 = log_p2 + lse_marg[:, k2, :]
            # H3: distinct causal SNPs: log(exp(lse1 + lse2) - exp(lse_12))
            sum_m = lse_marg[:, k1, :] + lse_marg[:, k2, :]
            diff = np.minimum(lse_12 - sum_m, dtype(-1e-7))
            l3 = log_p1 + log_p2 + sum_m + np.log1p(-np.exp(diff)).astype(dtype)
            l4 = log_p12 + lse_12

            stack = np.stack([l0, l1, l2, l3, l4], axis=-1)  # (B, G, 5)
            denom = logsumexp(stack, axis=-1).astype(dtype)
            pp_h3[:, k1, k2, :] = np.exp(l3 - denom).astype(dtype)
            pp_h4[:, k1, k2, :] = np.exp(l4 - denom).astype(dtype)

    return pp_h4, pp_h3, elbo_3d


def _coloc_bf_bf_torch(
    lbf_tensor: np.ndarray,
    prior_p1: float,
    prior_p2: float,
    prior_p12: float,
    use_gpu: bool,
    use_fp32: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """PyTorch batched GPU/CPU kernel for 4D [B, K, G, P] log-BF tensors."""
    torch = _try_import_torch()
    assert torch is not None
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    backend = "torch-cuda" if device.type == "cuda" else "torch-cpu"
    tdtype = torch.float32 if use_fp32 else torch.float64

    X = torch.as_tensor(lbf_tensor, dtype=tdtype, device=device)
    B, K, G, P = X.shape
    finite = torch.isfinite(X)
    neg_big = torch.tensor(-1e30, dtype=tdtype, device=device)
    X_safe = torch.where(finite, X, neg_big)

    lse_marg = torch.logsumexp(X_safe, dim=-1)
    log_p1 = float(np.log(prior_p1))
    log_p2 = float(np.log(prior_p2))
    log_p12 = float(np.log(prior_p12))
    elbo_3d = torch.logaddexp(torch.zeros_like(lse_marg), lse_marg + log_p1)

    pp_h4 = torch.zeros((B, K, K, G), dtype=tdtype, device=device)
    pp_h3 = torch.zeros((B, K, K, G), dtype=tdtype, device=device)

    for k1 in range(K):
        for k2 in range(K):
            if k1 == k2:
                pp_h4[:, k1, k2, :] = 1.0
                continue
            both_fin = finite[:, k1, :, :] & finite[:, k2, :, :]
            sum_pair = torch.where(both_fin, X_safe[:, k1, :, :] + X_safe[:, k2, :, :], neg_big)
            lse_12 = torch.logsumexp(sum_pair, dim=-1)

            l0 = torch.zeros((B, G), dtype=tdtype, device=device)
            l1 = log_p1 + lse_marg[:, k1, :]
            l2 = log_p2 + lse_marg[:, k2, :]
            sum_m = lse_marg[:, k1, :] + lse_marg[:, k2, :]
            diff = torch.clamp(lse_12 - sum_m, max=-1e-7)
            l3 = log_p1 + log_p2 + sum_m + torch.log1p(-torch.exp(diff))
            l4 = log_p12 + lse_12

            stack = torch.stack([l0, l1, l2, l3, l4], dim=-1)
            denom = torch.logsumexp(stack, dim=-1)
            pp_h3[:, k1, k2, :] = torch.exp(l3 - denom)
            pp_h4[:, k1, k2, :] = torch.exp(l4 - denom)

    return (
        pp_h4.detach().cpu().numpy().astype(np.float64),
        pp_h3.detach().cpu().numpy().astype(np.float64),
        elbo_3d.detach().cpu().numpy().astype(np.float64),
        backend,
    )


def run_batched_tensor_kernel(
    lbf_tensor: np.ndarray,
    ld_blocks: list[np.ndarray] | None = None,
    config: BatchedKernelConfig | None = None,
) -> BatchedKernelResult:
    """Execute Stage 4 batched 3D [block × trait × effect_group] colocalization kernel.

    Audits every LD block with Oai300-Paving-Audit-A before committing FP32 tiles,
    and verifies FP32/FP64 numerical parity within config.fp32_parity_tol (1e-5).
    """
    cfg = config or BatchedKernelConfig()
    X = np.asarray(lbf_tensor, dtype=np.float64)
    if X.ndim != 4:
        raise ValueError("lbf_tensor must be 4D of shape (B, K, G, P).")
    B = X.shape[0]

    certs: list[PavingAuditCertificate] = []
    if ld_blocks is not None:
        if len(ld_blocks) != B:
            raise ValueError(f"Expected {B} LD blocks, got {len(ld_blocks)}.")
        for b, R_b in enumerate(ld_blocks):
            certs.append(oai300_paving_audit(R_b, block_index=b))
    all_fp32_cert = all(c.fp32_certified for c in certs) if certs else True

    # Reference FP64 run for parity certification (on first chunk / all blocks)
    pp_h4_64, pp_h3_64, elbo_64 = _coloc_bf_bf_numpy(
        X, cfg.prior_p1, cfg.prior_p2, cfg.prior_p12, dtype=np.float64
    )

    torch = _try_import_torch()
    if torch is not None and cfg.prefer_gpu:
        use_fp32 = bool(cfg.use_fp32_on_certified_tiles and all_fp32_cert)
        pp_h4, pp_h3, elbo, backend = _coloc_bf_bf_torch(
            X, cfg.prior_p1, cfg.prior_p2, cfg.prior_p12, use_gpu=True, use_fp32=use_fp32
        )
    else:
        backend = "numpy-cpu"
        if cfg.use_fp32_on_certified_tiles and all_fp32_cert:
            pp_h4_32, pp_h3_32, elbo_32 = _coloc_bf_bf_numpy(
                X, cfg.prior_p1, cfg.prior_p2, cfg.prior_p12, dtype=np.float32
            )
            pp_h4 = pp_h4_32.astype(np.float64)
            pp_h3 = pp_h3_32.astype(np.float64)
            elbo = elbo_32.astype(np.float64)
        else:
            pp_h4, pp_h3, elbo = pp_h4_64, pp_h3_64, elbo_64

    max_diff = float(np.max(np.abs(pp_h4 - pp_h4_64))) if pp_h4.size > 0 else 0.0
    parity_ok = bool(max_diff <= cfg.fp32_parity_tol)

    # Fail closed to FP64 if FP32 parity exceeds tolerance
    if not parity_ok:
        pp_h4, pp_h3, elbo = pp_h4_64, pp_h3_64, elbo_64

    return BatchedKernelResult(
        pp_h4=pp_h4,
        pp_h3=pp_h3,
        elbo_3d=elbo,
        backend=backend,
        paving_certs=tuple(certs),
        fp32_max_abs_diff=max_diff,
        parity_passed=parity_ok,
    )


def run_batched_tensor_kernel_chunked(
    lbf_tensor: np.ndarray,
    ld_blocks: list[np.ndarray] | None = None,
    *,
    chunk_size: int = 256,
    config: BatchedKernelConfig | None = None,
) -> BatchedKernelResult:
    """Memory-bounded chunked wrapper around ``run_batched_tensor_kernel`` for Colab T4/L4 GPUs."""
    X = np.asarray(lbf_tensor, dtype=np.float64)
    if X.ndim != 4:
        raise ValueError("lbf_tensor must be 4D of shape (B, K, G, P).")
    n_blocks = int(X.shape[0])
    if chunk_size <= 0 or n_blocks <= chunk_size:
        return run_batched_tensor_kernel(X, ld_blocks=ld_blocks, config=config)

    pp_h4_parts: list[np.ndarray] = []
    pp_h3_parts: list[np.ndarray] = []
    elbo_parts: list[np.ndarray] = []
    paving_certs: list[Any] = []
    max_diff = 0.0
    parity_ok = True
    backend_used = "numpy"
    for start in range(0, n_blocks, chunk_size):
        end = min(n_blocks, start + chunk_size)
        sub_ld = ld_blocks[start:end] if ld_blocks is not None else None
        sub = run_batched_tensor_kernel(X[start:end], ld_blocks=sub_ld, config=config)
        pp_h4_parts.append(np.asarray(sub.pp_h4, dtype=np.float64))
        pp_h3_parts.append(np.asarray(sub.pp_h3, dtype=np.float64))
        elbo_parts.append(np.asarray(sub.elbo_3d, dtype=np.float64))
        paving_certs.extend(sub.paving_certs)
        max_diff = max(max_diff, float(sub.fp32_max_abs_diff))
        parity_ok = parity_ok and bool(sub.parity_passed)
        backend_used = sub.backend
    return BatchedKernelResult(
        pp_h4=np.concatenate(pp_h4_parts, axis=0),
        pp_h3=np.concatenate(pp_h3_parts, axis=0),
        elbo_3d=np.concatenate(elbo_parts, axis=0),
        backend=backend_used,
        paving_certs=paving_certs,
        fp32_max_abs_diff=max_diff,
        parity_passed=parity_ok,
    )
