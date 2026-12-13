"""Stage 4: Paving-Certified PyTorch GPU Tensor Kernel & Parquet I/O."""

from enter_coloc.stage4_kernel.parquet_io import read_summary_shard, write_summary_shard
from enter_coloc.stage4_kernel.paving import (
    IMSPartitionCertificate,
    PavingAuditCertificate,
    build_ims_partition_of_unity,
    oai300_paving_audit,
)
from enter_coloc.stage4_kernel.tensor_kernel import (
    BatchedKernelConfig,
    BatchedKernelResult,
    run_batched_tensor_kernel,
)

__all__ = [
    "BatchedKernelConfig",
    "BatchedKernelResult",
    "IMSPartitionCertificate",
    "PavingAuditCertificate",
    "build_ims_partition_of_unity",
    "oai300_paving_audit",
    "read_summary_shard",
    "run_batched_tensor_kernel",
    "write_summary_shard",
]
