"""批前/批后重排一致性、五态等价对拍验证与吞吐内存基准子包。"""

from .contracts import (
    BenchmarkMetrics,
    FiveWayParityReport,
    OrderComparison,
    TopologyOutcome,
)
from .service import ForageParityAuditor, generate_synthetic_routes

__all__ = [
    "BenchmarkMetrics",
    "FiveWayParityReport",
    "ForageParityAuditor",
    "OrderComparison",
    "TopologyOutcome",
    "generate_synthetic_routes",
]
