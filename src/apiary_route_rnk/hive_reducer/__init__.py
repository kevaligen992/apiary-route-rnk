"""多片区确定性定点整数归约与锚点平移二阶矩子包。"""

from .contracts import (
    VALUE_SCALE,
    WEIGHT_SCALE,
    AnchorMomentState,
    MomentMetrics,
    ScaledVectorAccum,
    ShardReductionSnapshot,
)
from .service import (
    DeterministicHiveReducer,
    finalize_moment,
    merge_moments,
    quantize_int,
    shift_anchor,
)

__all__ = [
    "AnchorMomentState",
    "DeterministicHiveReducer",
    "MomentMetrics",
    "ScaledVectorAccum",
    "ShardReductionSnapshot",
    "VALUE_SCALE",
    "WEIGHT_SCALE",
    "finalize_moment",
    "merge_moments",
    "quantize_int",
    "shift_anchor",
]
