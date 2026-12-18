"""RareShift-CRC: Leakage-Proof Benchmarking and Delay-Aware Rare-Event Conformal Risk Control."""

from .controllers import (
    ConformalResult,
    DARCPIDController,
    StaticSplitCP,
    StaticMondrianCP,
    NexCPController,
    MarginalACIController,
    ConformalPIDController,
    MinorityACIController,
    InterleavedDelayACIController,
    AgACIMinorityController,
    DtACIMinorityController,
    UncalibratedThresholdController,
    build_all_controllers,
)
from .metrics import evaluate_conformal_stream, asymmetric_expected_cost, friedman_nemenyi_summary
from .theory import (
    verify_theorem1_marginal_collapse,
    verify_theorem2_delayed_fnr_bound,
    verify_theorem3_smote_leakage_inflation,
)

__version__ = "0.1.0"

__all__ = [
    "ConformalResult",
    "DARCPIDController",
    "StaticSplitCP",
    "StaticMondrianCP",
    "NexCPController",
    "MarginalACIController",
    "ConformalPIDController",
    "MinorityACIController",
    "InterleavedDelayACIController",
    "AgACIMinorityController",
    "DtACIMinorityController",
    "UncalibratedThresholdController",
    "build_all_controllers",
    "evaluate_conformal_stream",
    "asymmetric_expected_cost",
    "friedman_nemenyi_summary",
    "verify_theorem1_marginal_collapse",
    "verify_theorem2_delayed_fnr_bound",
    "verify_theorem3_smote_leakage_inflation",
]
