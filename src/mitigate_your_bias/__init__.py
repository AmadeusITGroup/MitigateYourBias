"""MitigateYourBias: detect bias, apply a mitigation, and produce EU AI Act evidence.

Detects group-fairness gaps in model decisions against protected attributes, narrows them
with reweighing or group thresholds, and writes a short evidence report for the EU AI Act
(Art. 10 and Art. 15).
"""

__version__ = "0.1.0"

from .criteria import DEFAULT_THRESHOLDS, evaluate_thresholds, recommend_criterion
from .detect import compare, detect_bias, mitigate_and_assess
from .evidence import ARTICLE_MAP, build_evidence, evidence_hash, to_markdown
from .metrics import METRIC_DEFS, FairnessResult, GroupResult, compute_metrics
from .mitigation import group_thresholds, reweighing

__all__ = [
    "compute_metrics",
    "FairnessResult",
    "GroupResult",
    "METRIC_DEFS",
    "recommend_criterion",
    "evaluate_thresholds",
    "DEFAULT_THRESHOLDS",
    "reweighing",
    "group_thresholds",
    "build_evidence",
    "to_markdown",
    "evidence_hash",
    "ARTICLE_MAP",
    "detect_bias",
    "compare",
    "mitigate_and_assess",
    "__version__",
]
