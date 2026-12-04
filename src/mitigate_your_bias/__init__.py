"""MitigateYourBias: measure group gaps in decisions, apply a mitigation, and write evidence.

The package measures group-fairness gaps in model decisions for protected attributes, narrows
them with reweighing or group thresholds, and writes a short report that can support
documentation for EU AI Act Articles 10 and 15. The report does not show compliance by itself.
"""

__version__ = "0.2.1"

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
