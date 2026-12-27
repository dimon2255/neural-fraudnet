"""Measuring a model from its scores.

Everything here works on three arrays, one value per transaction: the model's
score, the label, and the amount. Nothing here knows where a score came from,
so the engine's network, the PyTorch network and a tree model are all
measured by the same code. Only NumPy is needed.

    curves.py        the precision-recall curve
    calibration.py   whether the probabilities can be taken at their word
    cost.py          what a decision costs, and the cut that costs least
    bootstrap.py     how far a measurement would move on other rows
    scores.py        the file a scoring script writes and this package reads
    report.py        the choices made on validation, and the measurements

See docs/adr/005 for the decisions behind it.
"""

from .bootstrap import bootstrap_interval
from .calibration import (
    BANDS,
    Band,
    PlattScaling,
    log_loss,
    probability,
    reliability_table,
)
from .cost import Costs, cheapest_cut, cost_of, expected_cost_rule
from .curves import PrecisionRecallCurve, precision_recall_curve
from .report import Choices, choose, measure
from .scores import Scores, load_scores, save_scores

__all__ = [
    "BANDS",
    "Band",
    "Choices",
    "Costs",
    "PlattScaling",
    "PrecisionRecallCurve",
    "Scores",
    "bootstrap_interval",
    "cheapest_cut",
    "choose",
    "cost_of",
    "expected_cost_rule",
    "load_scores",
    "log_loss",
    "measure",
    "precision_recall_curve",
    "probability",
    "reliability_table",
    "save_scores",
]
