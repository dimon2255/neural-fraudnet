"""What a decision costs, and two ways of deciding with that in mind.

Precision and recall describe a cut without saying whether it is a good one.
That depends on what the two kinds of mistake cost. Here the cost is counted
in money, under two assumptions that are stated and not measured:

- a fraud that is not flagged costs its amount, plus a fixed fee for handling it;
- a genuine transaction that is flagged costs a fixed amount: an annoyed
  customer, a sale that may be lost, someone's time to check it.

A fraud that is flagged and a genuine transaction that is left alone cost
nothing. The two fixed numbers are settings; change them and the best cut moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Costs", "cheapest_cut", "cost_of", "expected_cost_rule"]


@dataclass(frozen=True)
class Costs:
    """The two assumed prices, in the currency of the amounts."""

    false_alarm: float = 10.0  # flagging one genuine transaction
    missed_fraud_fee: float = 20.0  # paid on top of the amount of each fraud that gets through

    def __post_init__(self) -> None:
        if self.false_alarm < 0 or self.missed_fraud_fee < 0:
            raise ValueError("costs cannot be negative")


def _columns(labels, amounts) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    amount = np.asarray(amounts, dtype=np.float64).reshape(-1)
    if y.size != amount.size:
        raise ValueError(f"{y.size} labels but {amount.size} amounts")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0 or 1")
    if not (amount >= 0).all():  # also refuses NaN
        raise ValueError("amounts must be numbers that are not negative")
    return y, amount


def cost_of(labels, amounts, flagged, costs: Costs) -> float:
    """The total cost of one decision: `flagged` says, row by row, which were flagged.

        cost = sum over missed frauds of (amount + fee)  +  false alarms * false-alarm cost

    Flagging nothing costs every fraud's amount and fee. That figure is the
    one to compare any decision with: a model is worth what it saves against it.
    """
    y, amount = _columns(labels, amounts)
    flagged = np.asarray(flagged, dtype=bool).reshape(-1)
    if flagged.size != y.size:
        raise ValueError(f"{y.size} labels but {flagged.size} decisions")
    fraud = y == 1.0
    missed = fraud & ~flagged
    false_alarms = int(np.sum(~fraud & flagged))
    return float(np.sum(amount[missed] + costs.missed_fraud_fee) + false_alarms * costs.false_alarm)


def cheapest_cut(labels, scores, amounts, costs: Costs) -> tuple[float, float]:
    """Try every cut and return the one with the lowest total cost, with that cost.

    The cut is a score: flag every row with `score >= cut`. Every distinct
    score is tried, and so is flagging nothing, for which the cut returned is
    the smallest number above the highest score. When several cuts cost the
    same, the highest of them is returned, the one that flags the fewest rows.
    "The same" allows for rounding: costs are sums of many amounts, and two
    sums that are equal on paper can differ in their last digit.

    This needs no probabilities, only an order, and it finds the best single
    cut for the rows it is given. Two limits come with that. It is the best
    cut for these rows, and on other rows another cut may be cheaper, the more
    so the fewer frauds it was chosen on. And one cut for every transaction
    cannot treat a payment of 2,000 differently from a payment of 1, although
    missing the first costs far more. `expected_cost_rule` can.
    """
    y, amount = _columns(labels, amounts)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if s.size != y.size:
        raise ValueError(f"{y.size} labels but {s.size} scores")
    if s.size == 0 or np.isnan(s).any():
        raise ValueError("scores must be numbers, and there must be at least one")

    order = np.argsort(-s, kind="stable")
    y_sorted, s_sorted = y[order], s[order]
    # What a fraud costs when it is missed, and so what flagging it saves.
    loss = y_sorted * (amount[order] + costs.missed_fraud_fee)
    last_of_run = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])

    saved = np.cumsum(loss)[last_of_run]
    false_alarms = np.cumsum(1.0 - y_sorted)[last_of_run]
    flag_nothing = loss.sum()
    # Entry 0 is flagging nothing; entry i + 1 is the cut at the i-th distinct score.
    cost = np.r_[flag_nothing, flag_nothing - saved + false_alarms * costs.false_alarm]
    cuts = np.r_[np.nextafter(s_sorted[0], np.inf), s_sorted[last_of_run]]

    # The first cut whose cost is the lowest, give or take rounding: the highest such cut.
    lowest = cost.min()
    best = int(np.flatnonzero(cost <= lowest + 1e-9 * max(1.0, abs(lowest)))[0])
    return float(cuts[best]), float(cost[best])


def expected_cost_rule(probabilities, amounts, costs: Costs) -> np.ndarray:
    """Flag a transaction when letting it through is expected to cost more than stopping it.

    With p the probability that the transaction is a fraud:

        letting it through costs, on average:   p * (amount + fee)
        stopping it costs, on average:          (1 - p) * false-alarm cost

    Flag when the first is larger. For an amount of 10, a fee of 20 and a
    false-alarm cost of 10, that is from p = 0.25. For an amount of 1,000 it
    is from p = 0.0097: a large payment is worth stopping on much thinner
    evidence. A single cut cannot do that.

    The rule is only as good as p. It treats p as a real probability, so it
    needs calibrated ones (see `calibration.py`): a model whose 0.25 means
    "one in fifty" would flag far too much.

    Returns one True or False per row.
    """
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    amount = np.asarray(amounts, dtype=np.float64).reshape(-1)
    if p.size != amount.size:
        raise ValueError(f"{p.size} probabilities but {amount.size} amounts")
    if not ((p >= 0) & (p <= 1)).all():  # also refuses NaN
        raise ValueError("probabilities must lie between 0 and 1")
    return p * (amount + costs.missed_fraud_fee) > (1.0 - p) * costs.false_alarm
