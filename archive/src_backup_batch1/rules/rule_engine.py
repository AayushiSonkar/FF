"""
FairStrike - rule_engine.py
Rule engine: computer vision only provides FACTS (ShotInfo); this module decides VALID or FOUL.

Every rule documents its detection LIMITATION and returns: rule name, PASS/FOUL, reason and
evidence information (the measured facts behind the decision).

These are PROTOTYPE rules. They make no claim to match official carrom federation rules, and only
rules that can be derived (to some extent) from visual facts are included. Other rules
(e.g. coin touch, due, queen cover) are future scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    is_in_baseline_zone,
    pocket_centers,
    pocket_radius,
)
from src.objects.detection_common import distance
from src.shot.shot_detector import ShotInfo

STATUS_PASS = "PASS"
STATUS_FOUL = "FOUL"
STATUS_NOT_EVALUATED = "NOT_EVALUATED"

RESULT_VALID = "VALID"
RESULT_FOUL = "FOUL"

EDGE_MARGIN_RATIO = 0.06  # "near the board edge" = within 6% of the board size


@dataclass(frozen=True)
class RuleContext:
    """Facts that the rules need."""

    shot: ShotInfo
    board_size: int = BOARD_VIEW_SIZE


@dataclass(frozen=True)
class RuleOutcome:
    rule_id: str
    name: str
    status: str
    message: str
    limitation: str
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Verdict:
    """Final result: VALID or FOUL, plus all rule outcomes."""

    result: str
    outcomes: List[RuleOutcome] = field(default_factory=list)

    @property
    def violations(self) -> List[RuleOutcome]:
        return [o for o in self.outcomes if o.status == STATUS_FOUL]

    @property
    def primary_rule_id(self) -> Optional[str]:
        return self.violations[0].rule_id if self.violations else None

    @property
    def is_foul(self) -> bool:
        return self.result == RESULT_FOUL


class Rule(Protocol):
    rule_id: str
    name: str
    description: str
    limitation: str

    def check(self, context: RuleContext) -> RuleOutcome: ...


class _BaseRule:
    rule_id = ""
    name = ""
    description = ""
    limitation = ""

    def _outcome(self, status: str, message: str, evidence: Optional[Dict[str, Any]] = None) -> RuleOutcome:
        return RuleOutcome(self.rule_id, self.name, status, message, self.limitation, evidence or {})


def _nearest_pocket_distance(point, size: int) -> float:
    return min(distance(point, p) for p in pocket_centers(size))


def _edge_distance(point, size: int) -> float:
    x, y = point
    return min(x, y, size - x, size - y)


class StrikerPocketedRule(_BaseRule):
    rule_id = "R001"
    name = "Striker pocketed"
    description = "At the end of the shot the striker is not visible and its last position is near a pocket."
    limitation = (
        "A striker hidden by a hand or glare, or a missed detection, can look like pocketing. "
        "Therefore it is a FOUL only when the last position is near a pocket."
    )

    def check(self, context: RuleContext) -> RuleOutcome:
        shot = context.shot
        facts = {"striker_visible_at_end": shot.striker_visible_at_end, "striker_end": shot.striker_end}
        if shot.striker_visible_at_end:
            return self._outcome(STATUS_PASS, "The striker is visible on the board at the end of the shot.", facts)
        if shot.striker_end is None:
            return self._outcome(STATUS_NOT_EVALUATED, "The last striker position is unknown.", facts)
        nearest = _nearest_pocket_distance(shot.striker_end, context.board_size)
        facts["nearest_pocket_distance_px"] = round(nearest, 1)
        if nearest <= pocket_radius(context.board_size) * 2.0:
            return self._outcome(STATUS_FOUL, "The striker disappeared near a pocket: treated as striker pocketed.", facts)
        return self._outcome(
            STATUS_NOT_EVALUATED,
            "The striker is not visible but not near a pocket (possible occlusion or detection loss).",
            facts,
        )


class StrikerPlacementRule(_BaseRule):
    rule_id = "R002"
    name = "Invalid striker placement"
    description = "Before the shot starts, the striker must be inside the baseline zone."
    limitation = (
        "The baseline zone is an approximation (based on board ratios), not the exact official line. "
        "If the calibration is wrong, the placement will be judged wrongly."
    )

    def check(self, context: RuleContext) -> RuleOutcome:
        start = context.shot.striker_start
        facts = {"striker_start": start}
        if start is None:
            return self._outcome(STATUS_FOUL, "No valid striker placement was detected before the shot.", facts)
        if is_in_baseline_zone(start, context.board_size):
            return self._outcome(STATUS_PASS, "The striker was inside the baseline zone.", facts)
        return self._outcome(STATUS_FOUL, "The striker was outside the baseline zone before the shot.", facts)


class IllegalShotStateRule(_BaseRule):
    rule_id = "R003"
    name = "Illegal shot state (movement never settled)"
    description = "The shot never 'settled' (no sign of objects stopping within the maximum time)."
    limitation = (
        "Continuous motion noise, lighting flicker or tracking jitter can also cause a timeout. "
        "This is a prototype rule: review the FOUL manually using the evidence image."
    )

    def check(self, context: RuleContext) -> RuleOutcome:
        facts = {"shot_status": context.shot.status, "duration_frames": context.shot.duration_frames}
        if "timeout" in context.shot.anomalies:
            return self._outcome(STATUS_FOUL, "The shot did not complete within the maximum time (invalid shot state).", facts)
        return self._outcome(STATUS_PASS, "The shot completed normally.", facts)


class StrikerOutOfBoundsRule(_BaseRule):
    rule_id = "R004"
    name = "Striker out of bounds"
    description = "The striker vanished at the board edge (away from the pockets), i.e. it left the playing area."
    limitation = (
        "Based only on the last position where the striker was seen. A hand or glare near the board edge can "
        "look the same, so the result must be reviewed using the evidence image."
    )

    def check(self, context: RuleContext) -> RuleOutcome:
        shot, size = context.shot, context.board_size
        facts = {"striker_visible_at_end": shot.striker_visible_at_end, "striker_end": shot.striker_end}
        if shot.striker_visible_at_end or shot.striker_end is None:
            return self._outcome(STATUS_PASS, "No out-of-bounds condition was detected.", facts)
        near_pocket = _nearest_pocket_distance(shot.striker_end, size) <= pocket_radius(size) * 2.0
        edge = _edge_distance(shot.striker_end, size)
        facts["edge_distance_px"] = round(edge, 1)
        if not near_pocket and edge <= size * EDGE_MARGIN_RATIO:
            return self._outcome(STATUS_FOUL, "The striker left the board near the edge (not at a pocket).", facts)
        return self._outcome(STATUS_PASS, "No out-of-bounds condition was detected.", facts)


def default_rules() -> List[Rule]:
    return [StrikerPocketedRule(), StrikerPlacementRule(), IllegalShotStateRule(), StrikerOutOfBoundsRule()]


class RuleEngine:
    """Runs the rules and produces the VALID/FOUL verdict.

    Rules are configurable: pass your own list, or `disabled_rule_ids` to switch rules off.
    """

    def __init__(self, rules: Optional[Sequence[Rule]] = None, disabled_rule_ids: Iterable[str] = ()) -> None:
        disabled = set(disabled_rule_ids)
        chosen = list(rules) if rules is not None else default_rules()
        self.rules: List[Rule] = [r for r in chosen if r.rule_id not in disabled]

    def evaluate(self, context: RuleContext) -> Verdict:
        outcomes = [rule.check(context) for rule in self.rules]
        foul = any(o.status == STATUS_FOUL for o in outcomes)
        return Verdict(RESULT_FOUL if foul else RESULT_VALID, outcomes)
