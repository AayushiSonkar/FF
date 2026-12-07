from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    get_striker_baseline_side,
    is_in_baseline_zone,
    pocket_centers,
    pocket_radius,
)
from src.objects.detection_common import distance
from src.shot.shot_detector import ShotInfo

STATUS_PASS = "PASS"
STATUS_FOUL = "FOUL"
STATUS_NEEDS_REVIEW = "NEEDS_REVIEW"
STATUS_UNKNOWN = "UNKNOWN"
STATUS_NOT_EVALUATED = "NOT_EVALUATED"

RESULT_VALID = "VALID"
RESULT_FOUL = "FOUL"
RESULT_NEEDS_REVIEW = "NEEDS_REVIEW"
RESULT_UNKNOWN = "UNKNOWN"

EDGE_MARGIN_RATIO = 0.06  # "near the board edge" = within 6% of the board size
# The detector stops seeing an object once it is inside 1.5 x pocket radius of a pocket, so the LAST position at which a
# pocketed striker was seen is up to that distance plus one frame of movement away from the pocket centre.
POCKET_REACH = 2.5  # in pocket radii


@dataclass(frozen=True)
class RuleContext:
    """Facts that the rules need."""

    shot: ShotInfo
    board_size: int = BOARD_VIEW_SIZE
    queen_pending_cover: bool = False
    queen_claimer: Optional[str] = None
    active_player: Optional[str] = None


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
    """Final result: VALID, FOUL, or NEEDS_REVIEW, plus all rule outcomes."""

    result: str
    outcomes: List[RuleOutcome] = field(default_factory=list)
    confidence: float = 1.0
    reason: str = ""

    @property
    def violations(self) -> List[RuleOutcome]:
        return [o for o in self.outcomes if o.status == STATUS_FOUL]

    @property
    def needs_review_items(self) -> List[RuleOutcome]:
        return [o for o in self.outcomes if o.status == STATUS_NEEDS_REVIEW]

    @property
    def primary_rule_id(self) -> Optional[str]:
        if self.violations:
            return self.violations[0].rule_id
        if self.needs_review_items:
            return self.needs_review_items[0].rule_id
        return None

    @property
    def is_foul(self) -> bool:
        return self.result == RESULT_FOUL

    @property
    def is_needs_review(self) -> bool:
        return self.result in (RESULT_NEEDS_REVIEW, RESULT_UNKNOWN)

    @property
    def is_unknown(self) -> bool:
        return self.result in (RESULT_UNKNOWN, RESULT_NEEDS_REVIEW)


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
    description = "At the end of the shot the striker is not visible and its last position is near a pocket with confirmed velocity."
    limitation = (
        "A striker hidden by a hand, glare, camera frame drop, or tracking loss can resemble pocketing. "
        "Therefore it is a FOUL only when clear visual evidence confirms pocketing; uncertain cases require review."
    )

    def check(self, context: RuleContext) -> RuleOutcome:
        shot = context.shot
        facts = {
            "striker_visible_at_end": shot.striker_visible_at_end,
            "striker_end": shot.striker_end,
            "striker_start": shot.striker_start,
            "max_striker_speed": getattr(shot, "max_striker_speed", 0.0),
        }
        if shot.striker_visible_at_end:
            return self._outcome(STATUS_PASS, "The striker is visible on the board at the end of the shot.", facts)
        if shot.striker_end is None:
            return self._outcome(STATUS_NOT_EVALUATED, "The last striker position is unknown.", facts)
        nearest = _nearest_pocket_distance(shot.striker_end, context.board_size)
        facts["nearest_pocket_distance_px"] = round(nearest, 1)

        # Also check projected trajectory into a pocket for fast shots where the final
        # visible frame before entering pocket exclusion (> pocket_radius*1.5) was 68..125px away.
        pr = pocket_radius(context.board_size)
        vel = getattr(shot, "striker_end_velocity", (0.0, 0.0)) or (0.0, 0.0)
        vel_mag = (float(vel[0]) ** 2 + float(vel[1]) ** 2) ** 0.5
        traj_into_pocket = False
        if vel_mag >= 4.0 and nearest <= pr * 4.5:
            pockets = pocket_centers(context.board_size)
            sx, sy = float(shot.striker_end[0]), float(shot.striker_end[1])
            vx, vy = float(vel[0]), float(vel[1])
            best_proj = min(
                distance((sx + vx * t, sy + vy * t), p)
                for p in pockets
                for t in (0.5, 1.0, 1.5, 2.0)
            )
            if best_proj <= pr * 1.9:
                traj_into_pocket = True
                facts["projected_pocket_distance_px"] = round(best_proj, 1)

        # Disappearance far from any pocket (without inward trajectory) is not a pocketing event
        if nearest > pr * POCKET_REACH and not traj_into_pocket:
            return self._outcome(
                STATUS_NOT_EVALUATED,
                "The striker is not visible but not near a pocket (possible occlusion or detection loss).",
                facts,
            )

        # --- EVALUATE VISUAL EVIDENCE INTEGRITY (Prevent false fouls) ---
        # 1. Check for explicit anomaly flags (hand occlusion, tracking loss, frame drops, uncertain disappearance)
        uncertain_flags = {
            "hand_occlusion",
            "tracking_loss",
            "frame_drop",
            "frame_loss",
            "uncertain_disappearance",
            "detection_loss",
            "striker_start_unknown",
        }
        detected_anomalies = [a for a in getattr(shot, "anomalies", []) if a in uncertain_flags]
        if detected_anomalies:
            facts["anomalies"] = detected_anomalies
            return self._outcome(
                STATUS_NEEDS_REVIEW,
                f"Striker disappeared near pocket ({facts['nearest_pocket_distance_px']}px) but visual evidence is inconclusive ({', '.join(detected_anomalies)}). Requires umpire review.",
                facts,
            )

        # 2. Check shot speed/dynamics: a genuine pocketing event requires significant flick velocity
        # If speed is near zero (< 2.5 px/frame), it indicates hand occlusion, shadow shift, or tracking jitter
        speed = getattr(shot, "max_striker_speed", 0.0)
        if speed < 2.5:
            facts["low_speed_warning"] = True
            return self._outcome(
                STATUS_NEEDS_REVIEW,
                f"Striker disappeared near pocket ({facts['nearest_pocket_distance_px']}px) without sufficient flick velocity (max speed {speed:.1f} px/frame). Possible hand occlusion; requires umpire review.",
                facts,
            )

        # 3. Check start position availability
        if shot.striker_start is None:
            return self._outcome(
                STATUS_NEEDS_REVIEW,
                "Striker start position unverified before disappearance near pocket. Requires umpire review.",
                facts,
            )

        # 4. Confirmed striker pocket foul: verified start, sufficient flick speed, no occlusion anomalies, and end position near pocket hole
        return self._outcome(
            STATUS_FOUL,
            "The striker disappeared near a pocket with confirmed shot velocity: treated as striker pocketed.",
            facts,
        )


class StrikerPlacementRule(_BaseRule):
    rule_id = "R002"
    name = "Invalid striker placement"
    description = "Before the shot starts, the striker must be inside the active player's baseline zone."
    limitation = (
        "The baseline zone is an approximation (based on board ratios), not the exact official line. "
        "If the calibration is wrong, the placement will be judged wrongly."
    )

    def check(self, context: RuleContext) -> RuleOutcome:
        start = context.shot.striker_start
        active_player = getattr(context, "active_player", None)
        facts = {
            "striker_start": start,
            "baseline_side": getattr(context.shot, "baseline_side", "unknown"),
            "active_player": active_player,
        }
        if start is None or "striker_start_unknown" in context.shot.anomalies:
            return self._outcome(
                STATUS_NEEDS_REVIEW,
                "Striker placement was not observed before the shot started (needs umpire review).",
                facts,
            )
        if not is_in_baseline_zone(start, context.board_size):
            return self._outcome(STATUS_FOUL, "The striker was outside the baseline zone before the shot.", facts)
        if active_player in ("player1", "player2"):
            actual_side = getattr(context.shot, "baseline_side", "unknown")
            if actual_side not in ("player1", "player2"):
                actual_side = get_striker_baseline_side(start, context.board_size)
            if actual_side in ("player1", "player2") and actual_side != active_player:
                return self._outcome(
                    STATUS_NEEDS_REVIEW,
                    (
                        f"Striker started on {actual_side} baseline during {active_player}'s turn; "
                        "flagged as wrong-baseline ambiguity (requires review, turn not switched)."
                    ),
                    facts,
                )
        return self._outcome(STATUS_PASS, "The striker was inside the valid baseline zone.", facts)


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
        near_pocket = _nearest_pocket_distance(shot.striker_end, size) <= pocket_radius(size) * POCKET_REACH
        edge = _edge_distance(shot.striker_end, size)
        facts["edge_distance_px"] = round(edge, 1)
        if not near_pocket and edge <= size * EDGE_MARGIN_RATIO:
            return self._outcome(STATUS_FOUL, "The striker left the board near the edge (not at a pocket).", facts)
        return self._outcome(STATUS_PASS, "No out-of-bounds condition was detected.", facts)


class QueenNotCoveredRule(_BaseRule):
    rule_id = "R005"
    name = "Queen not covered (prototype)"
    description = (
        "If the queen is pocketed, the same player must pocket one of their own coins "
        "in the same shot or a following shot to 'cover' the queen. "
        "This rule is flagged as NEEDS_REVIEW because tracking queen coverage across "
        "multiple shots requires persistent game state beyond one-shot evaluation."
    )
    limitation = (
        "PROTOTYPE LIMITATION: This rule only flags the queen pocketing event as "
        "NEEDS_REVIEW for umpire confirmation when not covered in the same shot. "
        "Full automatic cover enforcement across consecutive shots requires umpire confirmation."
    )

    def check(self, context: RuleContext) -> RuleOutcome:
        pocketed = context.shot.pocketed_coins
        facts = {
            "pocketed_coins": pocketed,
            "queen_pocketed": "queen" in pocketed,
            "queen_pending_cover": context.queen_pending_cover,
        }
        # Case 1: Player was on a cover shot (queen was already pending cover from previous shot)
        if context.queen_pending_cover:
            other_coins = [c for c in pocketed if c != "queen"]
            if other_coins:
                return self._outcome(
                    STATUS_PASS,
                    f"Queen successfully covered on follow-up shot by pocketing: {', '.join(other_coins)}.",
                    facts,
                )
            return self._outcome(
                STATUS_NEEDS_REVIEW,
                "Queen cover failed on follow-up shot: no covering coin pocketed. Queen returns to center.",
                facts,
            )

        # Case 2: Queen pocketed in the current shot
        if "queen" in pocketed:
            other_coins = [c for c in pocketed if c != "queen"]
            if other_coins:
                return self._outcome(
                    STATUS_PASS,
                    "Queen pocketed and covered in the same shot.",
                    facts,
                )
            return self._outcome(
                STATUS_NEEDS_REVIEW,
                "Queen pocketed but cover not confirmed in this shot. Umpire must verify cover in next shot.",
                facts,
            )
        return self._outcome(STATUS_PASS, "No queen pocketed in this shot.", facts)


def default_rules() -> List[Rule]:
    return [StrikerPocketedRule(), StrikerPlacementRule(), IllegalShotStateRule(), StrikerOutOfBoundsRule()]


def all_rules() -> List[Rule]:
    """Returns all available rules including prototype/advanced rules (R001-R005)."""
    return default_rules() + [QueenNotCoveredRule()]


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
        base_conf = float(getattr(context.shot, "evidence_confidence", 1.0))
        if any(o.status == STATUS_FOUL for o in outcomes):
            first = next(o for o in outcomes if o.status == STATUS_FOUL)
            return Verdict(RESULT_FOUL, outcomes, confidence=base_conf, reason=first.message)
        if any(o.status == STATUS_NEEDS_REVIEW for o in outcomes):
            first = next(o for o in outcomes if o.status == STATUS_NEEDS_REVIEW)
            return Verdict(RESULT_NEEDS_REVIEW, outcomes, confidence=min(base_conf, 0.65), reason=first.message)

        # Evidence integrity gate: never default to VALID when evidence is missing or ambiguous.
        shot = context.shot
        anoms = set(getattr(shot, "anomalies", []) or [])
        if "frame_drop" in anoms or "hand_occlusion" in anoms:
            return Verdict(
                RESULT_UNKNOWN,
                outcomes,
                confidence=0.35,
                reason=f"Insufficient visual evidence ({', '.join(sorted(anoms))}).",
            )
        if shot.striker_start is None or base_conf < 0.60:
            return Verdict(
                RESULT_UNKNOWN,
                outcomes,
                confidence=min(base_conf, 0.4),
                reason="Striker start position or visual evidence confidence is too low to certify shot.",
            )
        moved_ids = getattr(shot, "moved_coin_ids", []) or []
        if float(getattr(shot, "max_striker_speed", 0.0)) < 3.0 and not moved_ids:
            return Verdict(
                RESULT_UNKNOWN,
                outcomes,
                confidence=0.35,
                reason="Insufficient striker movement evidence (possible noise or incomplete trajectory).",
            )

        pockets = getattr(shot, "pocketed_coins", []) or []
        coins_before = int(getattr(shot, "coins_before", 0) or 0)
        coins_after = int(getattr(shot, "coins_after", 0) or 0)
        lost_ids = getattr(shot, "lost_coin_ids", []) or []
        if (
            coins_before > 0
            and len(lost_ids) > len(pockets)
            and (coins_before - coins_after) > len(pockets)
        ):
            reason = (
                f"Coin count mismatch without matching pocket: {coins_before - coins_after} coin(s) vanished "
                f"(before={coins_before}, after={coins_after}, pocketed={len(pockets)})."
            )
            return Verdict(RESULT_UNKNOWN, outcomes, confidence=0.35, reason=reason)

        # Cross-check pocket claims against settled before/after coin counts (Req 4)
        if pockets and coins_before > 0 and coins_after >= coins_before:
            return Verdict(
                RESULT_UNKNOWN,
                outcomes,
                confidence=0.40,
                reason=(
                    f"Pocket claim {pockets} conflicts with settled board counts "
                    f"(before={coins_before}, after={coins_after})."
                ),
            )
        before_by_color = getattr(shot, "coins_before_by_color", None) or {}
        after_by_color = getattr(shot, "coins_after_by_color", None) or {}
        if pockets and before_by_color and after_by_color and (coins_before - coins_after) == len(pockets):
            for color in ("black", "white", "queen"):
                claimed_n = pockets.count(color)
                if claimed_n > 0:
                    before_n = int(before_by_color.get(color, 0))
                    after_n = int(after_by_color.get(color, 0))
                    if before_n > 0 and (before_n - after_n) < claimed_n and (coins_before - coins_after) < claimed_n:
                        return Verdict(
                            RESULT_UNKNOWN,
                            outcomes,
                            confidence=0.40,
                            reason=f"Color count mismatch for pocketed {color}: {before_n} -> {after_n}.",
                        )

        summary = (
            f"Legal shot with verified pocketed coin(s): {', '.join(pockets)}."
            if pockets
            else "Legal shot with no coin pocketed (verified before/after board counts)."
        )
        return Verdict(RESULT_VALID, outcomes, confidence=base_conf, reason=summary)
