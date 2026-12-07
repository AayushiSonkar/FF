"""UNIT TEST: rule engine (facts in -> VALID/FOUL out)."""

from src.rules.rule_engine import (
    RESULT_FOUL,
    RESULT_NEEDS_REVIEW,
    RESULT_VALID,
    STATUS_FOUL,
    STATUS_NEEDS_REVIEW,
    STATUS_NOT_EVALUATED,
    STATUS_PASS,
    RuleContext,
    RuleEngine,
)
from src.shot.shot_detector import ShotInfo


def make_shot(**overrides):
    base = dict(
        shot_number=1, status="complete", start_frame=1, end_frame=20,
        striker_start=(300.0, 520.0), striker_end=(300.0, 300.0),
        striker_visible_at_end=True, max_striker_speed=8.0,
        moved_coin_ids=[2], lost_coin_ids=[], coins_before=2, coins_after=2, anomalies=[],
    )
    base.update(overrides)
    return ShotInfo(**base)


def evaluate(**overrides):
    return RuleEngine().evaluate(RuleContext(make_shot(**overrides)))


def status_of(verdict, rule_id):
    return next(o.status for o in verdict.outcomes if o.rule_id == rule_id)


def test_normal_shot_is_valid():
    verdict = evaluate()
    assert verdict.result == RESULT_VALID and not verdict.is_foul and verdict.violations == []
    assert all(o.status == STATUS_PASS for o in verdict.outcomes)


def test_striker_pocketed_is_foul():
    verdict = evaluate(striker_visible_at_end=False, striker_end=(30.0, 575.0))
    assert verdict.result == RESULT_FOUL and verdict.primary_rule_id == "R001"
    assert status_of(verdict, "R001") == STATUS_FOUL


def test_striker_missing_far_from_pocket_is_not_evaluated_not_foul():
    verdict = evaluate(striker_visible_at_end=False, striker_end=(300.0, 300.0))
    assert status_of(verdict, "R001") == STATUS_NOT_EVALUATED
    assert verdict.result == RESULT_VALID


def test_invalid_striker_placement_is_foul():
    verdict = evaluate(striker_start=(300.0, 300.0))
    assert verdict.primary_rule_id == "R002" and verdict.is_foul


def test_unknown_striker_start_needs_review():
    verdict = evaluate(striker_start=None)
    assert status_of(verdict, "R002") == STATUS_NEEDS_REVIEW
    assert verdict.result == RESULT_NEEDS_REVIEW
    assert verdict.is_needs_review
    assert not verdict.is_foul


def test_timeout_is_illegal_shot_state():
    verdict = evaluate(status="timeout", anomalies=["timeout"])
    assert status_of(verdict, "R003") == STATUS_FOUL


def test_multiple_violations_are_all_listed():
    verdict = evaluate(striker_start=(300.0, 300.0), striker_visible_at_end=False, striker_end=(20.0, 20.0))
    assert {v.rule_id for v in verdict.violations} == {"R001", "R002"}


def test_every_rule_documents_its_limitation():
    for rule in RuleEngine().rules:
        assert rule.rule_id and rule.name and rule.description and rule.limitation
    for outcome in evaluate().outcomes:
        assert outcome.limitation


def test_engine_accepts_custom_rule_list():
    assert RuleEngine(rules=[]).evaluate(RuleContext(make_shot())).result == RESULT_VALID


def test_striker_out_of_bounds_near_edge_is_foul():
    verdict = evaluate(striker_visible_at_end=False, striker_end=(300.0, 12.0))
    assert status_of(verdict, "R004") == STATUS_FOUL and verdict.is_foul
    assert status_of(verdict, "R001") == STATUS_NOT_EVALUATED  # not near a pocket


def test_edge_near_pocket_is_pocketed_not_out_of_bounds():
    verdict = evaluate(striker_visible_at_end=False, striker_end=(20.0, 300.0 * 0 + 40.0))
    assert status_of(verdict, "R001") == STATUS_FOUL
    assert status_of(verdict, "R004") == STATUS_PASS


def test_every_outcome_returns_evidence_information():
    verdict = evaluate(striker_visible_at_end=False, striker_end=(30.0, 575.0))
    for outcome in verdict.outcomes:
        assert isinstance(outcome.evidence, dict) and outcome.evidence
    assert "nearest_pocket_distance_px" in next(o for o in verdict.outcomes if o.rule_id == "R001").evidence


def test_rules_can_be_disabled():
    engine = RuleEngine(disabled_rule_ids=["R002"])
    verdict = engine.evaluate(RuleContext(make_shot(striker_start=(300.0, 300.0))))
    assert [r.rule_id for r in engine.rules] == ["R001", "R003", "R004"]
    assert verdict.result == RESULT_VALID


def test_all_rules_contains_r001_to_r005():
    from src.rules.rule_engine import all_rules
    rules = all_rules()
    assert [r.rule_id for r in rules] == ["R001", "R002", "R003", "R004", "R005"]


def test_queen_not_covered_flags_needs_review():
    from src.rules.rule_engine import QueenNotCoveredRule, all_rules
    engine = RuleEngine(all_rules())
    shot = make_shot(pocketed_coins=["queen"])
    verdict = engine.evaluate(RuleContext(shot))
    assert status_of(verdict, "R005") == STATUS_NEEDS_REVIEW
    assert verdict.is_needs_review


def test_queen_covered_in_same_shot_passes():
    from src.rules.rule_engine import all_rules
    engine = RuleEngine(all_rules())
    shot = make_shot(pocketed_coins=["queen", "black"], coins_before=2, coins_after=0)
    verdict = engine.evaluate(RuleContext(shot))
    assert status_of(verdict, "R005") == STATUS_PASS
    assert verdict.result == RESULT_VALID


def test_no_queen_pocketed_passes_r005():
    from src.rules.rule_engine import all_rules
    engine = RuleEngine(all_rules())
    shot = make_shot(pocketed_coins=["white"])
    verdict = engine.evaluate(RuleContext(shot))
    assert status_of(verdict, "R005") == STATUS_PASS


# ---------------------------------------------------------------------------
# Tests: Distinguishing confirmed pocket foul from false foul risks
# ---------------------------------------------------------------------------

def test_r001_hand_occlusion_near_pocket_returns_needs_review():
    """Striker disappears near pocket but hand occlusion was flagged -> NEEDS_REVIEW, not FOUL."""
    verdict = evaluate(
        striker_visible_at_end=False,
        striker_end=(30.0, 575.0),
        anomalies=["hand_occlusion"],
        max_striker_speed=8.0,
    )
    assert status_of(verdict, "R001") == STATUS_NEEDS_REVIEW
    assert verdict.result == RESULT_NEEDS_REVIEW
    assert not verdict.is_foul


def test_r001_tracking_loss_near_pocket_returns_needs_review():
    """Striker disappears near pocket due to tracking loss -> NEEDS_REVIEW, not FOUL."""
    verdict = evaluate(
        striker_visible_at_end=False,
        striker_end=(30.0, 575.0),
        anomalies=["tracking_loss"],
        max_striker_speed=8.0,
    )
    assert status_of(verdict, "R001") == STATUS_NEEDS_REVIEW
    assert verdict.result == RESULT_NEEDS_REVIEW
    assert not verdict.is_foul


def test_r001_frame_drop_near_pocket_returns_needs_review():
    """Striker disappears near pocket during camera frame drop -> NEEDS_REVIEW, not FOUL."""
    verdict = evaluate(
        striker_visible_at_end=False,
        striker_end=(30.0, 575.0),
        anomalies=["frame_drop"],
        max_striker_speed=8.0,
    )
    assert status_of(verdict, "R001") == STATUS_NEEDS_REVIEW
    assert verdict.result == RESULT_NEEDS_REVIEW
    assert not verdict.is_foul


def test_r001_uncertain_disappearance_near_pocket_returns_needs_review():
    """Striker disappears near pocket with uncertain disappearance flag -> NEEDS_REVIEW, not FOUL."""
    verdict = evaluate(
        striker_visible_at_end=False,
        striker_end=(30.0, 575.0),
        anomalies=["uncertain_disappearance"],
        max_striker_speed=8.0,
    )
    assert status_of(verdict, "R001") == STATUS_NEEDS_REVIEW
    assert verdict.result == RESULT_NEEDS_REVIEW
    assert not verdict.is_foul


def test_r001_low_speed_disappearance_near_pocket_returns_needs_review():
    """Striker disappears near pocket without flick velocity (e.g. hand placed on striker) -> NEEDS_REVIEW."""
    verdict = evaluate(
        striker_visible_at_end=False,
        striker_end=(30.0, 575.0),
        anomalies=[],
        max_striker_speed=1.2,  # very low speed, not a real flick
    )
    assert status_of(verdict, "R001") == STATUS_NEEDS_REVIEW
    assert verdict.result == RESULT_NEEDS_REVIEW
    assert not verdict.is_foul


def test_r001_unverified_start_position_near_pocket_returns_needs_review():
    """Striker start position was unknown before disappearing near pocket -> NEEDS_REVIEW."""
    verdict = evaluate(
        striker_visible_at_end=False,
        striker_start=None,
        striker_end=(30.0, 575.0),
        anomalies=[],
        max_striker_speed=8.0,
    )
    assert status_of(verdict, "R001") == STATUS_NEEDS_REVIEW
    assert verdict.result == RESULT_NEEDS_REVIEW
    assert not verdict.is_foul


def test_r001_confirmed_pocket_with_solid_evidence_returns_foul():
    """Striker enters pocket with high speed, verified start, and no anomalies -> confirmed FOUL."""
    verdict = evaluate(
        striker_visible_at_end=False,
        striker_start=(300.0, 520.0),
        striker_end=(30.0, 575.0),
        anomalies=[],
        max_striker_speed=15.0,
    )
    assert status_of(verdict, "R001") == STATUS_FOUL
    assert verdict.result == RESULT_FOUL
    assert verdict.is_foul

