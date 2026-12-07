"""
tests/test_diagnosis_score_and_stale_ui.py

Reproducible tests requested in Diagnosis Step 5 (Tests first, no src fixes yet):
  1. Alternating P1 and P2: own coin pocketed (+1, retain turn), opponent coin pocketed
     (0 pts, pass turn), foul (-1, pass turn), clean miss (0 pts, pass turn).
  2. UNKNOWN / NEEDS_REVIEW verdict must change NOTHING (score=0, foul=0, turn unchanged,
     AND shot counters shots_player1 / shots_player2 unchanged).
  3. ShotDetector.reset() mid-match must not collide with prior shot_numbers (cause of
     silent shot drops and overwritten trace files in game_137).
  4. UI ledger panel & state resets must leave zero stale foul text ("Foul consequence")
     when an UNKNOWN / board-invalid frame or FSM/recalibrate reset follows a FOUL.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board.board_calibration import compute_calibration
from src.game_manager import create_game
from src.objects.detection_common import Detection, KIND_STRIKER
from src.pipeline import FairStrikePipeline
from src.rules.rule_engine import RESULT_FOUL, RESULT_NEEDS_REVIEW, RESULT_VALID, RuleOutcome, STATUS_FOUL, Verdict
from src.shot.shot_detector import ShotInfo
from src.turn_manager import TurnManager
from tests.conftest import make_board


IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]


def _play_shot(pipe: FairStrikePipeline, start_xy, flick_path, end_xy, coins_before, coins_during, coins_after):
    results = []
    for _ in range(4):
        results.append(pipe.process_board_view(make_board(striker=start_xy, coins=coins_before)))
    for i, sxy in enumerate(flick_path):
        c_list = coins_during[i] if i < len(coins_during) else coins_after
        results.append(pipe.process_board_view(make_board(striker=sxy, coins=c_list)))
    for _ in range(8):
        results.append(pipe.process_board_view(make_board(striker=end_xy, coins=coins_after)))
    done = [r for r in results if r.shot is not None]
    assert len(done) == 1, f"Expected 1 shot, got {len(done)}"
    return done[0]


def test_alternating_p1_and_p2_own_opponent_foul_and_miss(tmp_path):
    game = create_game(
        tmp_path,
        player1_id="p1",
        player1_name="Player 1",
        player1_color="black",
        player2_id="p2",
        player2_name="Player 2",
        player2_color="white",
        starting_player="player1",
    )
    game.require_queen_cover = False
    cal = compute_calibration(IDENTITY_CORNERS, 600)
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, enable_continuous_calibration=False)

    # 1. P1 pockets own coin (black) -> P1=1, P2=0, turn stays P1
    r1 = _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(255, 435), (210, 345), (170, 260)],
        end_xy=(170, 260),
        coins_before=[("black", (110, 110)), ("white", (485, 485))],
        coins_during=[[("black", (78, 78)), ("white", (485, 485))], [("black", (52, 52)), ("white", (485, 485))], [("white", (485, 485))]],
        coins_after=[("white", (485, 485))],
    )
    assert r1.verdict.result == RESULT_VALID
    assert (game.score_player1, game.score_player2) == (1, 0)
    assert game.current_turn == "player1"

    # 2. P1 pockets opponent coin (white) -> 0 pts to both, turn passes to P2
    r2 = _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(345, 455), (385, 390), (410, 330)],
        end_xy=(410, 330),
        coins_before=[("white", (485, 485)), ("black", (220, 220))],
        coins_during=[[("white", (520, 520)), ("black", (220, 220))], [("white", (548, 548)), ("black", (220, 220))], [("black", (220, 220))]],
        coins_after=[("black", (220, 220))],
    )
    assert r2.verdict.result == RESULT_VALID
    assert (game.score_player1, game.score_player2) == (1, 0)
    assert game.current_turn == "player2"

    # 3. P2 pockets own coin (white) -> P1=1, P2=1, turn stays P2
    r3 = _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(345, 165), (385, 245), (410, 310)],
        end_xy=(410, 310),
        coins_before=[("white", (485, 110)), ("black", (220, 220))],
        coins_during=[[("white", (520, 78)), ("black", (220, 220))], [("white", (548, 52)), ("black", (220, 220))], [("black", (220, 220))]],
        coins_after=[("black", (220, 220))],
    )
    assert r3.verdict.result == RESULT_VALID
    assert (game.score_player1, game.score_player2) == (1, 1)
    assert game.current_turn == "player2"

    # 4. P2 commits foul (striker pocketed from top baseline (300, 80) -> pocket (48, 48)) -> P2 -1 (=0), turn passes to P1
    r4 = _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(195, 70), (110, 58), (52, 50)],
        end_xy=None,
        coins_before=[("black", (220, 220))],
        coins_during=[[("black", (220, 220))]] * 3,
        coins_after=[("black", (220, 220))],
    )
    assert r4.verdict.result == RESULT_FOUL
    assert (game.score_player1, game.score_player2) == (1, 0)
    assert pipe.turn_manager.fouls_player2 == 1
    assert game.current_turn == "player1"

    # 5. P1 clean miss -> score stays (1, 0), turn passes to P2
    r5 = _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(300, 430), (300, 340), (300, 260)],
        end_xy=(300, 260),
        coins_before=[("black", (220, 220))],
        coins_during=[[("black", (220, 220))]] * 3,
        coins_after=[("black", (220, 220))],
    )
    assert r5.verdict.result == RESULT_VALID
    assert (game.score_player1, game.score_player2) == (1, 0)
    assert game.current_turn == "player2"


def test_unknown_must_change_nothing_including_shot_counters():
    tm = TurnManager(
        player1_id="p1",
        player1_name="Player 1",
        player2_id="p2",
        player2_name="Player 2",
        starting_player="player1",
        player1_color="black",
        player2_color="white",
    )
    tm.score_player1 = 2
    tm.score_player2 = 3
    before = (tm.score_player1, tm.score_player2, tm.shots_player1, tm.shots_player2, tm.fouls_player1, tm.fouls_player2, tm.current_turn)
    tm.record_shot_outcome(shot_number=1, is_foul=False, pocketed_coins=["black"], is_needs_review=True)
    after = (tm.score_player1, tm.score_player2, tm.shots_player1, tm.shots_player2, tm.fouls_player1, tm.fouls_player2, tm.current_turn)
    assert after == before, f"UNKNOWN / NEEDS_REVIEW altered state: {before} -> {after}"


def test_shot_detector_reset_mid_match_must_not_duplicate_shot_numbers(tmp_path):
    game = create_game(tmp_path, player1_color="black", player2_color="white", starting_player="player1")
    cal = compute_calibration(IDENTITY_CORNERS, 600)
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, enable_continuous_calibration=False)

    # Play shot 1 cleanly
    _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(300, 430), (300, 340), (300, 260)],
        end_xy=(300, 260),
        coins_before=[("black", (220, 220))],
        coins_during=[[("black", (220, 220))]] * 3,
        coins_after=[("black", (220, 220))],
    )
    assert len(game.shots) == 1

    # Simulate temporary invalid board (as observed 3,413 times in game_137) triggering reset()
    import numpy as np
    blank = np.full((600, 600, 3), 245, dtype=np.uint8)
    pipe.process_board_view(blank)

    # Next valid shot MUST still get shot_number=2 and be recorded in ledger!
    _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(300, 170), (300, 260), (300, 340)],
        end_xy=(300, 340),
        coins_before=[("black", (220, 220))],
        coins_during=[[("black", (220, 220))]] * 3,
        coins_after=[("black", (220, 220))],
    )
    assert len(game.shots) == 2
    assert game.shots[-1]["shot_number"] == 2


def test_ui_no_stale_foul_text_after_unknown_or_board_invalid(tmp_path):
    from streamlit.testing.v1 import AppTest
    import src.app.streamlit_app as sa
    import src.pipeline as sp

    # Render _render_live_scoreboard_view inside AppTest after a FOUL frame followed by UNKNOWN (board_valid=False)
    app_dir = Path(sa.__file__).resolve().parent
    assert app_dir.exists()

    # Check source clears ledger_holder before re-populating so trailing FOUL widgets cannot linger
    # AND Reset FSM / Recalibrate clear last_shot_result.
    from src.workflow_state import transition_recalibrate
    state = {
        "game": create_game(tmp_path),
        "calibration": compute_calibration(IDENTITY_CORNERS, 600),
        "last_shot_result": "STALE_FOUL_RESULT",
    }
    transition_recalibrate(state)
    assert state["last_shot_result"] is None

    import inspect
    src_text = inspect.getsource(sa._render_live_scoreboard_view)
    assert "ledger_holder.empty()" in src_text

    # Runtime placeholder check: FOUL frame -> UNKNOWN (board_valid=False) clears holder and emits NO foul consequence
    class _Holder:
        def __init__(self):
            self.emptied = 0
            self.texts = []
        def empty(self):
            self.emptied += 1
            self.texts.clear()
        def container(self):
            return self
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    from unittest.mock import patch
    from types import SimpleNamespace
    import contextlib

    turn_h, score_h, ledger_h = _Holder(), _Holder(), _Holder()
    game = create_game(tmp_path, player1_color="black", player2_color="white", starting_player="player1")
    cal = compute_calibration(IDENTITY_CORNERS, 600)
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, enable_continuous_calibration=False)

    foul_v = Verdict(
        RESULT_FOUL,
        [RuleOutcome("R001", "Striker Pocketed", STATUS_FOUL, "Striker fell in pocket.", "")],
    )
    foul_res = SimpleNamespace(
        board_valid=True,
        state="READY",
        verdict=foul_v,
        shot=ShotInfo(1, "complete", 1, 10, (300, 520), None, False, 12.0, baseline_side="player1"),
        striker=None,
        striker_baseline_side="player1",
        evidence_path=None,
        locked_shot_owner="player1",
        frame_index=10,
    )
    unknown_res = SimpleNamespace(
        board_valid=False,
        state="READY",
        verdict=None,
        shot=None,
        striker=None,
        striker_baseline_side="unknown",
        evidence_path=None,
        locked_shot_owner=None,
        frame_index=11,
    )

    class _Col:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def metric(self, *a, **kw): pass
        def markdown(self, msg, *a, **kw): ledger_h.texts.append(str(msg))
        def write(self, msg, *a, **kw): ledger_h.texts.append(str(msg))
        def caption(self, msg, *a, **kw): ledger_h.texts.append(str(msg))
        def success(self, msg, *a, **kw): ledger_h.texts.append(str(msg))
        def info(self, msg, *a, **kw): ledger_h.texts.append(str(msg))
        def warning(self, msg, *a, **kw): ledger_h.texts.append(str(msg))
        def error(self, msg, *a, **kw): ledger_h.texts.append(str(msg))

    def _cap(fn_name):
        def _inner(msg, *a, **kw):
            ledger_h.texts.append(str(msg))
        return _inner

    with patch.object(sa.st, "session_state", {"last_result": None, "last_shot_result": foul_res}), \
         patch.object(sa.st, "subheader", _cap("subheader")), \
         patch.object(sa.st, "caption", _cap("caption")), \
         patch.object(sa.st, "error", _cap("error")), \
         patch.object(sa.st, "warning", _cap("warning")), \
         patch.object(sa.st, "info", _cap("info")), \
         patch.object(sa.st, "success", _cap("success")), \
         patch.object(sa.st, "write", _cap("write")), \
         patch.object(sa.st, "markdown", _cap("markdown")), \
         patch.object(sa.st, "columns", side_effect=lambda n: [_Col() for _ in range(n if isinstance(n, int) else len(n))]), \
         patch.object(sa.st, "expander", side_effect=lambda *a, **kw: contextlib.nullcontext()):
        sa._render_live_scoreboard_view(game, pipe, turn_h, score_h, ledger_h, foul_res)
        assert any("Foul consequence" in t for t in ledger_h.texts)
        sa._render_live_scoreboard_view(game, pipe, turn_h, score_h, ledger_h, unknown_res)
        assert ledger_h.emptied >= 2
        assert not any("Foul consequence" in t for t in ledger_h.texts), (
            f"Stale foul consequence remained after UNKNOWN frame: {ledger_h.texts}"
        )


def test_single_frame_striker_teleport_and_baseline_slide_do_not_create_shots(tmp_path):
    game = create_game(tmp_path, player1_color="black", player2_color="white", starting_player="player1")
    cal = compute_calibration(IDENTITY_CORNERS, 600)
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, enable_continuous_calibration=False)
    coins = [("black", (220, 220)), ("white", (380, 220))]

    # Settle striker on bottom baseline
    for _ in range(5):
        pipe.process_board_view(make_board(striker=(322, 497), coins=coins))
    # 1-frame teleport (>290px jump like game_140 f=29) snapping right back
    pipe.process_board_view(make_board(striker=(468, 220), coins=coins))
    for _ in range(5):
        pipe.process_board_view(make_board(striker=(317, 485), coins=coins))
    # Slow horizontal slide strictly along P1 baseline
    for x in (325, 333, 342, 350):
        pipe.process_board_view(make_board(striker=(x, 495), coins=coins))
    for _ in range(6):
        pipe.process_board_view(make_board(striker=(350, 495), coins=coins))

    assert len(game.shots) == 0, f"Noise/slide created phantom shot(s): {game.shots}"
    assert pipe.turn_manager.shots_player1 == 0 and pipe.turn_manager.shots_player2 == 0


def test_coin_1frame_pocket_flicker_not_scored_while_multi_frame_pocket_scores(tmp_path):
    game = create_game(tmp_path, player1_color="black", player2_color="white", starting_player="player1")
    cal = compute_calibration(IDENTITY_CORNERS, 600)
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, enable_continuous_calibration=False)

    # Miss shot where a stationary coin near a pocket flickers out on only 1 mid-settle frame then returns
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(300, 520), coins=[("black", (95, 95)), ("white", (380, 380))]))
    pipe.process_board_view(make_board(striker=(300, 420), coins=[("black", (95, 95)), ("white", (380, 380))]))
    pipe.process_board_view(make_board(striker=(300, 320), coins=[("black", (95, 95)), ("white", (380, 380))]))
    # Flickers out for 1 frame then reappears stationary
    pipe.process_board_view(make_board(striker=(300, 320), coins=[("white", (380, 380))]))
    for _ in range(6):
        pipe.process_board_view(make_board(striker=(300, 320), coins=[("black", (95, 95)), ("white", (380, 380))]))

    assert game.score_player1 == 0 and game.score_player2 == 0
    assert game.current_turn == "player2"

    # Now P2 pockets own white coin moving toward top-right pocket and disappearing for >= 2 frames
    r2 = _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(380, 120), (440, 110), (490, 100)],
        end_xy=(450, 150),
        coins_before=[("white", (495, 95)), ("black", (95, 95))],
        coins_during=[[("white", (525, 72)), ("black", (95, 95))], [("white", (548, 52)), ("black", (95, 95))], [("black", (95, 95))]],
        coins_after=[("black", (95, 95))],
    )
    assert r2.verdict.result == RESULT_VALID
    assert (game.score_player1, game.score_player2) == (0, 1)
    assert game.current_turn == "player2"
