"""
tests/test_verdict_evidence_integrity.py

Step 2 regression tests reproducing the reported UI/pipeline defects:
  a) Fresh session with no analyzed shot shows NO_SHOT ("No shot analyzed yet"), never VALID/FOUL.
  b) classification UNKNOWN never renders as VALID and yields UNKNOWN with reason.
  c) Shot counter increments once per completed shot (micro-wiggles ignored, shot_id deduplicated).
  d) Score changes only from verified pocketed-coin/foul events (fallback/unverified stays 0).
  e) Turn changes only after verified shot results; UNKNOWN retains turn and needs confirmation.
  f) "No coin pocketed" is VALID only when before/after coin counts support it; else UNKNOWN.
  g) Calibrated view showing non-board content (computer screen / shifted camera) records no shot/foul.
  h) Replay benchmark (normal miss, coin pocketed, striker pocketed foul) + Manual Referee confirmation.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board.board_calibration import compute_calibration
from src.board.board_validator import validate_board_view
from src.firebase.firestore_manager import FirestoreManager
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline, FrameResult, LiveUmpireState
from src.rules import rule_engine as _re
from src.rules.rule_engine import (
    RESULT_FOUL,
    RESULT_VALID,
    RuleContext,
    RuleEngine,
    Verdict,
)
RESULT_UNKNOWN = getattr(_re, "RESULT_UNKNOWN", "UNKNOWN")
from src.shot.shot_detector import ShotInfo
from src.turn_manager import TurnManager
from tests.conftest import make_board
from tests.test_firestore_manager import MockFirestoreClient


def _make_match(tmp_path, starting="player1"):
    mc = MockFirestoreClient()
    fm = FirestoreManager(client=mc)
    game = create_game(
        tmp_path,
        player1_id="deeksha", player1_name="DEEKSHA", player1_color="black",
        player2_id="aayushi", player2_name="Aayushi", player2_color="white",
        starting_player=starting,
    )
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, firestore=fm)
    return game, pipe, fm, mc


def test_a_fresh_session_no_shot_shows_no_valid_or_foul_text(tmp_path):
    """a) Fresh Live Match session with 0 analyzed shots must never display VALID SHOT or FOUL text."""
    app_path = str(ROOT / "src" / "app" / "streamlit_app.py")
    app = AppTest.from_file(app_path, default_timeout=30)
    app.run()

    game, pipe, _, _ = _make_match(tmp_path)
    # Emulate live non-shot frame (Classification: UNKNOWN, no verdict yet)
    frame = make_board(striker=None, coins=[("black", (220, 220))])
    res = pipe.process_board_view(frame)

    app.session_state["game"] = game
    app.session_state["calibration"] = pipe.calibration
    app.session_state["pipeline"] = pipe
    app.session_state["turn_manager"] = pipe.turn_manager
    app.session_state["last_result"] = res
    app.session_state["page"] = "Live Detection"
    app.run()

    texts = []
    for attr in ("info", "success", "warning", "error", "markdown", "caption", "write", "text"):
        for el in getattr(app, attr, []):
            texts.append(str(getattr(el, "value", "") or ""))
    joined = "\n".join(texts)

    assert "VALID SHOT" not in joined
    assert "No Coin Pocketed" not in joined
    assert "FOUL CONFIRMED" not in joined
    assert "No shot has been analyzed" in joined


def test_b_unknown_classification_never_renders_as_valid(tmp_path):
    """b) If classification/baseline is UNKNOWN, panel and verdict state must be UNKNOWN, never VALID."""
    app_path = str(ROOT / "src" / "app" / "streamlit_app.py")
    app = AppTest.from_file(app_path, default_timeout=30)
    app.run()

    game, pipe, _, _ = _make_match(tmp_path)
    # Striker at mid-board (UNKNOWN baseline) shoots a shot -> pipeline records result
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(300, 300), coins=[("black", (450, 200))]))
    done = None
    for sxy in [(300, 340), (300, 390), (300, 420)]:
        out = pipe.process_board_view(make_board(striker=sxy, coins=[("black", (450, 200))]))
        done = out if out.shot is not None else done
    for _ in range(6):
        out = pipe.process_board_view(make_board(striker=(300, 420), coins=[("black", (450, 200))]))
        done = out if out.shot is not None else done

    assert done is not None
    assert done.verdict.is_unknown
    assert done.ui_state == "UNKNOWN"
    assert done.verdict.result != RESULT_VALID

    app.session_state["game"] = game
    app.session_state["calibration"] = pipe.calibration
    app.session_state["pipeline"] = pipe
    app.session_state["turn_manager"] = pipe.turn_manager
    app.session_state["last_result"] = done
    app.session_state["page"] = "Live Detection"
    app.run()

    texts = []
    for attr in ("info", "success", "warning", "error", "markdown", "caption"):
        for el in getattr(app, attr, []):
            texts.append(str(getattr(el, "value", "") or ""))
    joined = "\n".join(texts)

    assert "VALID SHOT" not in joined
    assert "UNKNOWN" in joined

    # Also verify UI guard: even if an external Verdict(RESULT_VALID) accompanies live classification UNKNOWN, UI never prints VALID SHOT
    app2 = AppTest.from_file(app_path, default_timeout=30)
    app2.run()
    game2, pipe2, _, _ = _make_match(tmp_path)
    unk_frame = make_board(striker=None, coins=[("black", (220, 220))])
    res_unk = pipe2.process_board_view(unk_frame)
    res_unk.verdict = Verdict(RESULT_VALID, [], confidence=0.5, reason="unverified")
    app2.session_state["game"] = game2
    app2.session_state["calibration"] = pipe2.calibration
    app2.session_state["pipeline"] = pipe2
    app2.session_state["turn_manager"] = pipe2.turn_manager
    app2.session_state["last_result"] = res_unk
    app2.session_state["page"] = "Live Detection"
    app2.run()
    texts2 = [str(getattr(el, "value", "") or "") for a in ("info", "success", "warning", "error", "markdown", "caption") for el in getattr(app2, a, [])]
    joined2 = "\n".join(texts2)
    assert "VALID SHOT" not in joined2, "UI rendered VALID SHOT while classification is UNKNOWN"


def test_c_shot_counter_increments_once_and_micro_wiggles_ignored(tmp_path):
    """c) Micro-wiggles (<14px striker displacement) increment 0; duplicate shot_id adds 0."""
    game, pipe, _, _ = _make_match(tmp_path, starting="player1")
    # Reproduce game_127 S05/S06/S09 micro-wiggle + noisy background coin offset
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(310, 490), coins=[("black", (220, 220))]))
    # Striker moves only 7px while noise shifts a coin 12px and shifts back
    pipe.process_board_view(make_board(striker=(315, 485), coins=[("black", (234, 220))]))
    for _ in range(6):
        pipe.process_board_view(make_board(striker=(314, 486), coins=[("black", (220, 220))]))
    assert len(game.shots) == 0, f"Micro-wiggle created phantom shots: {game.shots}"

    # Verify shot_id deduplication on GameRecord
    game.add_shot({"shot_id": "shot_001", "shot_number": 1, "player": "player1", "verdict": "VALID"})
    game.add_shot({"shot_id": "shot_001", "shot_number": 1, "player": "player1", "verdict": "VALID"})
    assert len(game.shots) == 1


def test_d_score_only_changes_on_verified_events_no_unattributed_fallback():
    """d) Score must stay 0 for unattributed/'coin' fallback and UNKNOWN; change only on verified rules."""
    tm = TurnManager(
        player1_id="p1", player1_name="DEEKSHA",
        player2_id="p2", player2_name="Aayushi",
        starting_player="player1",
        player1_color="black", player2_color="white",
    )
    # Generic / unverified coin string must NOT give arbitrary +1
    rec = tm.record_shot_outcome(shot_number=1, is_foul=False, pocketed_coins=["coin"])
    assert tm.score_player1 == 0 and tm.score_player2 == 0 and rec.score_delta == 0


def test_e_unknown_verdict_retains_turn_and_manual_referee_fallback_marks_manual(tmp_path):
    """e) UNKNOWN result must NOT pass turn; Referee Confirmation marks MANUAL cleanly."""
    game, pipe, _, _ = _make_match(tmp_path, starting="player1")
    # Unknown baseline shot -> must retain turn on player1 & require confirmation
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(300, 300), coins=[("black", (450, 200))]))
    done = None
    for sxy in [(300, 345), (300, 395), (300, 425)]:
        out = pipe.process_board_view(make_board(striker=sxy, coins=[("black", (450, 200))]))
        done = out if out.shot is not None else done
    for _ in range(6):
        out = pipe.process_board_view(make_board(striker=(300, 425), coins=[("black", (450, 200))]))
        done = out if out.shot is not None else done

    assert done is not None
    assert game.current_turn == "player1", "UNKNOWN result must NOT hand over the turn"
    assert game.score_player1 == 0 and game.score_player2 == 0

    # Referee manual fallback confirmation marks MANUAL explicitly
    ok, msg = pipe.apply_manual_referee_confirmation("VALID")
    assert ok
    assert game.shots[-1]["entry_source"] == "MANUAL"
    assert game.shots[-1]["manual_override"] is True
    assert "MANUAL" in game.shots[-1]["verdict_reason"]
    assert game.current_turn == "player2"


def test_f_no_coin_pocketed_requires_before_after_coin_count_proof():
    """f) Unexplained vanished coins (coins_before=9, coins_after=2, pocketed=[]) -> UNKNOWN, not VALID."""
    engine = RuleEngine()
    shot = ShotInfo(
        shot_number=1,
        status="complete",
        start_frame=10,
        end_frame=24,
        striker_start=(300.0, 510.0),
        striker_end=(300.0, 300.0),
        striker_visible_at_end=True,
        max_striker_speed=35.0,
        moved_coin_ids=[2, 3, 4],
        lost_coin_ids=[2, 3, 4, 5, 6, 7, 8],
        pocketed_coins=[],
        coins_before=9,
        coins_after=2,
        anomalies=[],
        baseline_side="player1",
    )
    verdict = engine.evaluate(RuleContext(shot, 600))
    assert verdict.result == RESULT_UNKNOWN, f"Expected UNKNOWN on 7 missing coins, got {verdict.result}"
    assert verdict.result != RESULT_VALID


def test_g_non_board_laptop_screen_view_rejected_no_shot_or_foul(tmp_path):
    """g) Non-board / laptop-screen / shifted-camera views (including real non-board crops) are rejected."""
    import cv2

    game, pipe, _, _ = _make_match(tmp_path, starting="player1")
    # 1. Synthetic dark/grey editor/laptop UI screen without board pockets
    screen = np.full((600, 600, 3), (45, 45, 45), dtype=np.uint8)
    screen[60:540, 40:560] = (230, 230, 230)  # light document/UI panel
    screen[60:110, 40:560] = (40, 140, 40)    # green bar
    screen[500:540, 40:560] = (30, 30, 30)

    val = validate_board_view(screen)
    assert val.valid is False, "Laptop screen UI view must be rejected"
    res = pipe.process_board_view(screen)
    assert res.board_valid is False

    # 2. Real camera non-board crops from tests/data/real_board_frame_game014.png (browser chrome & laptop keys)
    real_full = cv2.imread(str(ROOT / "tests" / "data" / "real_board_frame_game014.png"))
    if real_full is not None:
        crop_chrome = cv2.resize(real_full[:, : real_full.shape[1] // 3], (600, 600))
        crop_keys = cv2.resize(real_full[:, real_full.shape[1] * 2 // 3 :], (600, 600))
        assert validate_board_view(crop_chrome).valid is False
        assert validate_board_view(crop_keys).valid is False

    assert len(game.shots) == 0 and len(game.fouls) == 0


def test_h_replay_normal_miss_pocket_and_striker_foul(tmp_path):
    """h) Chronological replay of normal miss, verified coin pocket, and striker pocketed foul."""
    game, pipe, _, _ = _make_match(tmp_path, starting="player1")

    # 1. Normal shot with no pocket -> VALID, score 0:0, turn passes to player2
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(300, 520), coins=[("black", (160, 160)), ("white", (430, 430))]))
    for sxy in [(300, 450), (300, 380), (300, 320)]:
        pipe.process_board_view(make_board(striker=sxy, coins=[("black", (160, 160)), ("white", (430, 430))]))
    s1 = None
    for _ in range(6):
        out = pipe.process_board_view(make_board(striker=(300, 315), coins=[("black", (160, 160)), ("white", (430, 430))]))
        s1 = out if out.shot is not None else s1
    assert s1 is not None and s1.verdict.result == RESULT_VALID
    assert game.score_player1 == 0 and game.score_player2 == 0 and game.current_turn == "player2"

    # 2. Aayushi (player2, white) pockets own white coin -> VALID, score 0:1, retains player2
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(300, 80), coins=[("black", (160, 160)), ("white", (430, 430))]))
    for sxy, cxy in [((340, 155), (470, 470)), ((375, 240), (515, 515)), ((395, 290), (546, 546)), ((395, 295), None)]:
        cl = [("black", (160, 160))] + ([("white", cxy)] if cxy else [])
        pipe.process_board_view(make_board(striker=sxy, coins=cl))
    s2 = None
    for _ in range(6):
        out = pipe.process_board_view(make_board(striker=(395, 295), coins=[("black", (160, 160))]))
        s2 = out if out.shot is not None else s2
    assert s2 is not None and s2.verdict.result == RESULT_VALID
    assert game.score_player2 == 1 and game.current_turn == "player2"

    # 3. Aayushi striker pocketed (R001) -> FOUL, score 0:0, turn passes to player1
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(320, 80), coins=[("black", (160, 160))]))
    for sxy in [(395, 70), (470, 60), (538, 50)]:
        pipe.process_board_view(make_board(striker=sxy, coins=[("black", (160, 160))]))
    s3 = None
    for _ in range(6):
        out = pipe.process_board_view(make_board(striker=None, coins=[("black", (160, 160))]))
        s3 = out if out.shot is not None else s3
    assert s3 is not None and s3.verdict.result == RESULT_FOUL
    assert game.score_player2 == 0 and len(game.fouls) == 1 and game.current_turn == "player1"
