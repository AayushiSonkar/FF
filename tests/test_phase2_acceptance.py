"""
tests/test_phase2_acceptance.py

Requirement 6 end-to-end scripted acceptance tests + 20-shot replay log metrics:
  1. Striker moves and no coin moves -> VALID (No coin pocketed), turn switches cleanly.
  2. Striker not detected for 10 frames (and single-frame noise) -> NO SHOT (0 invented).
  3. Own coin pocketed (P1=black, P2=white) -> pure scoring +1, turn retained, count cross-check.
  4. Foul (striker pocketed / out of baseline) -> FOUL, -1 clamped at 0, turn switches.
  5. Shot from wrong baseline -> NEEDS_REVIEW, turn NOT auto-switched, score unchanged.
  6. 20-shot scripted video replay through FairStrikePipeline + JSONL log verification.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.replay_debug_log import replay_video_to_jsonl
from src.board.board_calibration import compute_calibration
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline
from src.rules.rule_engine import (
    RESULT_FOUL,
    RESULT_NEEDS_REVIEW,
    RESULT_UNKNOWN,
    RESULT_VALID,
    RuleContext,
    RuleEngine,
)
from src.shot.shot_detector import ShotInfo
from src.turn_manager import record_shot_outcome
from tests.conftest import make_board


IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]


def _make_pipe(tmp_path, starting="player1", require_queen_cover=True):
    game = create_game(
        tmp_path,
        player1_id="p1",
        player1_name="Player 1",
        player1_color="black",
        player2_id="p2",
        player2_name="Player 2",
        player2_color="white",
        starting_player=starting,
    )
    game.require_queen_cover = require_queen_cover
    cal = compute_calibration(IDENTITY_CORNERS, 600)
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, enable_continuous_calibration=False)
    return game, pipe


def _append_frames(frames, striker_seq, coins_seq):
    for s, c in zip(striker_seq, coins_seq):
        frames.append(make_board(striker=s, coins=c))


def test_req4_pure_record_shot_outcome_function():
    base_scores = {"player1": 2, "player2": 1}
    # 1. P1 (black) pockets black -> +1, retains turn; input dict untouched
    s1, nxt1 = record_shot_outcome("player1", ["black"], "VALID", base_scores)
    assert base_scores == {"player1": 2, "player2": 1}
    assert s1 == {"player1": 3, "player2": 1} and nxt1 == "player1"

    # 2. P1 pockets white (opponent) -> point goes to P2, turn passes to player2
    s2, nxt2 = record_shot_outcome("player1", ["white"], "VALID", s1)
    assert s2 == {"player1": 3, "player2": 2} and nxt2 == "player2"

    # 3. P2 (white) pockets white -> +1 to P2, retains turn
    s3, nxt3 = record_shot_outcome("player2", ["white"], "VALID", s2)
    assert s3 == {"player1": 3, "player2": 3} and nxt3 == "player2"

    # 4. UNKNOWN never alters score or turn
    s4, nxt4 = record_shot_outcome("player2", ["white"], "UNKNOWN", s3)
    assert s4 == {"player1": 3, "player2": 3} and nxt4 == "player2"

    # 5. FOUL -1 and switches turn
    s5, nxt5 = record_shot_outcome("player2", [], "FOUL", s4)
    assert s5 == {"player1": 3, "player2": 2} and nxt5 == "player1"


def test_req6_1_striker_moves_no_coin_moves_is_valid_and_switches_turn(tmp_path):
    game, pipe = _make_pipe(tmp_path, starting="player1")
    coins = [("black", (200, 200)), ("white", (400, 200))]
    seq = [(300, 520)] * 4 + [(300, 440), (300, 350), (300, 280)] + [(300, 280)] * 6
    results = [pipe.process_board_view(make_board(striker=s, coins=coins)) for s in seq]
    done = [r for r in results if r.shot is not None]
    assert len(done) == 1
    assert done[0].verdict.result == RESULT_VALID
    assert done[0].shot.pocketed_coins == []
    assert game.score_player1 == 0 and game.score_player2 == 0
    assert pipe.turn_manager.current_turn == "player2"
    assert game.current_turn == "player2"


def test_req6_2_striker_missing_for_10_frames_or_jitter_never_invents_shot(tmp_path):
    game, pipe = _make_pipe(tmp_path, starting="player1")
    coins = [("black", (200, 200)), ("white", (400, 200))]
    # 10 frames with NO striker -> 0 shots, 0 fouls, 0 turn switches
    for _ in range(10):
        res = pipe.process_board_view(make_board(striker=None, coins=coins))
        assert res.shot is None
        assert res.verdict is None
    assert len(game.shots) == 0
    assert pipe.turn_manager.current_turn == "player1"

    # Striker stable, then 1-frame tiny jitter spike back to origin -> still 0 shots
    for s in [(300, 520)] * 4 + [(308, 520)] + [(300, 520)] * 6:
        res = pipe.process_board_view(make_board(striker=s, coins=coins))
        assert res.shot is None
    assert len(game.shots) == 0


def test_req6_3_own_coin_pocketed_scores_and_retains_turn(tmp_path):
    game, pipe = _make_pipe(tmp_path, starting="player1")
    before = [("black", (110, 110)), ("white", (420, 320))]
    after = [("white", (420, 320))]
    seq = [
        ((300, 520), before),
        ((300, 520), before),
        ((300, 520), before),
        ((300, 520), before),
        ((260, 440), [("black", (80, 80)), ("white", (420, 320))]),
        ((210, 340), [("black", (52, 52)), ("white", (420, 320))]),
        ((160, 250), after),
    ] + [((160, 250), after)] * 7
    results = [pipe.process_board_view(make_board(striker=s, coins=c)) for s, c in seq]
    done = [r for r in results if r.shot is not None]
    assert len(done) == 1
    assert done[0].verdict.result == RESULT_VALID
    assert done[0].shot.pocketed_coins == ["black"]
    assert done[0].shot.coins_before_by_color.get("black") == 1
    assert done[0].shot.coins_after_by_color.get("black") == 0
    assert game.score_player1 == 1 and game.score_player2 == 0
    assert pipe.turn_manager.current_turn == "player1"


def test_req6_3b_coin_disappearance_without_pocket_is_unknown():
    shot = ShotInfo(
        shot_number=1,
        status="complete",
        start_frame=1,
        end_frame=15,
        striker_start=(300.0, 520.0),
        striker_end=(300.0, 300.0),
        striker_visible_at_end=True,
        max_striker_speed=12.0,
        moved_coin_ids=[2],
        lost_coin_ids=[2],
        pocketed_coins=[],
        coins_before=4,
        coins_after=3,
        baseline_side="player1",
    )
    verdict = RuleEngine().evaluate(RuleContext(shot, 600, active_player="player1"))
    assert verdict.result == RESULT_UNKNOWN


def test_req6_4_foul_striker_pocketed_penalizes_and_switches_turn(tmp_path):
    game, pipe = _make_pipe(tmp_path, starting="player1")
    coins = [("black", (220, 220)), ("white", (420, 420))]
    seq = [
        (300, 520),
        (300, 520),
        (300, 520),
        (300, 520),
        (210, 535),
        (120, 545),
        (55, 550),
    ] + [None] * 8
    results = [pipe.process_board_view(make_board(striker=s, coins=coins)) for s in seq]
    done = [r for r in results if r.shot is not None]
    assert len(done) == 1
    assert done[0].verdict.result == RESULT_FOUL
    assert done[0].verdict.primary_rule_id == "R001"
    assert game.score_player1 == 0
    assert pipe.turn_manager.fouls_player1 == 1
    assert pipe.turn_manager.current_turn == "player2"


def test_req6_5_wrong_baseline_flags_needs_review_and_never_switches_turn(tmp_path):
    game, pipe = _make_pipe(tmp_path, starting="player1")
    coins = [("black", (220, 220)), ("white", (420, 420))]
    # Active turn is player1 (bottom), but striker shoots from top (player2 baseline)
    seq = [(300, 80)] * 4 + [(300, 160), (300, 240), (300, 300)] + [(300, 300)] * 7
    results = [pipe.process_board_view(make_board(striker=s, coins=coins)) for s in seq]
    done = [r for r in results if r.shot is not None]
    assert len(done) == 1
    assert done[0].verdict.result == RESULT_NEEDS_REVIEW
    assert game.current_turn == "player1"
    assert pipe.turn_manager.current_turn == "player1"
    assert game.shots[-1]["shot_owner"] == "player1"
    assert game.score_player1 == 0 and game.score_player2 == 0


def test_req6_20_shot_replay_log_metrics(tmp_path):
    """Replay a 20-shot video through FairStrikePipeline and assert zero invented/wrong-turn shots."""
    frames = []
    # Mix of P1 miss (turn->P2), P2 pocket white (retains), P2 miss (turn->P1),
    # striker-absent pause (0 invented shots), P1 pocket black (retains), etc.
    def add_valid_miss(start_y, end_y):
        coins = [("black", (200, 200)), ("white", (420, 220))]
        _append_frames(frames, [(300, start_y)] * 4, [coins] * 4)
        mid_y = (start_y + end_y) // 2
        _append_frames(frames, [(300, mid_y), (300, end_y)], [coins, coins])
        _append_frames(frames, [(300, end_y)] * 6, [coins] * 6)

    def add_own_pocket(start_y, color):
        c_pos_0 = (110, 110) if color == "black" else (485, 485)
        c_pos_1 = (80, 80) if color == "black" else (520, 520)
        c_pos_2 = (52, 52) if color == "black" else (548, 548)
        other = ("white", (420, 320)) if color == "black" else ("black", (200, 260))
        _append_frames(frames, [(300, start_y)] * 4, [[(color, c_pos_0), other]] * 4)
        flick_pts = (
            [(260, 420), (220, 340), (200, 280)]
            if start_y >= 300
            else [(290, 175), (275, 270), (255, 340)]
        )
        end_pt = flick_pts[-1]
        _append_frames(
            frames,
            flick_pts,
            [[(color, c_pos_1), other], [(color, c_pos_2), other], [other]],
        )
        _append_frames(frames, [end_pt] * 6, [[other]] * 6)

    # Insert 10 striker-missing frames at start -> must produce 0 shots
    _append_frames(frames, [None] * 10, [[("black", (200, 200)), ("white", (420, 220))]] * 10)

    # 20 clean shots alternating / retaining accurately:
    # Shots 1..3: P1 pockets 2 black, then P1 misses -> (P1=2, turn=P2)
    add_own_pocket(520, "black")
    add_own_pocket(520, "black")
    add_valid_miss(520, 320)
    # Shots 4..6: P2 pockets 2 white, then P2 misses -> (P2=2, turn=P1)
    add_own_pocket(80, "white")
    add_own_pocket(80, "white")
    add_valid_miss(80, 280)
    # Shots 7..20: alternating clean misses (7 each -> still 20 shots total)
    for i in range(14):
        if i % 2 == 0:
            add_valid_miss(520, 320)  # P1
        else:
            add_valid_miss(80, 280)   # P2

    vid_path = tmp_path / "replay_20shots.avi"
    wr = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (600, 600))
    for fr in frames:
        wr.write(fr)
    wr.release()

    jsonl_path = tmp_path / "replay_20.jsonl"
    rep = replay_video_to_jsonl(
        vid_path,
        jsonl_out=jsonl_path,
        games_dir=tmp_path / "games",
        already_warped=True,
        p1_color="black",
        p2_color="white",
    )

    rows = rep["rows"]
    assert len(rows) == len(frames)
    # First 10 striker-absent frames must NEVER invent a shot or verdict
    assert all(r["verdict"] is None for r in rows[:10])
    # Exact 20 completed shots, all VALID, zero NEEDS_REVIEW/FOUL/UNKNOWN
    assert rep["shots_recorded"] == 20
    shot_rows = [r for r in rows if r.get("verdict") is not None]
    assert len(shot_rows) == 20
    assert all(r["verdict"] == "VALID" for r in shot_rows)
    assert rep["score_player1"] == 2
    assert rep["score_player2"] == 2
    assert rep["current_turn"] == "player1"
    # Verify per-frame schema completeness across entire 20-shot replay log
    for r in rows:
        assert "calibration_state" in r
        assert "coin_count_by_color" in r
        assert "active_turn" in r
