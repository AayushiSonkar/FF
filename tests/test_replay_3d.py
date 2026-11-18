"""
Unit test for 3D isometric carrom board rendering (src.board.replay_3d).
Verifies function signature, return shapes, trajectory toggling, and coin disc rendering.
"""

import numpy as np
import pytest

from src.board.replay_3d import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    get_isometric_homography,
    render_isometric_board,
    to_iso_point,
)
from src.objects.detection_common import KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_QUEEN, KIND_STRIKER, Detection
from src.rules.rule_engine import RuleOutcome, Verdict
from src.shot.shot_detector import ShotInfo
from src.tracking.object_tracker import Track


@pytest.fixture
def dummy_board():
    return np.full((600, 600, 3), 180, dtype=np.uint8)


def test_isometric_homography():
    h = get_isometric_homography(600)
    assert h.shape == (3, 3)
    u, v = to_iso_point((300.0, 300.0), h)
    assert 0 < u < CANVAS_WIDTH
    assert 0 < v < CANVAS_HEIGHT


def test_render_isometric_board_default_call(dummy_board):
    # Tests default signature with board only
    canvas = render_isometric_board(dummy_board)
    assert canvas.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)
    assert canvas.dtype == np.uint8


def test_render_isometric_board_with_trajectories_toggle(dummy_board):
    # Verify show_trajectories accepts True and False without TypeError
    c_false = render_isometric_board(dummy_board, show_trajectories=False)
    assert c_false.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)

    c_true = render_isometric_board(dummy_board, show_trajectories=True)
    assert c_true.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)


def test_render_isometric_board_with_all_coin_types_and_tracks(dummy_board):
    dets = [
        Detection(KIND_STRIKER, (300.0, 480.0), 20.0, 0.95),
        Detection(KIND_COIN_WHITE, (200.0, 200.0), 15.0, 0.90),
        Detection(KIND_COIN_BLACK, (400.0, 200.0), 15.0, 0.90),
        Detection(KIND_QUEEN, (300.0, 300.0), 15.0, 0.92),
    ]
    tracks = [
        Track(1, "striker", [(300.0, 480.0), (300.0, 400.0), (300.0, 250.0)], 20),
        Track(2, "coin", [(200.0, 200.0), (220.0, 180.0), (260.0, 140.0)], 20),
    ]
    shot = ShotInfo(
        shot_number=1,
        status="complete",
        start_frame=1,
        end_frame=20,
        striker_start=(300.0, 480.0),
        striker_end=(300.0, 250.0),
        striker_visible_at_end=True,
        max_striker_speed=12.5,
        moved_coin_ids=[2],
        lost_coin_ids=[],
        coins_before=3,
        coins_after=3,
        anomalies=[],
    )
    verdict = Verdict(
        result="FOUL (Striker Pocketed)",
        outcomes=[RuleOutcome("R001", "Striker Pocketed", "FOUL", "Striker pocketed", True)],
    )

    # Render with trajectories disabled
    rendered_no_traj = render_isometric_board(
        dummy_board,
        detections=dets,
        tracks=tracks,
        shot=shot,
        verdict=verdict,
        show_trajectories=False,
    )
    assert rendered_no_traj.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)

    # Render with trajectories enabled
    rendered_traj = render_isometric_board(
        dummy_board,
        detections=dets,
        tracks=tracks,
        shot=shot,
        verdict=verdict,
        show_trajectories=True,
    )
    assert rendered_traj.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)
