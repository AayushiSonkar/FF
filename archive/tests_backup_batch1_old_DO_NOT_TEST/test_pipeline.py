"""
INTEGRATION TEST (synthetic): the whole pipeline on generated frame sequences
(calibration -> striker/coin detection -> tracking -> shot -> rules -> evidence -> game.json).
No camera, Firebase or physical board is needed.
"""

import json

import cv2
import numpy as np

from src.board.board_calibration import compute_calibration, order_corners
from src.game_manager import create_game, load_game
from src.objects.detection_common import distance
from src.pipeline import FairStrikePipeline

from tests.conftest import make_board

IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]
STILL_FRAMES = 10


def make_pipeline(tmp_path):
    game = create_game(tmp_path)
    pipeline = FairStrikePipeline(compute_calibration(IDENTITY_CORNERS), game, games_dir=tmp_path)
    return pipeline, game


def line(start, end, steps):
    return [(start[0] + (end[0] - start[0]) * i / steps, start[1] + (end[1] - start[1]) * i / steps)
            for i in range(1, steps + 1)]


def run_scene(pipeline, striker_path, coin_path, coin_still, still_striker_frames=4, settle=True):
    """striker_path/coin_path = positions per frame (None = object not visible)."""
    results = []
    first_striker = striker_path[0]
    for _ in range(still_striker_frames):
        results.append(pipeline.process_board_view(make_board(
            coins=[("black", coin_path[0])] + coin_still, striker=first_striker)))
    for striker, coin in zip(striker_path[1:], coin_path[1:]):
        results.append(pipeline.process_board_view(make_board(
            coins=[("black", coin)] + coin_still, striker=striker)))
    last_striker, last_coin = striker_path[-1], coin_path[-1]
    for _ in range(STILL_FRAMES if settle else 0):
        results.append(pipeline.process_board_view(make_board(
            coins=[("black", last_coin)] + coin_still, striker=last_striker)))
    return results


def completed(results):
    return [r for r in results if r.shot is not None]


def test_valid_shot_end_to_end(tmp_path):
    pipeline, game = make_pipeline(tmp_path)
    striker_path = [(300, 520)] + line((300, 520), (300, 400), 8)
    coin_path = [(450, 200)] * 5 + line((450, 200), (500, 200), 5)
    coin_path += [coin_path[-1]] * (len(striker_path) - len(coin_path))
    striker_path += [striker_path[-1]] * (len(coin_path) - len(striker_path))
    results = run_scene(pipeline, striker_path, coin_path, coin_still=[("white", (150, 250))])

    done = completed(results)
    assert len(done) == 1
    shot, verdict = done[0].shot, done[0].verdict
    assert shot.status == "complete"
    assert distance(shot.striker_start, (300, 520)) < 5
    assert shot.striker_visible_at_end
    assert verdict.result == "VALID" and done[0].evidence_path is None
    assert len(game.shots) == 1 and game.fouls == []
    assert load_game(game.game_id, tmp_path).shots[0]["result"] == "VALID"


def test_pocketed_striker_creates_foul_and_evidence(tmp_path):
    pipeline, game = make_pipeline(tmp_path)
    path = [(250, 520)] + line((250, 520), (55, 560), 13)
    results = run_scene(pipeline, path, [(450, 200)] * len(path), coin_still=[("white", (150, 250))], settle=False)
    # the striker has disappeared (pocketed): frames without a striker follow
    for _ in range(STILL_FRAMES):
        results.append(pipeline.process_board_view(make_board(coins=[("black", (450, 200)), ("white", (150, 250))])))

    done = completed(results)
    assert len(done) == 1
    verdict = done[0].verdict
    assert verdict.is_foul and verdict.primary_rule_id == "R001"
    evidence = done[0].evidence_path
    assert evidence is not None and evidence.is_file()
    assert evidence.parent == tmp_path / game.game_id / "evidence"
    assert cv2.imread(str(evidence)) is not None
    assert game.fouls[0]["rule_id"] == "R001"
    assert game.fouls[0]["game_id"] == game.game_id and game.fouls[0]["shot_id"] == "shot_001"
    assert game.fouls[0]["rule_evidence"] and game.fouls[0]["result"] == "FOUL"
    assert game.fouls[0]["evidence_path"] == f"{game.game_id}/evidence/{evidence.name}"
    saved = json.loads((tmp_path / game.game_id / "game.json").read_text(encoding="utf-8"))
    assert saved["total_fouls"] == 1


def test_wrong_placement_is_foul(tmp_path):
    pipeline, game = make_pipeline(tmp_path)
    striker_path = [(300, 300)] + line((300, 300), (300, 250), 4)
    coin_path = [(450, 200)] * 3 + line((450, 200), (500, 200), 2)
    results = run_scene(pipeline, striker_path, coin_path, coin_still=[])
    done = completed(results)
    assert len(done) == 1 and done[0].verdict.primary_rule_id == "R002"


def test_game_ids_stay_separate_between_games(tmp_path):
    first, game1 = make_pipeline(tmp_path)
    second, game2 = make_pipeline(tmp_path)
    assert game1.game_id != game2.game_id


def test_process_frame_applies_perspective_calibration(tmp_path):
    quad = np.array([[40, 30], [600, 40], [610, 450], [30, 440]], dtype=np.float32)
    board = make_board(striker=(300, 520), coins=[("black", (200, 200))])
    src = np.array(IDENTITY_CORNERS, dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, order_corners(quad))
    frame = np.full((480, 640, 3), 30, np.uint8)
    warped = cv2.warpPerspective(board, matrix, (640, 480))
    mask = cv2.warpPerspective(np.full((600, 600), 255, np.uint8), matrix, (640, 480)) > 0
    frame[mask] = warped[mask]

    game = create_game(tmp_path)
    pipeline = FairStrikePipeline(compute_calibration(quad), game, games_dir=tmp_path)
    result = pipeline.process_frame(frame)
    assert result.striker is not None
    assert distance(result.striker.center, (300, 520)) < 15
