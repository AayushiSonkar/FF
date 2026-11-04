"""UNIT TEST: striker + coin detection on synthetic board images (no camera needed)."""

from src.board.board_calibration import pocket_centers
from src.objects.coin_detection import classify_coin, detect_coins
from src.objects.detection_common import (
    KIND_COIN_BLACK,
    KIND_COIN_WHITE,
    KIND_QUEEN,
    KIND_STRIKER,
    ColorStats,
    Detection,
    distance,
    suppress_duplicates,
)
from src.objects.striker_detection import detect_striker, striker_from_manual


def test_striker_detected_at_baseline(board_factory):
    board = board_factory(striker=(300, 520))
    result = detect_striker(board)
    assert result.best is not None
    assert result.best.kind == KIND_STRIKER
    assert distance(result.best.center, (300, 520)) < 4
    assert 0.0 < result.best.confidence <= 1.0


def test_striker_not_found_on_empty_board(board_factory):
    assert detect_striker(board_factory()).best is None


def test_striker_ignores_circle_in_pocket(board_factory):
    board = board_factory(striker=pocket_centers()[0])  # exactly on a pocket
    assert detect_striker(board).best is None


def test_manual_striker_fallback():
    det = striker_from_manual((100, 200), 20)
    assert det.kind == KIND_STRIKER and det.center == (100.0, 200.0)


def test_coins_detected_with_colours(board_factory):
    board = board_factory(coins=[
        ("black", (200, 200)), ("white", (400, 200)), ("queen", (300, 300)),
    ])
    coins = detect_coins(board).coins
    kinds = sorted(c.kind for c in coins)
    assert kinds == sorted([KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_QUEEN])
    for coin in coins:
        assert 0.0 < coin.confidence <= 1.0


def test_coin_detection_does_not_mistake_striker_for_coin(board_factory):
    board = board_factory(striker=(300, 520), coins=[("black", (200, 200))])
    striker = detect_striker(board).best
    coins = detect_coins(board, exclude=[striker]).coins
    assert len(coins) == 1 and coins[0].kind == KIND_COIN_BLACK


def test_coin_detection_ignores_pocket_zone(board_factory):
    board = board_factory(coins=[("black", pocket_centers()[3])])  # exactly on a pocket
    assert detect_coins(board).coins == []


def test_classify_coin_rules():
    assert classify_coin(ColorStats(0, 10, 30, 0.0))[0] == KIND_COIN_BLACK
    assert classify_coin(ColorStats(0, 10, 240, 0.0))[0] == KIND_COIN_WHITE
    assert classify_coin(ColorStats(0, 200, 150, 0.9))[0] == KIND_QUEEN
    assert classify_coin(ColorStats(20, 90, 230, 0.0)) is None  # board jaisa beige: coin nahi


def test_suppress_duplicates_keeps_best():
    a = Detection(KIND_COIN_BLACK, (100, 100), 13, 0.5)
    b = Detection(KIND_COIN_BLACK, (102, 101), 13, 0.9)
    kept = suppress_duplicates([a, b], 10)
    assert kept == [b]
