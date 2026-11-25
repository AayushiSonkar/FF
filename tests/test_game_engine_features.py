"""
UNIT TESTS: Game Engine Features (Winner Determination, Summaries, Match Lifecycle).
"""

from src.game_manager import (
    GameRecord,
    STATUS_ACTIVE,
    STATUS_FINISHED,
    STATUS_INCOMPLETE,
    determine_winner,
    finalize_and_close_match,
    get_match_summary,
)


def test_determine_winner_player1_ahead():
    game = GameRecord(
        game_id="game_test",
        created_at="2026-11-23T20:00:00+00:00",
        player1_id="PL-001",
        player1_name="Aarushi",
        player2_id="PL-002",
        player2_name="Aayushi",
        score_player1=5,
        score_player2=3,
    )
    w_id, w_name = determine_winner(game)
    assert w_id == "PL-001"
    assert w_name == "Aarushi"


def test_determine_winner_player2_ahead():
    game = GameRecord(
        game_id="game_test",
        created_at="2026-11-23T20:00:00+00:00",
        player1_id="PL-001",
        player1_name="Aarushi",
        player2_id="PL-002",
        player2_name="Aayushi",
        score_player1=2,
        score_player2=6,
    )
    w_id, w_name = determine_winner(game)
    assert w_id == "PL-002"
    assert w_name == "Aayushi"


def test_determine_winner_tie():
    game = GameRecord(
        game_id="game_test",
        created_at="2026-11-23T20:00:00+00:00",
        player1_id="PL-001",
        player1_name="Aarushi",
        player2_id="PL-002",
        player2_name="Aayushi",
        score_player1=4,
        score_player2=4,
    )
    w_id, w_name = determine_winner(game)
    assert w_id == "tie"
    assert w_name == "Draw / Tie"


def test_get_match_summary_structure():
    game = GameRecord(
        game_id="game_test",
        created_at="2026-11-23T20:00:00+00:00",
        player1_id="PL-001",
        player1_name="Aarushi",
        player2_id="PL-002",
        player2_name="Aayushi",
        score_player1=3,
        score_player2=1,
        shots=[
            {"shot_number": 1, "player_id": "PL-001", "result": "VALID"},
            {"shot_number": 2, "player_id": "PL-002", "result": "FOUL"},
        ],
        fouls=[
            {"foul_id": "foul_001", "player_id": "PL-002", "rule_id": "R001"},
        ],
    )
    summary = get_match_summary(game)
    assert summary["game_id"] == "game_test"
    assert summary["winner_name"] == "Aarushi"
    assert summary["total_shots"] == 2
    assert summary["total_fouls"] == 1
    assert summary["player1_shots"] == 1
    assert summary["player2_shots"] == 1
    assert summary["player1_fouls"] == 0
    assert summary["player2_fouls"] == 1


def test_finalize_and_close_match_with_no_shots(tmp_path):
    games_dir = tmp_path / "games"
    game = GameRecord(
        game_id="game_empty",
        created_at="2026-11-23T20:00:00+00:00",
        player1_id="PL-001",
        player1_name="Aarushi",
        player2_id="PL-002",
        player2_name="Aayushi",
    )
    ok, msg = finalize_and_close_match(game, games_dir=games_dir)
    assert ok is True
    assert game.status == STATUS_INCOMPLETE
    assert "incomplete" in msg.lower()
