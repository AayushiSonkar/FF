"""
UNIT TEST: player management, password hashing, registration, login, and match statistics.
"""

import shutil
from pathlib import Path

import pytest

from src.player_manager import (
    AuthError,
    PlayerRecord,
    list_player_ids,
    load_all_players,
    load_player,
    login_player,
    record_match_result,
    register_player,
)


@pytest.fixture
def clean_player_dir(monkeypatch, tmp_path):
    test_players_dir = tmp_path / "players"
    test_players_dir.mkdir()
    import src.player_manager as pm
    monkeypatch.setattr(pm, "PLAYERS_DIR", test_players_dir)
    return test_players_dir


def test_player_registration_and_login(clean_player_dir):
    p = register_player("Rohan Sharma", "carrom123", avatar="🎯", bio="State player")
    assert p.name == "Rohan Sharma"
    assert p.player_id.startswith("rohan_sharma")
    assert p.avatar == "🎯"
    assert p.password_hash != "carrom123"  # Never plaintext

    # Successful login
    logged = login_player("Rohan Sharma", "carrom123")
    assert logged.player_id == p.player_id

    # Wrong password raises AuthError
    with pytest.raises(AuthError, match="Incorrect password"):
        login_player("Rohan Sharma", "wrongpass")

    # Non-existent user raises AuthError
    with pytest.raises(AuthError, match="No player named"):
        login_player("Unknown User", "pass")


def test_player_validation_rules(clean_player_dir):
    # Too short name
    with pytest.raises(AuthError, match="at least 2 characters"):
        register_player("A", "pass123")

    # Too short password
    with pytest.raises(AuthError, match="at least 4 characters"):
        register_player("Valid Name", "12")

    # Duplicate name
    register_player("Duplicate Player", "pass1234")
    with pytest.raises(AuthError, match="already registered"):
        register_player("Duplicate Player", "pass5678")


def test_record_match_result_updates_stats(clean_player_dir):
    p = register_player("Winner Player", "pass1234")
    record_match_result(p.player_id, "game_001", won=True, shots=8, fouls=1)

    updated = load_player(p.player_id)
    assert updated.matches_played == 1
    assert updated.matches_won == 1
    assert updated.win_rate == 100.0
    assert updated.total_shots == 8
    assert updated.total_fouls == 1
    assert "game_001" in updated.match_ids

    # Second match - loss
    record_match_result(p.player_id, "game_002", won=False, shots=10, fouls=2)
    updated2 = load_player(p.player_id)
    assert updated2.matches_played == 2
    assert updated2.matches_won == 1
    assert updated2.win_rate == 50.0
    assert updated2.total_shots == 18
    assert updated2.total_fouls == 3


def test_calculate_player_stats_from_games(clean_player_dir, tmp_path):
    from src.game_manager import create_game, save_game
    from src.player_manager import calculate_player_stats

    p = register_player("Stats Champion", "pass123")
    games_dir = tmp_path / "test_games"
    games_dir.mkdir()

    g = create_game(games_dir=games_dir, player1_id=p.player_id, player1_name=p.name)
    g.score_player1 = 6
    g.score_player2 = 3
    g.winner_id = p.player_id
    g.winner_name = p.name
    g.add_shot({"shot_number": 1, "player": "player1", "player_id": p.player_id})
    save_game(g, games_dir=games_dir)

    stats = calculate_player_stats(p.player_id, games_dir=games_dir)
    assert stats["matches_played"] == 1
    assert stats["matches_won"] == 1
    assert stats["win_percentage"] == 100.0
    assert stats["total_points"] == 6
    assert len(stats["recent_matches"]) == 1
    assert stats["recent_matches"][0]["won"] is True

