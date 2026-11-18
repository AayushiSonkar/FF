"""
Unit tests for src/turn_manager.py.
Verifies turn state machine, scoring, carrom pocketing rules, and referee overrides.
"""

from src.turn_manager import TurnManager, TurnRecord


def test_initial_match_setup():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1")
    assert tm.current_player_id == "PL-001"
    assert tm.current_player_name == "Alice"
    assert tm.opponent_player_name == "Bob"
    assert tm.turn_number == 1
    assert tm.score_player1 == 0 and tm.score_player2 == 0


def test_shot_counting_and_active_player_attribution():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1")
    shot1 = tm.start_shot()
    assert shot1 == 1
    assert tm.shots_player1 == 1 and tm.shots_player2 == 0


def test_foul_switches_turn_to_opponent():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1")
    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=True,
        foul_reason="Striker pocketed",
    )
    assert rec.foul_status is True
    assert rec.retained_turn is False
    assert tm.fouls_player1 == 1
    # Turn should have switched to Bob
    assert tm.current_turn == "player2"
    assert tm.current_player_name == "Bob"


def test_valid_pocketed_coin_retains_turn():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1")
    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=False,
        pocketed_coins=["white"],
    )
    assert rec.foul_status is False
    assert rec.retained_turn is True
    assert rec.score_delta == 1
    assert tm.score_player1 == 1
    # Alice keeps the turn!
    assert tm.current_turn == "player1"
    assert tm.current_player_name == "Alice"


def test_queen_pocketed_awards_three_points():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1")
    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=False,
        pocketed_coins=["queen"],
    )
    assert rec.score_delta == 3
    assert tm.score_player1 == 3
    assert rec.retained_turn is True


def test_valid_shot_without_pocketed_coin_switches_turn():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1")
    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=False,
        pocketed_coins=[],
    )
    assert rec.retained_turn is False
    assert tm.current_turn == "player2"
    assert tm.current_player_name == "Bob"


def test_umpire_manual_override():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1")
    tm.start_shot()
    # Umpire overrides foul to retain turn (e.g. board obstruction ruled no penalty)
    rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=True,
        foul_reason="Camera glitch",
        umpire_override_retain=True,
        umpire_notes="Referee decision: repeat shot permitted",
    )
    assert rec.umpire_confirmed is True
    assert rec.retained_turn is True
    assert tm.current_turn == "player1"


def test_turn_manager_serialization_roundtrip():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob")
    tm.start_shot()
    tm.record_shot_outcome(1, is_foul=False, pocketed_coins=["white"])
    d = tm.to_dict()
    restored = TurnManager.from_dict(d)
    assert restored.player1_id == "PL-001"
    assert restored.score_player1 == 1
    assert len(restored.turn_history) == 1
