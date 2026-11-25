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


def test_strict_queen_cover_successful_follow_up_shot():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1", player1_color="white", player2_color="black")
    tm.require_queen_cover = True

    # Shot 1: Alice pockets Queen alone
    tm.start_shot()
    rec1 = tm.record_shot_outcome(1, is_foul=False, pocketed_coins=["queen"])
    assert rec1.retained_turn is True
    assert tm.current_turn == "player1"
    assert tm.queen_status == "pending_cover"
    assert tm.queen_claimer == "player1"
    assert tm.score_player1 == 0  # Points not awarded until covered!

    # Shot 2: Alice pockets her own coin "white" to cover!
    tm.start_shot()
    rec2 = tm.record_shot_outcome(2, is_foul=False, pocketed_coins=["white"])
    assert rec2.retained_turn is True
    assert tm.queen_status == "covered"
    assert tm.queen_claimer is None
    # 3 (queen) + 1 (white coin) = 4 points
    assert tm.score_player1 == 4
    assert tm.current_turn == "player1"


def test_strict_queen_cover_failed_follow_up_shot():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1", player1_color="white")
    tm.require_queen_cover = True

    # Shot 1: Alice pockets Queen alone
    tm.start_shot()
    tm.record_shot_outcome(1, is_foul=False, pocketed_coins=["queen"])
    assert tm.queen_status == "pending_cover"

    # Shot 2: Alice misses cover shot (no coins pocketed)
    tm.start_shot()
    rec2 = tm.record_shot_outcome(2, is_foul=False, pocketed_coins=[])
    assert rec2.retained_turn is False
    assert tm.queen_status == "on_board"  # Returned to center
    assert tm.queen_claimer is None
    assert tm.score_player1 == 0
    assert tm.current_turn == "player2"  # Turn passes to Bob


def test_strict_queen_cover_foul_on_follow_up_shot():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1", player1_color="white")
    tm.require_queen_cover = True
    tm.score_player1 = 2

    # Shot 1: Alice pockets Queen alone
    tm.start_shot()
    tm.record_shot_outcome(1, is_foul=False, pocketed_coins=["queen"])

    # Shot 2: Alice commits a foul on the cover shot
    tm.start_shot()
    rec2 = tm.record_shot_outcome(2, is_foul=True, foul_reason="Striker pocketed")
    assert rec2.foul_status is True
    assert tm.queen_status == "on_board"  # Cancelled
    assert tm.queen_claimer is None
    assert tm.score_player1 == 1  # 2 - 1 penalty
    assert tm.current_turn == "player2"


def test_strict_queen_cover_in_same_shot():
    tm = TurnManager("PL-001", "Alice", "PL-002", "Bob", starting_player="player1", player1_color="white")
    tm.require_queen_cover = True

    # Single shot pockets Queen AND White coin
    tm.start_shot()
    rec = tm.record_shot_outcome(1, is_foul=False, pocketed_coins=["queen", "white"])
    assert rec.retained_turn is True
    assert tm.queen_status == "covered"
    assert tm.score_player1 == 4  # 3 (queen) + 1 (coin)
    assert tm.current_turn == "player1"
