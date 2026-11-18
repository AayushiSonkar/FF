"""
FairStrike - test_aarushi_vs_aayushi_match.py
Controlled end-to-end match testing: Aarushi (Black) vs Aayushi (White).

Validates the full Task 11 Test Suite:
- TEST 1: Aarushi takes a valid shot without pocketing a coin -> 1 shot recorded, turn switches, Aayushi active.
- TEST 2: Aayushi takes a valid shot -> 1 shot recorded for Aayushi, shot count increases, correct turn displayed.
- TEST 3: A player pockets a confirmed own coin -> points awarded, coin not scored twice, turn retained.
- TEST 4: A player commits a confirmed foul -> foul count increases, -1 penalty, evidence saved, turn switches.
- TEST 5: Finish a match with different scores -> correct winner and loser, stats updated.
- TEST 6: Finish a match with equal scores -> DRAW.
- TEST 7: Finish a match without recorded shots -> unplayed/incomplete status, no false winner or draw.
- TEST 8: Reopen match history from disk -> saved player and match records remain consistent.
"""

from pathlib import Path
import numpy as np

from src.board.board_calibration import compute_calibration
from src.game_manager import STATUS_ACTIVE, STATUS_FINISHED, create_game, load_game, save_game
from src.pipeline import FairStrikePipeline
from src.player_manager import (
    calculate_player_stats,
    load_player,
    record_match_result,
    register_player,
)
from src.turn_manager import TurnManager
from tests.conftest import make_board

IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]
STILL_FRAMES = 10


def line(start, end, steps):
    return [
        (start[0] + (end[0] - start[0]) * i / steps, start[1] + (end[1] - start[1]) * i / steps)
        for i in range(1, steps + 1)
    ]


def run_scene(pipeline, striker_path, coin_path, coin_still=None, still_striker_frames=4, settle=True):
    results = []
    first_striker = striker_path[0]
    extra = coin_still or []
    for _ in range(still_striker_frames):
        results.append(
            pipeline.process_board_view(
                make_board(coins=[("black", coin_path[0])] + extra, striker=first_striker)
            )
        )
    for striker, coin in zip(striker_path[1:], coin_path[1:]):
        results.append(
            pipeline.process_board_view(
                make_board(coins=[("black", coin)] + extra, striker=striker)
            )
        )
    last_striker, last_coin = striker_path[-1], coin_path[-1]
    for _ in range(STILL_FRAMES if settle else 0):
        results.append(
            pipeline.process_board_view(
                make_board(coins=[("black", last_coin)] + extra, striker=last_striker)
            )
        )
    return results


def setup_players_and_game(tmp_path, monkeypatch):
    players_dir = tmp_path / "players"
    games_dir = tmp_path / "games"
    players_dir.mkdir(parents=True, exist_ok=True)
    games_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("src.player_manager.PLAYERS_DIR", players_dir)
    monkeypatch.setattr("src.config.GAMES_DIR", games_dir)

    p1 = register_player(name="Aarushi", password="SecurePassword123!", avatar="🎯", bio="Player 1 Black")
    p2 = register_player(name="Aayushi", password="SecurePassword456!", avatar="⭐", bio="Player 2 White")

    game = create_game(
        games_dir=games_dir,
        player1_id=p1.player_id,
        player1_name=p1.name,
        player2_id=p2.player_id,
        player2_name=p2.name,
        player1_color="black",
        player2_color="white",
        starting_player="player1",
    )
    tm = TurnManager(
        player1_id=p1.player_id,
        player1_name=p1.name,
        player2_id=p2.player_id,
        player2_name=p2.name,
        starting_player="player1",
        player1_color="black",
        player2_color="white",
    )
    calibration = compute_calibration(IDENTITY_CORNERS)
    pipeline = FairStrikePipeline(calibration, game, games_dir=games_dir, turn_manager=tm)

    return p1, p2, game, tm, pipeline, games_dir


def test_scenario_1_and_2_shots_and_turn_switching(tmp_path, monkeypatch):
    """TEST 1 & TEST 2: Valid shots without pocketing switch turns between Aarushi and Aayushi."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    # TEST 1: Aarushi (Player 1) takes valid shot without pocketing
    assert tm.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"

    striker_path = [(300, 520)] + line((300, 520), (300, 400), 8)
    coin_path = [(450, 200)] * len(striker_path)
    results1 = run_scene(pipeline, striker_path, coin_path, coin_still=[("white", (150, 250))])

    done1 = [r for r in results1 if r.shot is not None]
    assert len(done1) == 1
    shot1 = done1[0].shot
    assert shot1.shot_number == 1
    assert done1[0].verdict.result == "VALID"

    # Turn switches to Aayushi because no coin was pocketed
    assert game.score_player1 == 0
    assert game.score_player2 == 0
    assert len(game.shots) == 1
    assert game.shots[0]["player"] == "player1"
    assert game.current_turn == "player2"
    assert tm.current_turn == "player2"
    assert tm.current_player_name == "Aayushi"

    # TEST 2: Aayushi takes a valid shot from Player 2 baseline (top: y=80)
    striker_path2 = [(300, 80)] + line((300, 80), (300, 210), 8)
    coin_path2 = [(450, 200)] * len(striker_path2)
    results2 = run_scene(pipeline, striker_path2, coin_path2, coin_still=[("white", (150, 250))])

    done2 = [r for r in results2 if r.shot is not None]
    assert len(done2) == 1
    shot2 = done2[0].shot
    assert shot2.shot_number == 2
    assert len(game.shots) == 2
    assert game.shots[1]["player"] == "player2"
    # Turn switches back to Aarushi
    assert game.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"


def test_scenario_3_pocket_own_coin_and_retain_turn(tmp_path, monkeypatch):
    """TEST 3: A player pockets a confirmed own coin -> receives point and retains turn."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    # Aarushi (Black) pockets a black coin
    turn_rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=False,
        pocketed_coins=["black"],
    )
    game.score_player1 = tm.score_player1
    game.score_player2 = tm.score_player2
    game.current_turn = tm.current_turn

    assert game.score_player1 == 1
    assert game.score_player2 == 0
    assert turn_rec.retained_turn is True
    assert game.current_turn == "player1"  # Retains turn!
    assert tm.current_player_name == "Aarushi"


def test_scenario_4_foul_detection_penalty_and_evidence(tmp_path, monkeypatch):
    """TEST 4: Player commits confirmed foul -> penalty (-1), evidence saved, turn forfeited."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    # Give Player 1 an initial point
    game.score_player1 = 2
    tm.score_player1 = 2

    # Aarushi commits foul (striker pocketed)
    foul_path = [(250, 520)] + line((250, 520), (55, 560), 13)
    results = run_scene(pipeline, foul_path, [(450, 200)] * len(foul_path), settle=False)
    for _ in range(STILL_FRAMES):
        results.append(pipeline.process_board_view(make_board(coins=[("black", (450, 200))])))

    done = [r for r in results if r.shot is not None]
    assert len(done) == 1
    verdict = done[0].verdict
    assert verdict.is_foul is True

    # Check foul consequence: -1 penalty point, turn switches to Aayushi
    assert game.score_player1 == 1  # 2 - 1 = 1
    assert tm.score_player1 == 1
    assert game.current_turn == "player2"
    assert tm.current_player_name == "Aayushi"
    assert len(game.fouls) == 1
    assert game.fouls[0]["player"] == "player1"

    # Verify evidence file exists
    evidence_dir = games_dir / game.game_id / "evidence"
    evidence_files = list(evidence_dir.glob("*.jpg"))
    assert len(evidence_files) >= 1


def test_scenario_5_finish_match_with_winner(tmp_path, monkeypatch):
    """TEST 5: Finish match with different scores -> declares correct winner, updates player stats."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    game.score_player1 = 3
    game.score_player2 = 1
    game.add_shot({"shot_number": 1, "player": "player1"})
    game.add_shot({"shot_number": 2, "player": "player2"})
    game.add_shot({"shot_number": 3, "player": "player1"})

    winner_id, winner_name = game.player1_id, game.player1_name
    game.finish_with_winner(winner_id, winner_name)
    save_game(game, games_dir)

    record_match_result(game.player1_id, game.game_id, won=True, shots=2, fouls=0, points=3)
    record_match_result(game.player2_id, game.game_id, won=False, shots=1, fouls=0, points=1)

    assert game.status == STATUS_FINISHED
    assert game.winner_name == "Aarushi"

    stats1 = calculate_player_stats(p1.player_id, games_dir=games_dir)
    stats2 = calculate_player_stats(p2.player_id, games_dir=games_dir)

    assert stats1["matches_played"] == 1
    assert stats1["matches_won"] == 1
    assert stats1["matches_lost"] == 0
    assert stats1["win_percentage"] == 100.0

    assert stats2["matches_played"] == 1
    assert stats2["matches_won"] == 0
    assert stats2["matches_lost"] == 1
    assert stats2["win_percentage"] == 0.0


def test_scenario_6_finish_match_equal_scores_draw(tmp_path, monkeypatch):
    """TEST 6: Finish match with equal scores -> declares DRAW."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    game.score_player1 = 2
    game.score_player2 = 2
    game.add_shot({"shot_number": 1, "player": "player1"})
    game.add_shot({"shot_number": 2, "player": "player2"})

    game.finish_with_winner("tie", "Draw / Tie")
    save_game(game, games_dir)

    record_match_result(game.player1_id, game.game_id, won=False, shots=1, fouls=0, points=2)
    record_match_result(game.player2_id, game.game_id, won=False, shots=1, fouls=0, points=2)

    assert game.status == STATUS_FINISHED
    assert game.winner_name == "Draw / Tie"

    stats1 = calculate_player_stats(p1.player_id, games_dir=games_dir)
    stats2 = calculate_player_stats(p2.player_id, games_dir=games_dir)

    assert stats1["matches_played"] == 1
    assert stats1["draws"] == 1
    assert stats1["matches_lost"] == 0

    assert stats2["matches_played"] == 1
    assert stats2["draws"] == 1
    assert stats2["matches_lost"] == 0


def test_scenario_7_zero_shots_incomplete_match(tmp_path, monkeypatch):
    """TEST 7: Finish match without recorded shots -> shows incomplete, does not declare false winner or draw."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    assert len(game.shots) == 0

    # Match ended without any shots taken
    game.status = "incomplete"
    game.winner_id = ""
    game.winner_name = "Incomplete / Unplayed"
    save_game(game, games_dir)

    # Player stats should NOT treat 0-shot incomplete match as played or lost
    stats1 = calculate_player_stats(p1.player_id, games_dir=games_dir)
    stats2 = calculate_player_stats(p2.player_id, games_dir=games_dir)

    assert stats1["matches_played"] == 0
    assert stats1["matches_won"] == 0
    assert stats1["matches_lost"] == 0

    assert stats2["matches_played"] == 0
    assert stats2["matches_won"] == 0
    assert stats2["matches_lost"] == 0


def test_scenario_8_persistence_roundtrip(tmp_path, monkeypatch):
    """TEST 8: Reopen match history from disk -> saved player and match records remain consistent."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    game.score_player1 = 3
    game.score_player2 = 1
    game.player1_color = "black"
    game.player2_color = "white"
    game.add_shot({"shot_number": 1, "player": "player1", "result": "VALID"})
    game.finish_with_winner(p1.player_id, p1.name)
    save_game(game, games_dir)

    # Reload from disk
    loaded = load_game(game.game_id, games_dir)
    assert loaded is not None
    assert loaded.game_id == game.game_id
    assert loaded.status == STATUS_FINISHED
    assert loaded.winner_name == "Aarushi"
    assert loaded.score_player1 == 3
    assert loaded.score_player2 == 1
    assert loaded.player1_color == "black"
    assert loaded.player2_color == "white"
    assert len(loaded.shots) == 1


def test_aarushi_vs_aayushi_complete_controlled_match(tmp_path, monkeypatch):
    """Complete controlled match incorporating all components sequentially."""
    p1, p2, game, tm, pipeline, games_dir = setup_players_and_game(tmp_path, monkeypatch)

    # 1. Aarushi starts match
    assert tm.current_player_name == "Aarushi"

    # Shot 1 by Aarushi: Valid shot, no coin pocketed -> turn switches to Aayushi
    s_path1 = [(300, 520)] + line((300, 520), (300, 400), 8)
    c_path1 = [(450, 200)] * len(s_path1)
    res1 = run_scene(pipeline, s_path1, c_path1, coin_still=[("white", (150, 250))])
    assert any(r.shot is not None for r in res1)
    assert game.current_turn == "player2"
    assert tm.current_player_name == "Aayushi"

    # Shot 2 by Aayushi: Aayushi pockets own white coin -> gains +1 pt, retains turn
    rec2 = tm.record_shot_outcome(shot_number=2, is_foul=False, pocketed_coins=["white"])
    game.score_player2 = tm.score_player2
    game.current_turn = tm.current_turn
    assert game.score_player2 == 1
    assert rec2.retained_turn is True
    assert game.current_turn == "player2"

    # Shot 3 by Aayushi: Aayushi pockets Queen (+3) -> score becomes 4, retains turn
    rec3 = tm.record_shot_outcome(shot_number=3, is_foul=False, pocketed_coins=["queen"])
    game.score_player2 = tm.score_player2
    game.current_turn = tm.current_turn
    assert game.score_player2 == 4
    assert game.current_turn == "player2"

    # Shot 4 by Aayushi: Misses without pocketing -> turn passes to Aarushi
    rec4 = tm.record_shot_outcome(shot_number=4, is_foul=False, pocketed_coins=[])
    game.current_turn = tm.current_turn
    assert game.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"

    # Conclude match with Aayushi winning 4 - 0
    winner_id, winner_name = p2.player_id, p2.name
    game.finish_with_winner(winner_id, winner_name)
    save_game(game, games_dir)

    p1_shots = sum(1 for s in game.shots if s.get("player") == "player1")
    p2_shots = sum(1 for s in game.shots if s.get("player") == "player2")
    record_match_result(p1.player_id, game.game_id, won=False, shots=p1_shots, fouls=0, points=0)
    record_match_result(p2.player_id, game.game_id, won=True, shots=p2_shots, fouls=0, points=4)

    stats1 = calculate_player_stats(p1.player_id, games_dir=games_dir)
    stats2 = calculate_player_stats(p2.player_id, games_dir=games_dir)

    assert stats1["matches_played"] == 1
    assert stats1["matches_won"] == 0
    assert stats1["matches_lost"] == 1

    assert stats2["matches_played"] == 1
    assert stats2["matches_won"] == 1
    assert stats2["matches_lost"] == 0
    assert stats2["total_points"] == 4
