"""
FairStrike - Comprehensive End-to-End Match Acceptance Script.
Verifies Priority 1 (4-shot match, FSM transitions, automatic turn switching, scoring, fouls)
and Priority 3 (Consistency between TurnManager, GameRecord, and saved disk state).
"""
import sys
import json
from pathlib import Path
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.board.board_calibration import compute_calibration, BOARD_VIEW_SIZE
from src.game_manager import (
    create_game,
    load_game,
    save_game,
    finalize_and_close_match,
    STATUS_ACTIVE,
    STATUS_FINISHED,
)
from src.pipeline import FairStrikePipeline
from src.player_manager import register_player, load_player, calculate_player_stats
from src.turn_manager import TurnManager
from src.shot.shot_detector import ShotState
from src.firebase.firestore_manager import FirestoreManager
from tests.conftest import make_board

IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]
GAMES_DIR = PROJECT_ROOT / "data" / "games"
PLAYERS_DIR = PROJECT_ROOT / "data" / "players"

def line_pts(start, end, steps):
    return [
        (
            start[0] + (end[0] - start[0]) * i / steps,
            start[1] + (end[1] - start[1]) * i / steps,
        )
        for i in range(1, steps + 1)
    ]

def run_match_audit():
    print("=" * 80)
    print("FAIRSTRIKE ACCEPTANCE AUDIT: 4-SHOT MATCH (AARUSHI VS AAYUSHI)")
    print("Environment: simulated/digital carrom-board environment")
    print("=" * 80)

    # 1. Setup Players
    p1 = load_player("aarushi")
    if p1 is None:
        p1 = register_player(name="Aarushi", password="Password123!", avatar="🔴", bio="Player 1 - Black")
    p2 = load_player("aayushi")
    if p2 is None:
        p2 = register_player(name="Aayushi", password="Password456!", avatar="⚪", bio="Player 2 - White")
    print(f"[SETUP] Player 1: {p1.name} (ID: {p1.player_id}, Color: black)")
    print(f"[SETUP] Player 2: {p2.name} (ID: {p2.player_id}, Color: white)")

    # 2. Create Game
    game = create_game(
        games_dir=GAMES_DIR,
        player1_id=p1.player_id,
        player1_name=p1.name,
        player2_id=p2.player_id,
        player2_name=p2.name,
        player1_color="black",
        player2_color="white",
        starting_player="player1",
    )
    game_id = game.game_id
    print(f"[GAME] Created game `{game.game_id}` at {GAMES_DIR / game_id}")

    # 3. Setup TurnManager & Pipeline
    tm = TurnManager(
        player1_id=p1.player_id,
        player1_name=p1.name,
        player2_id=p2.player_id,
        player2_name=p2.name,
        starting_player="player1",
        player1_color="black",
        player2_color="white",
    )
    calib = compute_calibration(IDENTITY_CORNERS)
    firestore = FirestoreManager() # operates offline if credentials missing
    pipeline = FairStrikePipeline(
        calibration=calib,
        game=game,
        games_dir=GAMES_DIR,
        turn_manager=tm,
        firestore=firestore,
    )

    fsm_logs = []
    shot_records = []

    def log_fsm_transition(frame_num, old_state, new_state, striker_pos, baseline, shooter):
        if old_state != new_state:
            fsm_logs.append({
                "frame": frame_num,
                "transition": f"{old_state} -> {new_state}",
                "striker_pos": striker_pos,
                "baseline": baseline,
                "active_shooter": shooter,
            })
            print(f"  [FSM Frame #{frame_num:03d}] {old_state:15s} -> {new_state:15s} | Striker: {striker_pos} | Baseline: {baseline} | Turn: {shooter}")

    global_frame = 0

    # -------------------------------------------------------------------------
    # SHOT 1: Aarushi (Player 1) - Valid flick, no pocket -> Turn switches to Aayushi
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("SHOT 1: Aarushi (Player 1, Bottom baseline) - Normal flick, no pocket")
    print("-" * 70)
    assert tm.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"

    coins_s1 = [("black", (200, 200)), ("white", (400, 200)), ("queen", (300, 300))]
    s_start = (300, 520) # bottom baseline (player1)
    s_flick = line_pts(s_start, (300, 380), steps=6)
    s_end = s_flick[-1]

    # Pre-shot still frames (striker ready on baseline)
    last_state = pipeline.shot_detector.state.value
    for _ in range(6):
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s1, striker=s_start))
        log_fsm_transition(global_frame, last_state, res.state, s_start, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    # Moving frames (flick)
    for pos in s_flick:
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s1, striker=pos))
        log_fsm_transition(global_frame, last_state, res.state, pos, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    # Settle frames
    completed_res1 = None
    for _ in range(10):
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s1, striker=s_end))
        log_fsm_transition(global_frame, last_state, res.state, s_end, res.baseline_classification, tm.current_player_name)
        last_state = res.state
        if res.shot is not None:
            completed_res1 = res

    assert completed_res1 is not None, "Shot 1 did not complete!"
    assert completed_res1.verdict.result == "VALID"
    assert len(game.shots) == 1
    shot1_meta = game.shots[0]
    print(f"[SHOT 1 VERIFIED] Player: {shot1_meta['player_name']} | Result: {shot1_meta['result']} | Pocketed: {shot1_meta['pocketed_coins']}")
    print(f"[SHOT 1 SCORE] Aarushi: {tm.score_player1}, Aayushi: {tm.score_player2}")
    print(f"[SHOT 1 TURN SWITCH] Next Turn: {tm.current_player_name} (turn key: {tm.current_turn})")
    assert tm.current_turn == "player2", f"Expected turn to switch to player2, got {tm.current_turn}"
    assert tm.current_player_name == "Aayushi"
    assert game.current_turn == "player2"
    shot_records.append(shot1_meta)

    # -------------------------------------------------------------------------
    # SHOT 2: Aayushi (Player 2) - Valid flick from top baseline, no pocket -> Turn switches to Aarushi
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("SHOT 2: Aayushi (Player 2, Top baseline) - Normal flick, no pocket")
    print("-" * 70)
    assert tm.current_turn == "player2"
    assert tm.current_player_name == "Aayushi"

    s2_start = (300, 80) # top baseline (player2)
    s2_flick = line_pts(s2_start, (300, 220), steps=6)
    s2_end = s2_flick[-1]

    # Pre-shot still frames
    for _ in range(6):
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s1, striker=s2_start))
        log_fsm_transition(global_frame, last_state, res.state, s2_start, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    # Moving frames
    for pos in s2_flick:
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s1, striker=pos))
        log_fsm_transition(global_frame, last_state, res.state, pos, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    # Settle frames
    completed_res2 = None
    for _ in range(10):
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s1, striker=s2_end))
        log_fsm_transition(global_frame, last_state, res.state, s2_end, res.baseline_classification, tm.current_player_name)
        last_state = res.state
        if res.shot is not None:
            completed_res2 = res

    assert completed_res2 is not None, "Shot 2 did not complete!"
    assert completed_res2.verdict.result == "VALID"
    assert len(game.shots) == 2
    shot2_meta = game.shots[1]
    print(f"[SHOT 2 VERIFIED] Player: {shot2_meta['player_name']} | Result: {shot2_meta['result']} | Pocketed: {shot2_meta['pocketed_coins']}")
    print(f"[SHOT 2 SCORE] Aarushi: {tm.score_player1}, Aayushi: {tm.score_player2}")
    print(f"[SHOT 2 TURN SWITCH] Next Turn: {tm.current_player_name} (turn key: {tm.current_turn})")
    assert tm.current_turn == "player1", f"Expected turn to switch to player1, got {tm.current_turn}"
    assert tm.current_player_name == "Aarushi"
    assert game.current_turn == "player1"
    shot_records.append(shot2_meta)

    # -------------------------------------------------------------------------
    # SHOT 3: Aarushi (Player 1) - Pockets black coin -> Score +1, Retains Turn!
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("SHOT 3: Aarushi (Player 1, Bottom baseline) - Pockets black coin (Score +1, Retain Turn)")
    print("-" * 70)
    assert tm.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"

    s3_start = (300, 520)
    s3_flick = line_pts(s3_start, (300, 350), steps=6)
    s3_end = (300, 350)

    # Black coin starts at (80, 80) near top-left pocket (45, 45) (dist ~49.5px, within reach 67.5px)
    coins_before_s3 = [("black", (80, 80)), ("white", (400, 200)), ("queen", (300, 300))]
    # After shot: black coin entered pocket and disappeared
    coins_after_s3 = [("white", (400, 200)), ("queen", (300, 300))]

    for _ in range(6):
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_before_s3, striker=s3_start))
        log_fsm_transition(global_frame, last_state, res.state, s3_start, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    for pos in s3_flick:
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_before_s3, striker=pos))
        log_fsm_transition(global_frame, last_state, res.state, pos, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    completed_res3 = None
    for _ in range(12):
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_after_s3, striker=s3_end))
        log_fsm_transition(global_frame, last_state, res.state, s3_end, res.baseline_classification, tm.current_player_name)
        last_state = res.state
        if res.shot is not None:
            completed_res3 = res

    assert completed_res3 is not None, "Shot 3 did not complete!"
    assert completed_res3.verdict.result == "VALID"
    assert len(game.shots) == 3
    shot3_meta = game.shots[2]
    print(f"[SHOT 3 VERIFIED] Player: {shot3_meta['player_name']} | Result: {shot3_meta['result']} | Pocketed: {shot3_meta['pocketed_coins']}")
    print(f"[SHOT 3 SCORE] Aarushi: {tm.score_player1}, Aayushi: {tm.score_player2}")
    print(f"[SHOT 3 TURN RETENTION] Active Turn: {tm.current_player_name} (retained: True)")
    assert tm.score_player1 == 1, f"Expected Aarushi score 1, got {tm.score_player1}"
    assert tm.score_player2 == 0
    assert tm.current_turn == "player1", "Turn should be retained after pocketing own coin!"
    assert tm.current_player_name == "Aarushi"
    assert game.current_turn == "player1"
    shot_records.append(shot3_meta)

    # -------------------------------------------------------------------------
    # SHOT 4: Aarushi (Player 1) - Striker in pocket -> R001 FOUL, -1 penalty, Turn switches to Aayushi
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("SHOT 4: Aarushi (Player 1, Bottom baseline) - Striker pocketed (R001 FOUL, -1 penalty)")
    print("-" * 70)
    assert tm.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"

    s4_start = (300, 520)
    # Flick towards bottom-left corner pocket (45, 555), reaching near pocket (60, 540)
    s4_flick = line_pts(s4_start, (60, 540), steps=6)

    coins_s4 = [("white", (400, 200)), ("queen", (300, 300))]

    for _ in range(6):
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s4, striker=s4_start))
        log_fsm_transition(global_frame, last_state, res.state, s4_start, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    for pos in s4_flick:
        global_frame += 1
        res = pipeline.process_board_view(make_board(coins=coins_s4, striker=pos))
        log_fsm_transition(global_frame, last_state, res.state, pos, res.baseline_classification, tm.current_player_name)
        last_state = res.state

    completed_res4 = None
    for _ in range(12):
        global_frame += 1
        # striker disappears in pocket at end of shot
        res = pipeline.process_board_view(make_board(coins=coins_s4, striker=None))
        log_fsm_transition(global_frame, last_state, res.state, None, res.baseline_classification, tm.current_player_name)
        last_state = res.state
        if res.shot is not None:
            completed_res4 = res

    assert completed_res4 is not None, "Shot 4 did not complete!"
    assert completed_res4.verdict.result == "FOUL", f"Expected FOUL, got {completed_res4.verdict.result}"
    assert len(game.shots) == 4
    assert len(game.fouls) == 1
    shot4_meta = game.shots[3]
    foul4_meta = game.fouls[0]
    print(f"[SHOT 4 VERIFIED] Player: {shot4_meta['player_name']} | Result: {shot4_meta['result']} | Foul Rule: {foul4_meta['rule_id']} - {foul4_meta['message']}")
    print(f"[SHOT 4 SCORE AFTER PENALTY] Aarushi: {tm.score_player1}, Aayushi: {tm.score_player2}")
    print(f"[SHOT 4 TURN SWITCH AFTER FOUL] Next Turn: {tm.current_player_name}")
    assert tm.score_player1 == 0, f"Expected Aarushi score to decrease from 1 to 0, got {tm.score_player1}"
    assert tm.fouls_player1 == 1, f"Expected Aarushi fouls = 1, got {tm.fouls_player1}"
    assert tm.current_turn == "player2", f"Expected turn to switch to player2 after foul, got {tm.current_turn}"
    assert tm.current_player_name == "Aayushi"
    assert game.current_turn == "player2"
    shot_records.append(shot4_meta)

    # -------------------------------------------------------------------------
    # 4. Finalize Match
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FINALIZING MATCH")
    print("=" * 80)
    ok, msg = finalize_and_close_match(game, GAMES_DIR, firestore)
    print(f"[FINALIZATION] Status: {game.status.upper()} | Winner: {game.winner_name or 'DRAW / TIE'} | Msg: {msg}")
    assert game.status == STATUS_FINISHED
    assert "Draw" in game.winner_name or game.winner_name == "DRAW"

    # -------------------------------------------------------------------------
    # PRIORITY 3: VERIFY SYNCHRONIZATION ACROSS ALL LAYERS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PRIORITY 3 VERIFICATION: CONSISTENCY AUDIT")
    print("=" * 80)
    
    # Reload game from disk
    loaded_game = load_game(game_id, GAMES_DIR)
    assert loaded_game is not None, "Failed to load saved game from disk!"

    # Scoreboard data from TurnManager
    sb = tm.get_scoreboard_data()

    tm_total_shots = tm.shots_player1 + tm.shots_player2
    print(f"Layer 1: TurnManager   -> P1 Score: {tm.score_player1}, P2 Score: {tm.score_player2}, Total Shots: {tm_total_shots}, Fouls: {tm.fouls_player1 + tm.fouls_player2}")
    print(f"Layer 2: GameRecord    -> P1 Score: {game.score_player1}, P2 Score: {game.score_player2}, Total Shots: {len(game.shots)}, Fouls: {len(game.fouls)}")
    print(f"Layer 3: Disk (JSON)   -> P1 Score: {loaded_game.score_player1}, P2 Score: {loaded_game.score_player2}, Total Shots: {len(loaded_game.shots)}, Fouls: {len(loaded_game.fouls)}")

    # Check identical values
    assert tm.score_player1 == game.score_player1 == loaded_game.score_player1 == 0
    assert tm.score_player2 == game.score_player2 == loaded_game.score_player2 == 0
    assert tm_total_shots == len(game.shots) == len(loaded_game.shots) == 4
    assert (tm.fouls_player1 + tm.fouls_player2) == len(game.fouls) == len(loaded_game.fouls) == 1

    # Verify no duplicate shots or fouls
    shot_numbers = [s["shot_number"] for s in loaded_game.shots]
    assert shot_numbers == [1, 2, 3, 4], f"Non-consecutive or duplicate shot numbers: {shot_numbers}"
    foul_shot_ids = [f["shot_number"] for f in loaded_game.fouls]
    assert foul_shot_ids == [4], f"Unexpected foul records: {foul_shot_ids}"

    # Verify evidence file exists on disk
    evidence_dir = GAMES_DIR / game_id / "evidence"
    evidence_files = list(evidence_dir.glob("*.jpg"))
    print(f"[EVIDENCE] Saved evidence files in {evidence_dir}: {[f.name for f in evidence_files]}")
    assert len(evidence_files) >= 1, "Evidence image was not written to disk!"

    # Save FSM logs to disk for inspection
    log_output_path = GAMES_DIR / game_id / "acceptance_fsm_transition_log.json"
    with open(log_output_path, "w", encoding="utf-8") as f:
        json.dump({
            "game_id": game_id,
            "total_frames_processed": global_frame,
            "fsm_transitions": fsm_logs,
            "shots": shot_records,
            "final_scores": {
                "player1": tm.score_player1,
                "player2": tm.score_player2,
            },
            "final_fouls": {
                "player1": tm.fouls_player1,
                "player2": tm.fouls_player2,
            },
            "winner": game.winner_name,
        }, f, indent=2)

    print(f"[LOGS] FSM transition log saved to {log_output_path}")
    print("\n>>> ALL ACCEPTANCE CHECKS PASSED SUCCESSFULLY. <<<")
    return True

if __name__ == "__main__":
    success = run_match_audit()
    sys.exit(0 if success else 1)
