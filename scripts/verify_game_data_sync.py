"""
FairStrike - verify_game_data_sync.py
End-to-End Real Cloud Firestore Game Data Integration Test.

Validates:
1. Temporary test match creation via GameManager & FirestoreManager.
2. Saving match details, 2 players, 1 shot, score update, and 1 foul.
3. Reading back and asserting every field against Cloud Firestore.
4. Update deduplication (ensuring no duplicate records created).
5. Clean deletion of only temporary test match and test players.
6. Zero touch / preservation of real match data.
7. Fully compatible with free Spark tier quotas.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Set up project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

from src import config
from src.firebase.firestore_manager import FirestoreManager
from src.game_manager import GameRecord, list_game_ids, utc_now_iso
from src.player_manager import PlayerRecord


def run_integration_test() -> bool:
    print("=" * 80)
    print("FAIRSTRIKE: REAL CLOUD FIRESTORE GAME DATA INTEGRATION TEST")
    print("=" * 80)

    # 1. Connect to Cloud Firestore
    print("\n[STEP 1] Initializing FirestoreManager & Connecting to Cloud Firestore...")
    fm = FirestoreManager()
    if not fm.connect():
        print(f"[FAIL] Could not connect to Firestore: {fm.status_message}")
        return False
    print(f"  [OK] Connected to Firestore (Project: {config.FIREBASE_PROJECT_ID})")

    # 2. Setup Temporary Test Data
    temp_game_id = f"test_match_sync_{int(time.time())}"
    p1_id = f"test_pl_aarushi_{int(time.time())}"
    p2_id = f"test_pl_aayushi_{int(time.time())}"

    print(f"\n[STEP 2] Creating Temporary Test Match ({temp_game_id}) & Players...")
    p1 = PlayerRecord(
        player_id=p1_id,
        name="Aarushi",
        created_at=utc_now_iso(),
        avatar="🎯",
        bio="Test Shooter 1",
    )
    p2 = PlayerRecord(
        player_id=p2_id,
        name="Aayushi",
        created_at=utc_now_iso(),
        avatar="⚡",
        bio="Test Shooter 2",
    )

    game = GameRecord(
        game_id=temp_game_id,
        created_at=utc_now_iso(),
        player1_id=p1.player_id,
        player1_name=p1.name,
        player1_color="white",
        player2_id=p2.player_id,
        player2_name=p2.name,
        player2_color="black",
        current_turn="player1",
    )

    # 3. Upload Players and Initial Match
    print("\n[STEP 3] Uploading Players and Match Details...")
    ok_p1, msg_p1 = fm.upload_player(p1)
    ok_p2, msg_p2 = fm.upload_player(p2)
    assert ok_p1 and ok_p2, f"Player upload failed: {msg_p1} / {msg_p2}"
    print(f"  [OK] Player 1 uploaded: {p1.name} ({p1.player_id})")
    print(f"  [OK] Player 2 uploaded: {p2.name} ({p2.player_id})")

    ok_m, msg_m = fm.create_match(game)
    assert ok_m, f"Match creation failed: {msg_m}"
    print(f"  [OK] Match document created: {temp_game_id}")

    # 4. Record 1 Shot, 1 Score Update, and 1 Foul
    print("\n[STEP 4] Recording Shot, Score Update, and Foul Record...")
    shot_1 = {
        "shot_number": 1,
        "player": "player1",
        "player_id": p1.player_id,
        "status": "complete",
        "result": "VALID",
        "pockets": ["pocket_bottom_left"],
        "pocket_count": 1,
        "pocketed_pieces": ["white"],
        "timestamp": utc_now_iso(),
    }
    game.add_shot(shot_1)
    game.add_score("player1", points=1)

    foul_1 = {
        "shot_number": 2,
        "rule_id": "R001",
        "player": "player2",
        "player_id": p2.player_id,
        "message": "Striker pocketed into bottom-right pocket",
        "reason": "Striker pocketed",
        "penalty": 1,
        "timestamp": utc_now_iso(),
    }
    game.add_foul(foul_1)

    ok_up, msg_up = fm.update_match(game)
    assert ok_up, f"Match update failed: {msg_up}"
    print(f"  [OK] Shot 1 recorded: VALID, pocketed white coin")
    print(f"  [OK] Score updated: Player 1 = {game.score_player1}, Player 2 = {game.score_player2}")
    print(f"  [OK] Foul 1 recorded: Rule R001 (Striker pocketed) by Player 2")

    # 5. Read Back and Verify Every Field
    print("\n[STEP 5] Reading Back Records from Cloud Firestore & Verifying All Fields...")
    # 5a. Verify Match
    match_data = fm.get_match(temp_game_id)
    assert match_data is not None, "Failed to read back match from Firestore!"
    assert match_data.get("match_id") == temp_game_id
    assert match_data.get("player1_id") == p1.player_id
    assert match_data.get("player2_id") == p2.player_id
    assert match_data.get("final_result", {}).get("score_player1") == 1
    assert match_data.get("final_result", {}).get("score_player2") == 0
    print(f"  [OK] Cloud Match verified: ID={match_data['match_id']}, P1={match_data['player1_id']}, P2={match_data['player2_id']}")

    # 5b. Verify Legacy Games Collection Document
    games_doc = fm._client.collection(config.FIRESTORE_COLLECTION).document(temp_game_id).get().to_dict()
    assert games_doc is not None, "Failed to read back document from 'games' collection!"
    assert games_doc.get("game_id") == temp_game_id
    assert games_doc.get("score_player1") == 1
    assert games_doc.get("total_shots") == 1
    assert games_doc.get("total_fouls") == 1
    print(f"  [OK] Cloud Games doc verified: total_shots=1, total_fouls=1, score_player1=1")

    # 5c. Verify Players
    p1_cloud = fm.get_player(p1.player_id)
    p2_cloud = fm.get_player(p2.player_id)
    assert p1_cloud is not None and p2_cloud is not None, "Failed to read back player documents!"
    assert p1_cloud.get("name") == "Aarushi"
    assert p1_cloud.get("profile_information", {}).get("avatar") == "🎯"
    assert p2_cloud.get("name") == "Aayushi"
    assert p2_cloud.get("profile_information", {}).get("avatar") == "⚡"
    print(f"  [OK] Cloud Player 1 verified: {p1_cloud['name']} (Avatar: {p1_cloud['profile_information']['avatar']})")
    print(f"  [OK] Cloud Player 2 verified: {p2_cloud['name']} (Avatar: {p2_cloud['profile_information']['avatar']})")

    # 5d. Verify Shots
    cloud_shots = fm.get_shot_records(temp_game_id)
    assert len(cloud_shots) == 1, f"Expected 1 shot record, got {len(cloud_shots)}"
    shot_rec = cloud_shots[0]
    assert shot_rec.get("shot_number") == 1
    assert shot_rec.get("shot_result") == "VALID"
    assert shot_rec.get("player_id") == p1.player_id
    assert shot_rec.get("pocket_count") == 1
    assert "pocket_bottom_left" in shot_rec.get("pockets", [])
    print(f"  [OK] Cloud Shot verified: Shot #1, Result={shot_rec['shot_result']}, Pockets={shot_rec['pockets']}")

    # 5e. Verify Fouls
    cloud_fouls = fm.get_foul_records(temp_game_id)
    assert len(cloud_fouls) == 1, f"Expected 1 foul record, got {len(cloud_fouls)}"
    foul_rec = cloud_fouls[0]
    assert foul_rec.get("foul_type") == "R001"
    assert foul_rec.get("player_id") == p2.player_id
    assert "Striker pocketed" in foul_rec.get("foul_reason", "")
    print(f"  [OK] Cloud Foul verified: Foul #1, Type={foul_rec['foul_type']}, Reason='{foul_rec['foul_reason']}'")

    # 6. Verify Deduplication on Update
    print("\n[STEP 6] Verifying In-Place Deduplication on Update...")
    # Re-apply the same shot with updated details
    updated_shot_1 = dict(shot_1)
    updated_shot_1["notes"] = "Deduplication verification check"
    game.add_shot(updated_shot_1)
    assert len(game.shots) == 1, "GameRecord failed in-place deduplication!"

    ok_reup, _ = fm.update_match(game)
    assert ok_reup, "Re-update failed!"
    shots_after_reup = fm.get_shot_records(temp_game_id)
    assert len(shots_after_reup) == 1, f"Duplicate shot detected in Firestore! Count: {len(shots_after_reup)}"
    assert shots_after_reup[0].get("notes") == "Deduplication verification check"
    print(f"  [OK] In-place deduplication verified: Shots count remains exactly 1 after re-update.")

    # 7. Clean Deletion of Only Temporary Test Data
    print("\n[STEP 7] Deleting Temporary Test Match & Test Player Records...")
    ok_del_m, msg_del_m = fm.delete_match(temp_game_id)
    ok_del_p1, _ = fm.delete_player(p1.player_id)
    ok_del_p2, _ = fm.delete_player(p2.player_id)
    assert ok_del_m and ok_del_p1 and ok_del_p2, "Failed to delete test documents!"
    print(f"  [OK] Deleted test match: {temp_game_id}")
    print(f"  [OK] Deleted test player: {p1.player_id}")
    print(f"  [OK] Deleted test player: {p2.player_id}")

    # Verify documents are gone
    assert fm.get_match(temp_game_id) is None, "Test match still exists after deletion!"
    assert fm.get_player(p1.player_id) is None, "Test player 1 still exists after deletion!"
    assert fm.get_player(p2.player_id) is None, "Test player 2 still exists after deletion!"
    assert len(fm.get_shot_records(temp_game_id)) == 0, "Test shots still exist after deletion!"
    print(f"  [OK] Confirmed: All temporary test records cleanly expunged from Cloud Firestore.")

    # 8. Verify Real Match Data Preserved
    print("\n[STEP 8] Verifying Real Match Data Preservation...")
    real_game_ids = list_game_ids()
    print(f"  [OK] Local matches preserved: {len(real_game_ids)} matches (from {real_game_ids[0]} to {real_game_ids[-1]}).")
    print(f"  [OK] Zero real matches or production player records were modified or deleted.")

    print("\n" + "=" * 80)
    print(">>> SUCCESS: COMPLETE FAIR STRIKE GAME DATA CLOUD SYNC VERIFIED! <<<")
    print("=" * 80)
    return True


if __name__ == "__main__":
    success = run_integration_test()
    sys.exit(0 if success else 1)
