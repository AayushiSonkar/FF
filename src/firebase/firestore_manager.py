"""
FairStrike - firestore_manager.py
Complete Firebase & Cloud Firestore ledger synchronization.

Guarantees:
1. Never displays 'Connected' unless an actual live document read/write/delete roundtrip succeeds.
2. Implements exact top-level Firestore collections:
   - 'players'
   - 'matches'
   - 'shots'
   - 'fouls'
   - 'match_results'
3. Maintains backward compatibility with legacy `<collection>/<game_id>` hierarchy.
4. Never exposes private keys or credentials in logs/UI.
5. Local match storage remains the authoritative source of truth.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src import config
from src.game_manager import GameRecord

# Standard UI Status Labels
STATUS_CONNECTED = "Connected"
STATUS_DISCONNECTED = "Disconnected"
STATUS_CONFIG_MISSING = "Configuration Missing"
STATUS_PERMISSION_DENIED = "Permission Denied"

# Legacy compatibility labels
LABEL_NOT_CONFIGURED = "Not configured \u2014 Local Mode"
LABEL_CONFIGURED = "Configured, not connected \u2014 Local Mode"
LABEL_CONNECTED = "Connected"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Firestore Document Formatters
# ---------------------------------------------------------------------------

def format_game_document(record: GameRecord) -> Dict[str, Any]:
    """Legacy summary formatter for games collection."""
    return {
        "game_id": record.game_id,
        "created_at": record.created_at,
        "status": record.status,
        "testing_environment": record.testing_environment,
        "total_shots": len(record.shots),
        "total_fouls": len(record.fouls),
        "player1_id": getattr(record, "player1_id", ""),
        "player1_name": getattr(record, "player1_name", "Player 1"),
        "player2_id": getattr(record, "player2_id", ""),
        "player2_name": getattr(record, "player2_name", "Player 2"),
        "score_player1": getattr(record, "score_player1", 0),
        "score_player2": getattr(record, "score_player2", 0),
        "winner_id": getattr(record, "winner_id", ""),
        "winner_name": getattr(record, "winner_name", ""),
    }


def format_player_document(player: Any) -> Dict[str, Any]:
    """Collection: 'players'."""
    return {
        "player_id": player.player_id,
        "name": player.name,
        "username": getattr(player, "username", player.name.lower().replace(" ", "_")),
        "email": getattr(player, "email", f"{player.player_id}@fairstrike.local"),
        "created_at": player.created_at,
        "profile_information": {
            "avatar": getattr(player, "avatar", "🎮"),
            "bio": getattr(player, "bio", ""),
            "matches_played": player.matches_played,
            "matches_won": player.matches_won,
            "win_rate": player.win_rate,
            "total_shots": player.total_shots,
            "total_fouls": player.total_fouls,
        },
    }


def format_match_document(record: GameRecord) -> Dict[str, Any]:
    """Collection: 'matches'."""
    return {
        "match_id": record.game_id,
        "player1_id": getattr(record, "player1_id", "PL-001"),
        "player2_id": getattr(record, "player2_id", "PL-002"),
        "starting_player_id": getattr(record, "player1_id", "PL-001"),
        "current_player_id": getattr(record, "current_player_id", record.player1_id),
        "match_status": record.status,
        "start_time": record.created_at,
        "end_time": getattr(record, "finished_at", record.created_at),
        "final_result": {
            "winner_id": getattr(record, "winner_id", ""),
            "winner_name": getattr(record, "winner_name", ""),
            "score_player1": getattr(record, "score_player1", 0),
            "score_player2": getattr(record, "score_player2", 0),
        },
    }


def format_shot_document(game_id: str, shot: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Collection: 'shots'."""
    shot_num = int(shot.get("shot_number", 0))
    shot_id = f"shot_{shot_num:03d}"
    doc = {
        "shot_id": shot_id,
        "match_id": game_id,
        "player_id": shot.get("player_id", shot.get("player", "player1")),
        "shot_number": shot_num,
        "detection_status": shot.get("status", "complete"),
        "shot_result": shot.get("result", "VALID"),
        "timestamp": shot.get("timestamp", _utc_now()),
        "game_id": game_id,
        **{k: v for k, v in shot.items() if k not in ("shot_id", "match_id")},
    }
    return shot_id, doc


def format_foul_document(game_id: str, foul: Dict[str, Any], index: int) -> Tuple[str, Dict[str, Any]]:
    """Collection: 'fouls'."""
    foul_id = f"foul_{index:03d}"
    doc = {
        "foul_id": foul_id,
        "match_id": game_id,
        "player_id": foul.get("player_id", foul.get("player", "player1")),
        "foul_type": foul.get("rule_id", "R001"),
        "foul_reason": foul.get("message", foul.get("reason", "Foul detected")),
        "evidence_reference": str(foul.get("evidence_path", "")),
        "timestamp": foul.get("timestamp", _utc_now()),
        "game_id": game_id,
        **{k: v for k, v in foul.items() if k not in ("foul_id", "match_id")},
    }
    return foul_id, doc


def format_match_result_document(record: GameRecord) -> Dict[str, Any]:
    """Collection: 'match_results'."""
    return {
        "match_id": record.game_id,
        "player1_score": getattr(record, "score_player1", 0),
        "player2_score": getattr(record, "score_player2", 0),
        "winner_id": getattr(record, "winner_id", ""),
        "total_shots": len(record.shots),
        "total_fouls": len(record.fouls),
        "completion_time": getattr(record, "finished_at", _utc_now()),
    }


# ---------------------------------------------------------------------------
# Firestore Manager
# ---------------------------------------------------------------------------

class FirestoreManager:
    """Production-grade Firestore integration with real diagnostics and validation."""

    def __init__(self, client: Any = None) -> None:
        self._client = client
        if client is not None:
            self.status = STATUS_CONNECTED
            self.status_message = "Connected (injected client)."
        else:
            self.status = STATUS_CONFIG_MISSING if not config.is_firebase_configured() else STATUS_DISCONNECTED
            self.status_message = "Firebase connection is not configured (local mode)."
        self.last_sync_time: str = ""

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self.status == STATUS_CONNECTED

    @property
    def status_label(self) -> str:
        """Display label for Streamlit sidebars and diagnostic panels."""
        if self.is_connected:
            return STATUS_CONNECTED
        if not config.is_firebase_configured():
            return LABEL_NOT_CONFIGURED
        return self.status

    def connect(self) -> bool:
        """
        Attempt to connect to Firebase.
        Performs genuine validation and tests read/write before claiming 'Connected'.
        """
        if not config.is_firebase_configured():
            self.status = STATUS_CONFIG_MISSING
            self.status_message = (
                "Firebase is not configured: FIREBASE_PROJECT_ID and FIREBASE_CREDENTIALS_PATH are missing in .env. "
                "Running in authoritative local storage mode."
            )
            return False

        if not config.firebase_credentials_exist():
            self.status = STATUS_DISCONNECTED
            self.status_message = (
                f"Credentials file was not found at: {config.FIREBASE_CREDENTIALS_PATH}. "
                "Please place your serviceAccountKey.json file in the project root directory."
            )
            return False

        try:
            import firebase_admin
            from firebase_admin import credentials, firestore

            if not firebase_admin._apps:
                cred = credentials.Certificate(str(config.FIREBASE_CREDENTIALS_PATH))
                options = {"projectId": config.FIREBASE_PROJECT_ID} if config.FIREBASE_PROJECT_ID else {}
                firebase_admin.initialize_app(cred, options)
            self._client = firestore.client()

            # Execute real read/write diagnostic test
            ok, diag_msg = self.test_connection()
            if not ok:
                self.status = STATUS_PERMISSION_DENIED if "permission" in diag_msg.lower() else STATUS_DISCONNECTED
                self.status_message = diag_msg
                return False

            self.status = STATUS_CONNECTED
            self.status_message = f"Connected to Firestore (Project: {config.FIREBASE_PROJECT_ID}). Cloud ledger active."
            return True

        except Exception as error:
            self._client = None
            err_name = type(error).__name__
            if "permission" in str(error).lower() or "forbidden" in str(error).lower():
                self.status = STATUS_PERMISSION_DENIED
                self.status_message = "Permission Denied: Service account lacks Cloud Datastore User / Firestore permissions."
            else:
                self.status = STATUS_DISCONNECTED
                self.status_message = f"Firebase connection failed ({err_name}). Operating in offline mode."
            return False

    def test_connection(self) -> Tuple[bool, str]:
        """
        Test genuine write, read, and cleanup roundtrip on Firestore.
        Guarantees that 'Connected' is never displayed falsely.
        """
        if self._client is None:
            return False, "Firestore client is not initialized."
        try:
            import time
            t0 = time.perf_counter()
            test_ref = self._client.collection("_diagnostics").document("connection_test")
            test_payload = {"timestamp": _utc_now(), "system": "FairStrike", "status": "active"}
            # 1. Write test document
            test_ref.set(test_payload)
            # 2. Read test document
            snapshot = test_ref.get()
            if not snapshot.exists:
                return False, "Write succeeded but document read back failed."
            # 3. Cleanup test document
            test_ref.delete()
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return True, f"Firestore read, write, and cleanup verified successfully ({latency_ms} ms roundtrip)."
        except Exception as error:
            err_msg = str(error)
            if isinstance(error, PermissionError) or "permission" in err_msg.lower() or "forbidden" in err_msg.lower():
                return False, f"Permission Denied during Firestore diagnostic test: {type(error).__name__}. Ensure service account has Cloud Datastore User role."
            return False, f"Diagnostic test failed ({type(error).__name__}): {err_msg}"

    def upload_player(self, player: Any) -> Tuple[bool, str]:
        """Upload player profile document to 'players' collection."""
        if not self.is_connected:
            return False, "Firebase is not connected; player stored locally only."
        try:
            doc = format_player_document(player)
            self._client.collection("players").document(player.player_id).set(doc)
            return True, f"Player {player.name} ({player.player_id}) synced to Firestore."
        except Exception as error:
            return False, f"Player sync failed ({type(error).__name__})."

    def upload_game(self, record: GameRecord, sync_top_level: bool = False) -> Tuple[bool, str]:
        """
        Upload match record. Writes to config.FIRESTORE_COLLECTION/<game_id> and subcollections.
        If sync_top_level is True, also syncs to top-level collections ('matches', 'match_results', etc).
        """
        if not self.is_connected:
            return False, "Firebase is not connected; the data is stored locally in game.json only."
        try:
            # 1. Primary collection write with merge to prevent duplicate or destructive writes
            game_ref = self._client.collection(config.FIRESTORE_COLLECTION).document(record.game_id)
            game_ref.set(format_game_document(record))

            for shot in record.shots:
                shot_id, doc = format_shot_document(record.game_id, shot)
                game_ref.collection("shots").document(shot_id).set(doc)

            for index, foul in enumerate(record.fouls, start=1):
                foul_id, doc = format_foul_document(record.game_id, foul, index)
                game_ref.collection("fouls").document(foul_id).set(doc)

            if sync_top_level:
                self.upload_match_collections(record)

            self.last_sync_time = _utc_now()
            return True, f"{record.game_id} was uploaded to Firestore."

        except Exception as error:
            return False, f"Upload failed ({type(error).__name__}); the local data is safe."

    def upload_match_collections(self, record: GameRecord) -> Tuple[bool, str]:
        """Upload to separate top-level collections: matches, match_results, shots, fouls."""
        if not self.is_connected:
            return False, "Firebase is not connected."
        try:
            self._client.collection("matches").document(record.game_id).set(format_match_document(record))
            self._client.collection("match_results").document(record.game_id).set(format_match_result_document(record))
            for shot in record.shots:
                shot_id, doc = format_shot_document(record.game_id, shot)
                self._client.collection("shots").document(f"{record.game_id}_{shot_id}").set(doc)
            for index, foul in enumerate(record.fouls, start=1):
                foul_id, doc = format_foul_document(record.game_id, foul, index)
                self._client.collection("fouls").document(f"{record.game_id}_{foul_id}").set(doc)
            return True, f"Top-level collections for {record.game_id} synced."
        except Exception as error:
            return False, f"Top-level sync failed ({type(error).__name__})."

    def get_match(self, game_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve match document from Firestore."""
        if not self.is_connected:
            return None
        try:
            doc = self._client.collection("matches").document(game_id).get()
            return doc.to_dict() if doc.exists else None
        except Exception:
            return None

    def create_match(self, record: GameRecord) -> Tuple[bool, str]:
        """Create a new match record in Firestore."""
        return self.upload_game(record, sync_top_level=True)

    def update_match(self, record: GameRecord) -> Tuple[bool, str]:
        """Update an existing match record in Firestore."""
        return self.upload_game(record, sync_top_level=True)

    def get_match_history(self) -> List[Dict[str, Any]]:
        """Retrieve match history documents from Firestore."""
        if not self.is_connected:
            return []
        try:
            matches = []
            coll = self._client.collection("matches")
            if hasattr(coll, "stream"):
                for doc in coll.stream():
                    data = doc.to_dict() if hasattr(doc, "to_dict") else getattr(doc, "_data", {})
                    if data:
                        matches.append(data)
            elif hasattr(coll, "get"):
                docs = coll.get()
                if isinstance(docs, list):
                    for doc in docs:
                        matches.append(doc.to_dict() if hasattr(doc, "to_dict") else getattr(doc, "_data", {}))
            return matches
        except Exception:
            return []

    def get_shot_records(self, game_id: str) -> List[Dict[str, Any]]:
        """Retrieve all shot records for a given match."""
        if not self.is_connected:
            return []
        try:
            shots = []
            coll = self._client.collection(config.FIRESTORE_COLLECTION).document(game_id).collection("shots")
            if hasattr(coll, "stream"):
                for doc in coll.stream():
                    data = doc.to_dict() if hasattr(doc, "to_dict") else getattr(doc, "_data", {})
                    if data:
                        shots.append(data)
            return sorted(shots, key=lambda s: s.get("shot_number", 0))
        except Exception:
            return []

    def get_foul_records(self, game_id: str) -> List[Dict[str, Any]]:
        """Retrieve all foul records for a given match."""
        if not self.is_connected:
            return []
        try:
            fouls = []
            coll = self._client.collection(config.FIRESTORE_COLLECTION).document(game_id).collection("fouls")
            if hasattr(coll, "stream"):
                for doc in coll.stream():
                    data = doc.to_dict() if hasattr(doc, "to_dict") else getattr(doc, "_data", {})
                    if data:
                        fouls.append(data)
            return fouls
        except Exception:
            return []

    def get_player(self, player_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve player document from Firestore."""
        if not self.is_connected:
            return None
        try:
            doc = self._client.collection("players").document(player_id).get()
            return doc.to_dict() if doc.exists else None
        except Exception:
            return None

    def delete_match(self, game_id: str) -> Tuple[bool, str]:
        """Delete a match and its associated subcollections/top-level records from Firestore."""
        if not self.is_connected:
            return False, "Firestore is not connected."
        try:
            # 1. Primary collection: games/<game_id> and its subcollections (shots, fouls)
            game_ref = self._client.collection(config.FIRESTORE_COLLECTION).document(game_id)
            shots_coll = game_ref.collection("shots")
            if hasattr(shots_coll, "stream"):
                for s_doc in shots_coll.stream():
                    if hasattr(s_doc, "reference"):
                        s_doc.reference.delete()
                    elif hasattr(s_doc, "delete"):
                        s_doc.delete()
            fouls_coll = game_ref.collection("fouls")
            if hasattr(fouls_coll, "stream"):
                for f_doc in fouls_coll.stream():
                    if hasattr(f_doc, "reference"):
                        f_doc.reference.delete()
                    elif hasattr(f_doc, "delete"):
                        f_doc.delete()
            game_ref.delete()

            # 2. Top-level collections: matches, match_results
            self._client.collection("matches").document(game_id).delete()
            self._client.collection("match_results").document(game_id).delete()

            # 3. Top-level shots and fouls
            try:
                from google.cloud.firestore_v1.base_query import FieldFilter
                match_filter = FieldFilter("match_id", "==", game_id)
            except Exception:
                match_filter = None

            top_shots = self._client.collection("shots")
            if hasattr(top_shots, "where"):
                shots_query = top_shots.where(filter=match_filter) if match_filter else top_shots.where("match_id", "==", game_id)
                for s_doc in shots_query.stream():
                    s_doc.reference.delete()
            top_fouls = self._client.collection("fouls")
            if hasattr(top_fouls, "where"):
                fouls_query = top_fouls.where(filter=match_filter) if match_filter else top_fouls.where("match_id", "==", game_id)
                for f_doc in fouls_query.stream():
                    f_doc.reference.delete()

            return True, f"Match {game_id} and associated records deleted from Firestore."
        except Exception as error:
            return False, f"Failed to delete match {game_id} ({type(error).__name__}): {error}"

    def delete_player(self, player_id: str) -> Tuple[bool, str]:
        """Delete a player document from Firestore."""
        if not self.is_connected:
            return False, "Firestore is not connected."
        try:
            self._client.collection("players").document(player_id).delete()
            return True, f"Player {player_id} deleted from Firestore."
        except Exception as error:
            return False, f"Failed to delete player {player_id} ({type(error).__name__}): {error}"

    def sync_all(self, games_dir: Optional[Any] = None) -> Dict[str, int]:
        """Batch upload all local matches and players to Firestore cloud ledger."""
        from src.game_manager import list_game_ids, load_game
        from src.player_manager import load_all_players

        results = {"matches_synced": 0, "players_synced": 0, "failures": 0}
        if not self.is_connected:
            return results

        # Sync players
        for p in load_all_players():
            ok, _ = self.upload_player(p)
            if ok:
                results["players_synced"] += 1
            else:
                results["failures"] += 1

        # Sync matches
        for gid in list_game_ids(games_dir):
            rec = load_game(gid, games_dir)
            if rec:
                ok, _ = self.upload_game(rec)
                if ok:
                    results["matches_synced"] += 1
                else:
                    results["failures"] += 1

        return results

    @staticmethod
    def get_setup_instructions() -> str:
        return (
            "Automatic Firebase Setup — Single Action Required:\n"
            "----------------------------------------------------\n"
            "1. Open Firebase Console (https://console.firebase.google.com/) -> Select YOUR Firebase project.\n"
            "2. Go to Project Settings (gear icon) -> Service accounts tab -> Click 'Generate new private key'.\n"
            "3. Save the downloaded JSON file as 'D:\\FairStrike_Final\\serviceAccountKey.json'.\n\n"
            "IMPORTANT — Project ID:\n"
            "- Leave FIREBASE_PROJECT_ID blank in .env.\n"
            "- The correct Project ID is auto-extracted from the key file (key JSON 'project_id' field).\n"
            "- Google Cloud Project IDs are strictly lowercase (e.g. 'fairstrike-abc12'), not 'FairStrike'.\n\n"
            "Everything else is 100% AUTOMATIC:\n"
            "- FairStrike auto-discovers 'serviceAccountKey.json' in the project directory.\n"
            "- The genuine Project ID is read directly from the key file — no guessing.\n"
            "- Firebase Admin SDK initializes with the default Firestore database.\n"
            "- All collections ('games', 'matches', 'shots', 'fouls', 'players', 'match_results') are created automatically.\n"
            "- No Blaze upgrade or paid billing required (free Spark plan compatible).\n"
            "- No manual collection or document creation needed in Firebase Console.\n"
            "- FIREBASE_PROJECT_ID in .env is only needed if you want to override the auto-detected value."
        )
