"""
FairStrike - firestore_manager.py
Firebase / Firestore integration (live cloud connection needs user-supplied credentials).

- If credentials are missing the application keeps working in local mode (no crash).
- The content of the credentials file is never printed or logged. Only the PATH from .env is used.
- Firestore structure:
    <collection>/<game_id>                    -> game summary document
    <collection>/<game_id>/shots/<shot_id>    -> one document per shot
    <collection>/<game_id>/fouls/<foul_id>    -> one document per foul (evidence PATH only, never the image)
- Large files (video/images) are not stored in Firestore.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from src import config
from src.game_manager import GameRecord

LABEL_NOT_CONFIGURED = "Not configured \u2014 Local Mode"
LABEL_CONFIGURED = "Configured, not connected \u2014 Local Mode"
LABEL_CONNECTED = "Connected"


def format_game_document(record: GameRecord) -> Dict[str, Any]:
    return {
        "game_id": record.game_id,
        "created_at": record.created_at,
        "status": record.status,
        "testing_environment": record.testing_environment,
        "total_shots": len(record.shots),
        "total_fouls": len(record.fouls),
    }


def format_shot_document(game_id: str, shot: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    shot_id = f"shot_{int(shot.get('shot_number', 0)):03d}"
    return shot_id, {"game_id": game_id, **shot}


def format_foul_document(game_id: str, foul: Dict[str, Any], index: int) -> Tuple[str, Dict[str, Any]]:
    return f"foul_{index:03d}", {"game_id": game_id, **foul}


class FirestoreManager:
    """Firestore integration wrapper. Inject a fake `client` to test without a live Firebase project."""

    def __init__(self, client: Any = None) -> None:
        self._client = client
        self.status_message = "Firebase connection is not configured (local mode)."

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    @property
    def status_label(self) -> str:
        """Short label for the UI."""
        if self.is_connected:
            return LABEL_CONNECTED
        return LABEL_CONFIGURED if config.is_firebase_configured() else LABEL_NOT_CONFIGURED

    def connect(self) -> bool:
        """Try to connect to Firebase. On failure returns False and sets a safe message."""
        if self._client is not None:
            return True
        if not config.is_firebase_configured():
            self.status_message = (
                "Firebase is not configured: FIREBASE_PROJECT_ID and FIREBASE_CREDENTIALS_PATH are not set "
                "in .env. The application runs in local mode."
            )
            return False
        if not config.firebase_credentials_exist():
            self.status_message = "The credentials file was not found at the configured path. Running in local mode."
            return False
        try:
            import firebase_admin
            from firebase_admin import credentials, firestore

            if not firebase_admin._apps:
                cred = credentials.Certificate(str(config.FIREBASE_CREDENTIALS_PATH))
                firebase_admin.initialize_app(cred, {"projectId": config.FIREBASE_PROJECT_ID})
            self._client = firestore.client()
        except Exception as error:  # only the error type is shown, never private details
            self._client = None
            self.status_message = f"Firebase connection failed ({type(error).__name__}). Running in local mode."
            return False
        self.status_message = "Connected to Firebase / Firestore."
        return True

    def upload_game(self, record: GameRecord) -> Tuple[bool, str]:
        """Upload the game summary, all shots and all fouls."""
        if not self.is_connected:
            return False, "Firebase is not connected; the data is stored locally in game.json only."
        try:
            game_ref = self._client.collection(config.FIRESTORE_COLLECTION).document(record.game_id)
            game_ref.set(format_game_document(record))
            for shot in record.shots:
                shot_id, doc = format_shot_document(record.game_id, shot)
                game_ref.collection("shots").document(shot_id).set(doc)
            for index, foul in enumerate(record.fouls, start=1):
                foul_id, doc = format_foul_document(record.game_id, foul, index)
                game_ref.collection("fouls").document(foul_id).set(doc)
        except Exception as error:
            return False, f"Upload failed ({type(error).__name__}); the local data is safe."
        return True, f"{record.game_id} was uploaded to Firestore."
