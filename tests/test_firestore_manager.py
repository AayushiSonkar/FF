"""
Unit tests for src/firebase/firestore_manager.py.
Verifies Firestore document schemas, top-level collections, diagnostic test cycle, and offline safety.
"""

from src.firebase.firestore_manager import (
    FirestoreManager,
    STATUS_CONFIG_MISSING,
    STATUS_CONNECTED,
    format_foul_document,
    format_game_document,
    format_match_document,
    format_match_result_document,
    format_player_document,
    format_shot_document,
)
from src.game_manager import GameRecord
from src.player_manager import PlayerRecord


class MockDoc:
    def __init__(self, store, path):
        self.store = store
        self.path = path

    def set(self, data):
        self.store[self.path] = data

    def get(self):
        class Snapshot:
            def __init__(self, exists, data):
                self.exists = exists
                self._data = data

            def to_dict(self):
                return self._data

        exists = self.path in self.store
        return Snapshot(exists, self.store.get(self.path, {}))

    def delete(self):
        self.store.pop(self.path, None)

    def collection(self, name):
        return MockCollection(self.store, f"{self.path}/{name}")


class MockCollection:
    def __init__(self, store, path):
        self.store = store
        self.path = path

    def document(self, doc_id):
        return MockDoc(self.store, f"{self.path}/{doc_id}")


class MockFirestoreClient:
    def __init__(self):
        self.store = {}

    def collection(self, name):
        return MockCollection(self.store, name)


def test_format_player_document():
    p = PlayerRecord("PL-001", "Alice Wonder", "2026-10-01T12:00:00Z", avatar="⭐", bio="Carrom pro")
    doc = format_player_document(p)
    assert doc["player_id"] == "PL-001"
    assert doc["name"] == "Alice Wonder"
    assert doc["profile_information"]["avatar"] == "⭐"


def test_format_match_and_result_documents():
    rec = GameRecord("game_099", "2026-10-01T12:00:00Z", player1_id="PL-001", player2_id="PL-002")
    rec.score_player1 = 5
    rec.score_player2 = 3
    rec.winner_id = "PL-001"
    rec.winner_name = "Alice Wonder"

    m_doc = format_match_document(rec)
    assert m_doc["match_id"] == "game_099"
    assert m_doc["final_result"]["winner_name"] == "Alice Wonder"

    r_doc = format_match_result_document(rec)
    assert r_doc["match_id"] == "game_099"
    assert r_doc["player1_score"] == 5
    assert r_doc["player2_score"] == 3


def test_mock_client_diagnostic_roundtrip():
    client = MockFirestoreClient()
    fm = FirestoreManager(client=client)
    ok, msg = fm.test_connection()
    assert ok is True
    assert "verified" in msg.lower()
    # Ensure cleanup deleted the test doc
    assert "_diagnostics/connection_test" not in client.store


def test_upload_player_with_mock_client():
    client = MockFirestoreClient()
    fm = FirestoreManager(client=client)
    p = PlayerRecord("PL-002", "Bob Smith", "2026-10-01T12:00:00Z")
    ok, msg = fm.upload_player(p)
    assert ok is True
    assert "players/PL-002" in client.store
    assert client.store["players/PL-002"]["name"] == "Bob Smith"


def test_upload_match_collections_with_mock_client():
    client = MockFirestoreClient()
    fm = FirestoreManager(client=client)
    rec = GameRecord("game_099", "2026-10-01T12:00:00Z", player1_id="PL-001", player2_id="PL-002")
    rec.add_shot({"shot_number": 1, "player_id": "PL-001", "result": "VALID"})
    rec.add_foul({"shot_number": 1, "player_id": "PL-001", "rule_id": "R001"})

    ok, msg = fm.upload_match_collections(rec)
    assert ok is True
    assert "matches/game_099" in client.store
    assert "match_results/game_099" in client.store
    assert "shots/game_099_shot_001" in client.store
    assert "fouls/game_099_foul_001" in client.store


def test_firestore_setup_instructions():
    inst = FirestoreManager.get_setup_instructions()
    assert "serviceAccountKey.json" in inst
    assert "FIREBASE_PROJECT_ID" in inst
