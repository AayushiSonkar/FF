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

    def stream(self):
        class Snapshot:
            def __init__(self, data, doc_ref=None):
                self._data = data
                self.reference = doc_ref

            def to_dict(self):
                return self._data

        prefix = f"{self.path}/"
        results = []
        for k, v in self.store.items():
            if k.startswith(prefix) and "/" not in k[len(prefix):]:
                results.append(Snapshot(v, MockDoc(self.store, k)))
        return results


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
    assert "FairStrike" in inst or "FIREBASE_PROJECT_ID" in inst


def test_create_and_update_match_with_mock_client():
    client = MockFirestoreClient()
    fm = FirestoreManager(client=client)
    rec = GameRecord("game_100", "2026-10-01T12:00:00Z", player1_id="PL-001", player2_id="PL-002")
    ok, msg = fm.create_match(rec)
    assert ok is True
    assert "matches/game_100" in client.store

    rec.score_player1 = 6
    ok2, msg2 = fm.update_match(rec)
    assert ok2 is True
    assert client.store["matches/game_100"]["final_result"]["score_player1"] == 6


def test_get_match_history_and_records_with_mock_client():
    client = MockFirestoreClient()
    fm = FirestoreManager(client=client)
    rec = GameRecord("game_101", "2026-10-01T12:00:00Z", player1_id="PL-001", player2_id="PL-002")
    rec.add_shot({"shot_number": 1, "player_id": "PL-001", "result": "VALID"})
    rec.add_foul({"shot_number": 1, "player_id": "PL-001", "rule_id": "R001"})
    fm.upload_game(rec, sync_top_level=True)

    history = fm.get_match_history()
    assert len(history) >= 1
    assert any(m.get("match_id") == "game_101" for m in history)

    shots = fm.get_shot_records("game_101")
    assert len(shots) == 1
    assert shots[0]["shot_number"] == 1

    fouls = fm.get_foul_records("game_101")
    assert len(fouls) == 1
    assert fouls[0]["foul_type"] == "R001"


def test_firestore_disconnected_error_handling():
    fm = FirestoreManager(client=None)
    assert fm.is_connected is False
    rec = GameRecord("game_102", "2026-10-01T12:00:00Z")
    ok, msg = fm.upload_game(rec)
    assert ok is False
    assert "not connected" in msg.lower()
    assert fm.get_match("game_102") is None
    assert fm.get_match_history() == []
    assert fm.get_shot_records("game_102") == []
    assert fm.get_foul_records("game_102") == []


# ---------------------------------------------------------------------------
# Additional tests for robust path resolution, auto-discovery & failure handling
# ---------------------------------------------------------------------------

def test_credentials_relative_path_resolution(tmp_path, monkeypatch):
    """Verifies that relative credential paths resolve against PROJECT_ROOT."""
    from src import config
    resolved = config.resolve_credentials_path("serviceAccountKey.json")
    assert resolved is not None
    assert resolved.is_absolute()
    assert resolved.name == "serviceAccountKey.json"
    assert resolved.parent == config.PROJECT_ROOT


def test_credentials_auto_discovery_fallback(tmp_path, monkeypatch):
    """Verifies auto-discovery of serviceAccountKey.json when env var is empty."""
    from src import config
    key_file = tmp_path / "serviceAccountKey.json"
    key_file.write_text('{"project_id": "test-auto-discover"}', encoding="utf-8")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    discovered = config.resolve_credentials_path(path_str="")
    assert discovered == key_file
    assert discovered.is_file()


def test_project_id_auto_extraction_from_key(tmp_path, monkeypatch):
    """Verifies that project_id is automatically extracted from key JSON if not in env."""
    from src import config
    key_file = tmp_path / "serviceAccountKey.json"
    key_file.write_text('{"project_id": "auto-extracted-proj-123"}', encoding="utf-8")
    pid = config.resolve_project_id(explicit_id="", cred_path=key_file)
    assert pid == "auto-extracted-proj-123"


def test_idempotent_match_updates_prevent_duplicates():
    """Verifies multiple uploads of the same match update in place without duplicates."""
    client = MockFirestoreClient()
    fm = FirestoreManager(client=client)
    rec = GameRecord("game_idempotent_01", "2026-10-01T12:00:00Z", player1_id="P1", player2_id="P2")
    rec.add_shot({"shot_number": 1, "player_id": "P1", "result": "VALID"})

    # First upload
    ok1, _ = fm.upload_game(rec, sync_top_level=True)
    assert ok1 is True
    assert "matches/game_idempotent_01" in client.store
    assert "shots/game_idempotent_01_shot_001" in client.store

    # Second upload with updated score
    rec.score_player1 = 3
    ok2, _ = fm.upload_game(rec, sync_top_level=True)
    assert ok2 is True

    # Count matching keys: must be exactly 1 per document ID (no duplicate entries)
    match_keys = [k for k in client.store if k.startswith("matches/game_idempotent_01")]
    shot_keys = [k for k in client.store if k.startswith("shots/game_idempotent_01_shot_001")]
    assert len(match_keys) == 1
    assert len(shot_keys) == 1
    assert client.store["matches/game_idempotent_01"]["final_result"]["score_player1"] == 3


def test_firestore_write_failure_leaves_local_data_safe():
    """Verifies that network/write exceptions are caught safely and return False."""
    class FailingClient:
        def collection(self, name):
            raise ConnectionError("Simulated Firestore timeout")

    fm = FirestoreManager(client=FailingClient())
    rec = GameRecord("game_fail_01", "2026-10-01T12:00:00Z")
    ok, msg = fm.upload_game(rec)
    assert ok is False
    assert "failed" in msg.lower()
    assert "local data is safe" in msg.lower()


def test_permission_denied_diagnostic_message():
    """Verifies that permission errors produce informative diagnostic messages."""
    class PermissionDeniedClient:
        def collection(self, name):
            raise PermissionError("Missing Cloud Datastore User role")

    fm = FirestoreManager(client=PermissionDeniedClient())
    ok, msg = fm.test_connection()
    assert ok is False
    assert "Permission Denied" in msg


def test_live_cloud_connection_distinguished_from_mock():
    """
    Distinguishes mock testing from live cloud verification:
    If real credentials are not placed on disk, the live connection must report
    not connected rather than falsely claiming success.
    """
    from src import config
    if not config.firebase_credentials_exist():
        fm = FirestoreManager(client=None)
        assert fm.is_connected is False
        assert fm.connect() is False
        assert fm.status in (STATUS_CONFIG_MISSING, "Disconnected")


def test_delete_match_and_player():
    """Verify that delete_match and delete_player remove records cleanly."""
    client = MockFirestoreClient()
    fm = FirestoreManager(client=client)

    rec = GameRecord("game_test_del", "2026-10-01T12:00:00Z", player1_id="P1", player2_id="P2")
    rec.add_shot({"shot_number": 1, "player": "player1", "status": "complete", "result": "VALID"})
    rec.add_foul({"shot_number": 2, "player": "player2", "rule_id": "R001"})
    fm.create_match(rec)

    p1 = PlayerRecord("P1", "Player 1", "2026-10-01T12:00:00Z")
    fm.upload_player(p1)

    assert fm.get_match("game_test_del") is not None
    assert fm.get_player("P1") is not None
    assert len(fm.get_shot_records("game_test_del")) == 1

    ok_del_m, _ = fm.delete_match("game_test_del")
    assert ok_del_m is True
    assert fm.get_match("game_test_del") is None
    assert len(fm.get_shot_records("game_test_del")) == 0

    ok_del_p, _ = fm.delete_player("P1")
    assert ok_del_p is True
    assert fm.get_player("P1") is None


