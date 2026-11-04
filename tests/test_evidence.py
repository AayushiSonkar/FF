"""UNIT TEST: evidence naming, no-overwrite, image saving, game manager and Firestore formatting."""

from datetime import datetime

import cv2
import numpy as np

from src.evidence.evidence_manager import (
    build_evidence_filename,
    list_evidence,
    save_evidence,
    unique_path,
)
from src.firebase.firestore_manager import (
    FirestoreManager,
    format_foul_document,
    format_game_document,
    format_shot_document,
)
from src.game_manager import GameRecord, create_game, list_game_ids, load_game, next_game_id, save_game
from src.objects.detection_common import KIND_STRIKER, Detection
from src.rules.rule_engine import RuleContext, RuleEngine
from src.shot.shot_detector import ShotInfo

WHEN = datetime(2026, 10, 3, 15, 30, 45)


def foul_verdict():
    shot = ShotInfo(1, "complete", 1, 10, (300.0, 300.0), (20.0, 20.0), False, 5.0, [], [], 1, 1, [])
    return RuleEngine().evaluate(RuleContext(shot))


# ---------------- evidence ----------------
def test_evidence_filename_format():
    assert build_evidence_filename(3, "R001", WHEN) == "evidence_shot003_R001_20261003_153045.jpg"


def test_unique_path_never_overwrites(tmp_path):
    first = tmp_path / "a.jpg"
    first.write_bytes(b"x")
    second = unique_path(first)
    assert second.name == "a_2.jpg"
    second.write_bytes(b"y")
    assert unique_path(first).name == "a_3.jpg"


def test_save_evidence_writes_readable_jpg_without_overwrite(tmp_path):
    board = np.full((600, 600, 3), (170, 210, 235), np.uint8)
    dets = [Detection(KIND_STRIKER, (300.0, 300.0), 20.0, 0.9)]
    verdict = foul_verdict()
    p1 = save_evidence(board, dets, verdict, "game_001", 1, tmp_path, WHEN)
    p2 = save_evidence(board, dets, verdict, "game_001", 1, tmp_path, WHEN)  # same second
    assert p1 != p2 and p1.is_file() and p2.is_file()
    assert p1.parent == tmp_path / "game_001" / "evidence"
    assert cv2.imread(str(p1)).shape == (600, 600, 3)
    assert len(list_evidence("game_001", tmp_path)) == 2


# ---------------- game manager ----------------
def test_game_ids_increase_and_nothing_overwritten(tmp_path):
    assert next_game_id(tmp_path) == "game_001"
    g1 = create_game(tmp_path)
    g1.add_shot({"shot_number": 1})
    save_game(g1, tmp_path)
    g2 = create_game(tmp_path)
    assert (g1.game_id, g2.game_id) == ("game_001", "game_002")
    assert list_game_ids(tmp_path) == ["game_001", "game_002"]
    assert (tmp_path / "game_002" / "evidence").is_dir()
    assert load_game("game_001", tmp_path).shots == [{"shot_number": 1}]  # purana safe


def test_load_missing_or_broken_game(tmp_path):
    assert load_game("game_404", tmp_path) is None
    (tmp_path / "game_001").mkdir()
    (tmp_path / "game_001" / "game.json").write_text("{not json", encoding="utf-8")
    assert load_game("game_001", tmp_path) is None


# ---------------- firestore formatting (no Firebase needed) ----------------
def test_firestore_document_formats():
    record = GameRecord("game_001", "2026-10-03T10:00:00+00:00")
    record.add_shot({"shot_number": 2, "result": "FOUL"})
    record.add_foul({"shot_number": 2, "rule_id": "R001", "evidence_path": "game_001/evidence/a.jpg"})
    game_doc = format_game_document(record)
    assert game_doc["game_id"] == "game_001" and game_doc["total_shots"] == 1 and game_doc["total_fouls"] == 1
    assert "shots" not in game_doc  # bade lists sub-collections me jati hain
    shot_id, shot_doc = format_shot_document("game_001", record.shots[0])
    assert shot_id == "shot_002" and shot_doc["game_id"] == "game_001"
    foul_id, foul_doc = format_foul_document("game_001", record.fouls[0], 1)
    assert foul_id == "foul_001" and foul_doc["evidence_path"].endswith("a.jpg")


def test_firestore_manager_without_config_does_not_crash(monkeypatch):
    from src import config
    monkeypatch.setattr(config, "FIREBASE_PROJECT_ID", "")
    monkeypatch.setattr(config, "FIREBASE_CREDENTIALS_PATH", None)
    manager = FirestoreManager()
    assert manager.connect() is False and not manager.is_connected
    ok, message = manager.upload_game(GameRecord("game_001", "t"))
    assert ok is False and "local" in message.lower()
    assert manager.status_label.startswith("Not configured")


class FakeDoc:
    def __init__(self, store, path):
        self.store, self.path = store, path

    def set(self, data):
        self.store[self.path] = data

    def collection(self, name):
        return FakeCollection(self.store, f"{self.path}/{name}")


class FakeCollection:
    def __init__(self, store, path):
        self.store, self.path = store, path

    def document(self, doc_id):
        return FakeDoc(self.store, f"{self.path}/{doc_id}")


class FakeClient:
    def __init__(self):
        self.store = {}

    def collection(self, name):
        return FakeCollection(self.store, name)


def test_upload_game_structure_with_fake_client():
    client = FakeClient()
    record = GameRecord("game_001", "t")
    record.add_shot({"shot_number": 1})
    record.add_foul({"shot_number": 1, "rule_id": "R002"})
    ok, _ = FirestoreManager(client=client).upload_game(record)
    assert ok
    assert set(client.store) == {"games/game_001", "games/game_001/shots/shot_001", "games/game_001/fouls/foul_001"}
