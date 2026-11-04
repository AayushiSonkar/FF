"""
FairStrike - tests/test_config.py
TYPE: UNIT TEST (koi camera nahi, koi Firebase nahi, koi internet nahi)

Ye tests check karte hain ki src/config.py ke paths aur Firebase check sahi kaam kar rahe hain.
"""

from src import config


def test_project_root_is_correct():
    # PROJECT_ROOT ek asli folder hona chahiye, aur uske andar src/config.py milni chahiye.
    assert config.PROJECT_ROOT.is_dir()
    assert (config.PROJECT_ROOT / "src" / "config.py").is_file()


def test_games_dir_exists():
    # data/games folder Phase 1 me bana tha, wo maujood hona chahiye.
    assert config.GAMES_DIR.is_dir()
    assert config.GAMES_DIR == config.PROJECT_ROOT / "data" / "games"


def test_get_game_dir():
    game_dir = config.get_game_dir("game_001")
    assert game_dir == config.GAMES_DIR / "game_001"


def test_get_game_json_path():
    json_path = config.get_game_json_path("game_001")
    assert json_path.name == "game.json"
    assert json_path.parent == config.get_game_dir("game_001")


def test_get_evidence_dir():
    evidence_dir = config.get_evidence_dir("game_001")
    assert evidence_dir.name == "evidence"
    assert evidence_dir.parent == config.get_game_dir("game_001")


def test_firebase_not_configured_when_env_is_empty(monkeypatch):
    # Hum jaan-bujhkar Firebase settings khali kar rahe hain (sirf is test ke liye),
    # taaki result tumhari asli .env par depend na kare.
    monkeypatch.setattr(config, "FIREBASE_PROJECT_ID", "")
    monkeypatch.setattr(config, "FIREBASE_CREDENTIALS_PATH", None)

    assert config.is_firebase_configured() is False
    assert config.firebase_credentials_exist() is False