"""
FairStrike - config.py
Project ki saari basic settings ek jagah.

Is file ka kaam:
- Project ke folder paths dena
- .env se settings padhna (camera, Firebase)
- Game folder / file paths dena

Ye file Firebase se connect NAHI karti aur camera NAHI kholti.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------------------------
# __file__ = ye file (src/config.py). parents[1] = ek level upar = project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
GAMES_DIR = DATA_DIR / "games"
TESTS_DIR = PROJECT_ROOT / "tests"
DOCS_DIR = PROJECT_ROOT / "docs"

ENV_FILE = PROJECT_ROOT / ".env"

# ---------------------------------------------------------------------------
# 2. .env LOAD KARNA
# ---------------------------------------------------------------------------
# Agar .env file hai to uski values environment me aa jayengi.
# Agar nahi hai to kuch nahi hoga (error nahi aayega).
load_dotenv(ENV_FILE)


def _read_int(name: str, default: int) -> int:
    """Environment variable ko number me badalta hai. Galat ho to default deta hai."""
    raw = os.getenv(name, "").strip()
    if raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def _read_text(name: str, default: str = "") -> str:
    """Environment variable ko text me padhta hai (extra space hata deta hai)."""
    return os.getenv(name, default).strip()


# ---------------------------------------------------------------------------
# 3. CAMERA SETTINGS
# ---------------------------------------------------------------------------
# Laptop webcam usually 0 hoti hai. Phone camera (DroidCam) 1 ya 2 ho sakti hai.
CAMERA_INDEX = _read_int("CAMERA_INDEX", 0)

# ---------------------------------------------------------------------------
# 4. FIREBASE / FIRESTORE SETTINGS
# ---------------------------------------------------------------------------
# Sirf PATH aur ID yahan aate hain. Asli private key file code me kabhi nahi.
_credentials_text = _read_text("FIREBASE_CREDENTIALS_PATH")
FIREBASE_CREDENTIALS_PATH = Path(_credentials_text) if _credentials_text else None
FIREBASE_PROJECT_ID = _read_text("FIREBASE_PROJECT_ID")
FIRESTORE_COLLECTION = _read_text("FIRESTORE_COLLECTION", "games") or "games"

# ---------------------------------------------------------------------------
# 5. GAME DATA FILE NAMES
# ---------------------------------------------------------------------------
GAME_ID_PREFIX = "game_"
BOARD_FRAME_FILENAME = "board_frame.jpg"
BOARD_CALIBRATED_FILENAME = "board_calibrated.jpg"
GAME_JSON_FILENAME = "game.json"
EVIDENCE_DIRNAME = "evidence"


# ---------------------------------------------------------------------------
# 6. HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def get_game_dir(game_id: str) -> Path:
    """Kisi game ka folder: data/games/<game_id>"""
    return GAMES_DIR / game_id


def get_board_frame_path(game_id: str) -> Path:
    return get_game_dir(game_id) / BOARD_FRAME_FILENAME


def get_board_calibrated_path(game_id: str) -> Path:
    return get_game_dir(game_id) / BOARD_CALIBRATED_FILENAME


def get_game_json_path(game_id: str) -> Path:
    return get_game_dir(game_id) / GAME_JSON_FILENAME


def get_evidence_dir(game_id: str) -> Path:
    return get_game_dir(game_id) / EVIDENCE_DIRNAME


def is_firebase_configured() -> bool:
    """True tab hoga jab project ID aur credentials path dono .env me diye ho."""
    return bool(FIREBASE_PROJECT_ID) and FIREBASE_CREDENTIALS_PATH is not None


def firebase_credentials_exist() -> bool:
    """True tab hoga jab credentials file sach me us path par maujood ho."""
    return FIREBASE_CREDENTIALS_PATH is not None and FIREBASE_CREDENTIALS_PATH.is_file()


# ---------------------------------------------------------------------------
# 7. QUICK CHECK (sirf `python -m src.config` chalane par)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("FairStrike config check")
    print("-" * 40)
    print("PROJECT_ROOT          :", PROJECT_ROOT)
    print("DATA_DIR              :", DATA_DIR)
    print("GAMES_DIR             :", GAMES_DIR)
    print("GAMES_DIR exists      :", GAMES_DIR.is_dir())
    print(".env file found       :", ENV_FILE.is_file())
    print("CAMERA_INDEX          :", CAMERA_INDEX)
    print("FIRESTORE_COLLECTION  :", FIRESTORE_COLLECTION)
    print("Firebase configured   :", is_firebase_configured())
    print("Credentials file found:", firebase_credentials_exist())
    print("Sample evidence path  :", get_evidence_dir("game_001"))