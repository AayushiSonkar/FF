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
from typing import Optional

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
def resolve_credentials_path(path_str: Optional[str] = None) -> Optional[Path]:
    """
    Resolves Firebase credentials path:
    1. If path_str provided (or from env), resolve relative to PROJECT_ROOT if not absolute.
    2. If candidate doesn't exist or not set, check default filenames in PROJECT_ROOT:
       - serviceAccountKey.json
       - firebase-credentials.json
    3. Return Path object or None.
    """
    raw = path_str if path_str is not None else _read_text("FIREBASE_CREDENTIALS_PATH")
    if raw:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        return candidate

    for default_name in ("serviceAccountKey.json", "firebase-credentials.json"):
        auto_candidate = (PROJECT_ROOT / default_name).resolve()
        if auto_candidate.is_file():
            return auto_candidate
    return None


def resolve_project_id(explicit_id: Optional[str] = None, cred_path: Optional[Path] = None) -> str:
    """
    Resolves Firebase Project ID:
    1. Returns explicit_id if provided explicitly.
    2. If credentials file exists on disk, auto-extracts authoritative 'project_id' from it.
    3. If no credentials file on disk, falls back to FIREBASE_PROJECT_ID in .env.
    4. Fallback to empty string.
    """
    if explicit_id is not None and explicit_id.strip():
        return explicit_id.strip()

    # Authoritative: Extract directly from credentials JSON if available
    target = cred_path or resolve_credentials_path()
    if target and target.is_file():
        try:
            import json
            data = json.loads(target.read_text(encoding="utf-8"))
            extracted = str(data.get("project_id", "")).strip()
            if extracted:
                return extracted
        except Exception:
            pass

    # Fallback to .env setting
    return _read_text("FIREBASE_PROJECT_ID")


# Module-level settings with auto-discovery and relative path resolution
FIREBASE_CREDENTIALS_PATH: Optional[Path] = resolve_credentials_path()
FIREBASE_PROJECT_ID: str = resolve_project_id(cred_path=FIREBASE_CREDENTIALS_PATH)
FIRESTORE_COLLECTION: str = _read_text("FIRESTORE_COLLECTION", "games") or "games"


def reload_config() -> None:
    """Reloads .env and refreshes Firebase/camera configuration in-place."""
    global CAMERA_INDEX, FIREBASE_CREDENTIALS_PATH, FIREBASE_PROJECT_ID, FIRESTORE_COLLECTION
    load_dotenv(ENV_FILE, override=True)
    CAMERA_INDEX = _read_int("CAMERA_INDEX", 0)
    FIREBASE_CREDENTIALS_PATH = resolve_credentials_path()
    FIREBASE_PROJECT_ID = resolve_project_id(cred_path=FIREBASE_CREDENTIALS_PATH)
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