"""
FairStrike - game_manager.py
Give every game a unique game_id (game_001, game_002, ...) and save/load game.json.
Previous game data is never overwritten.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from src import config

STATUS_ACTIVE = "active"
STATUS_FINISHED = "finished"
TESTING_ENVIRONMENT = "simulated/digital carrom-board environment"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class GameRecord:
    """Complete record of one game (saved as JSON)."""

    game_id: str
    created_at: str
    status: str = STATUS_ACTIVE
    testing_environment: str = TESTING_ENVIRONMENT
    shots: List[Dict] = field(default_factory=list)
    fouls: List[Dict] = field(default_factory=list)

    def add_shot(self, shot: Dict) -> None:
        self.shots.append(shot)

    def add_foul(self, foul: Dict) -> None:
        self.fouls.append(foul)

    def finish(self) -> None:
        self.status = STATUS_FINISHED

    def to_dict(self) -> Dict:
        return {
            "game_id": self.game_id,
            "created_at": self.created_at,
            "status": self.status,
            "testing_environment": self.testing_environment,
            "total_shots": len(self.shots),
            "total_fouls": len(self.fouls),
            "shots": self.shots,
            "fouls": self.fouls,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "GameRecord":
        return cls(
            game_id=data["game_id"],
            created_at=data.get("created_at", ""),
            status=data.get("status", STATUS_ACTIVE),
            testing_environment=data.get("testing_environment", TESTING_ENVIRONMENT),
            shots=list(data.get("shots", [])),
            fouls=list(data.get("fouls", [])),
        )


def _base(games_dir: Optional[Path]) -> Path:
    return games_dir or config.GAMES_DIR


def list_game_ids(games_dir: Optional[Path] = None) -> List[str]:
    base = _base(games_dir)
    if not base.is_dir():
        return []
    pattern = re.compile(rf"^{re.escape(config.GAME_ID_PREFIX)}(\d+)$")
    found = [p.name for p in base.iterdir() if p.is_dir() and pattern.match(p.name)]
    return sorted(found, key=lambda name: int(pattern.match(name).group(1)))


def next_game_id(games_dir: Optional[Path] = None) -> str:
    ids = list_game_ids(games_dir)
    last = int(ids[-1][len(config.GAME_ID_PREFIX):]) if ids else 0
    return f"{config.GAME_ID_PREFIX}{last + 1:03d}"


def save_game(record: GameRecord, games_dir: Optional[Path] = None) -> Path:
    path = _base(games_dir) / record.game_id / config.GAME_JSON_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    return path


def load_game(game_id: str, games_dir: Optional[Path] = None) -> Optional[GameRecord]:
    path = _base(games_dir) / game_id / config.GAME_JSON_FILENAME
    if not path.is_file():
        return None
    try:
        return GameRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError):
        return None


def create_game(games_dir: Optional[Path] = None) -> GameRecord:
    """Create a new unique game (folder + evidence folder + game.json). Nothing existing is overwritten."""
    base = _base(games_dir)
    game_id = next_game_id(base)
    game_dir = base / game_id
    game_dir.mkdir(parents=True, exist_ok=False)  # raises if it already exists: never overwrite
    (game_dir / config.EVIDENCE_DIRNAME).mkdir()
    record = GameRecord(game_id=game_id, created_at=utc_now_iso())
    save_game(record, base)
    return record
