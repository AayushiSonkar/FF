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
from typing import Any, Dict, List, Optional, Tuple

from src import config

STATUS_ACTIVE = "active"
STATUS_FINISHED = "finished"
STATUS_COMPLETED = "completed"
STATUS_CREATED = "created"
STATUS_INCOMPLETE = "incomplete"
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
    # --- Player & Match Management fields (added for complete feature set) ---
    player1_id: str = ""
    player1_name: str = "Player 1"
    player1_color: str = "black"    # "black" or "white"
    player2_id: str = ""
    player2_name: str = "Player 2"
    player2_color: str = "white"    # "white" or "black"
    score_player1: int = 0
    score_player2: int = 0
    current_turn: str = "player1"   # "player1" or "player2"
    winner_id: str = ""
    winner_name: str = ""
    finished_at: str = ""
    match_duration_seconds: int = 0
    turn_history: List[Dict] = field(default_factory=list)
    scoring_policy: str = "custom_prototype"
    queen_status: str = "on_board"
    queen_claimer: Optional[str] = None
    require_queen_cover: bool = True

    def add_shot(self, shot: Dict) -> None:
        if self.is_completed:
            return  # Closed match cannot record new shots
        shot_id = shot.get("shot_id") or (f"shot_{shot.get('shot_number', 0):03d}" if shot.get("shot_number") else "")
        if shot_id:
            for i, existing in enumerate(self.shots):
                if existing.get("shot_id") == shot_id or (
                    shot.get("shot_number") and existing.get("shot_number") == shot.get("shot_number")
                ):
                    self.shots[i] = shot  # Update in place without duplicate records
                    return
        self.shots.append(shot)

    def add_foul(self, foul: Dict) -> None:
        if self.is_completed:
            return  # Closed match cannot record new fouls
        foul_key = (foul.get("shot_number"), foul.get("rule_id"), foul.get("player"))
        if any(foul_key):
            for i, existing in enumerate(self.fouls):
                if (existing.get("shot_number"), existing.get("rule_id"), existing.get("player")) == foul_key:
                    self.fouls[i] = foul  # Update in place without duplicate records
                    return
        self.fouls.append(foul)

    def finish(self, status: str = STATUS_FINISHED) -> None:
        self.status = status
        self.finished_at = utc_now_iso()

    def finish_with_winner(self, winner_id: str, winner_name: str, status: str = STATUS_FINISHED) -> None:
        self.finish(status)
        self.winner_id = winner_id
        self.winner_name = winner_name

    @property
    def is_completed(self) -> bool:
        return self.status in (STATUS_COMPLETED, STATUS_FINISHED, "completed", "finished", "incomplete", "needs_review", "abandoned")

    def add_score(self, player: str, points: int = 1) -> None:
        """Add points to player1 or player2 score. player must be 'player1' or 'player2'."""
        if player == "player1":
            self.score_player1 += points
        elif player == "player2":
            self.score_player2 += points

    def switch_turn(self) -> None:
        self.current_turn = "player2" if self.current_turn == "player1" else "player1"

    @property
    def current_player_name(self) -> str:
        return self.player1_name if self.current_turn == "player1" else self.player2_name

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
            "player1_id": self.player1_id,
            "player1_name": self.player1_name,
            "player1_color": self.player1_color,
            "player2_id": self.player2_id,
            "player2_name": self.player2_name,
            "player2_color": self.player2_color,
            "score_player1": self.score_player1,
            "score_player2": self.score_player2,
            "current_turn": self.current_turn,
            "winner_id": self.winner_id,
            "winner_name": self.winner_name,
            "finished_at": self.finished_at,
            "match_duration_seconds": self.match_duration_seconds,
            "turn_history": self.turn_history,
            "scoring_policy": self.scoring_policy,
            "queen_status": self.queen_status,
            "queen_claimer": self.queen_claimer,
            "require_queen_cover": self.require_queen_cover,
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
            player1_id=data.get("player1_id", ""),
            player1_name=data.get("player1_name", "Player 1"),
            player1_color=data.get("player1_color", "black"),
            player2_id=data.get("player2_id", ""),
            player2_name=data.get("player2_name", "Player 2"),
            player2_color=data.get("player2_color", "white"),
            score_player1=data.get("score_player1", 0),
            score_player2=data.get("score_player2", 0),
            current_turn=data.get("current_turn", "player1"),
            winner_id=data.get("winner_id", ""),
            winner_name=data.get("winner_name", ""),
            finished_at=data.get("finished_at", ""),
            match_duration_seconds=data.get("match_duration_seconds", 0),
            turn_history=list(data.get("turn_history", [])),
            scoring_policy=data.get("scoring_policy", "custom_prototype"),
            queen_status=data.get("queen_status", "on_board"),
            queen_claimer=data.get("queen_claimer", None),
            require_queen_cover=data.get("require_queen_cover", True),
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


def create_game(
    games_dir: Optional[Path] = None,
    player1_id: str = "",
    player1_name: str = "Player 1",
    player2_id: str = "",
    player2_name: str = "Player 2",
    player1_color: str = "black",
    player2_color: str = "white",
    starting_player: str = "player1",
) -> GameRecord:
    """Create a new unique game (folder + evidence folder + game.json). Nothing existing is overwritten."""
    base = _base(games_dir)
    game_id = next_game_id(base)
    game_dir = base / game_id
    game_dir.mkdir(parents=True, exist_ok=False)  # raises if it already exists: never overwrite
    (game_dir / config.EVIDENCE_DIRNAME).mkdir()
    record = GameRecord(
        game_id=game_id,
        created_at=utc_now_iso(),
        player1_id=player1_id,
        player1_name=player1_name or "Player 1",
        player1_color=player1_color or "black",
        player2_id=player2_id,
        player2_name=player2_name or "Player 2",
        player2_color=player2_color or "white",
        current_turn=starting_player if starting_player in ("player1", "player2") else "player1",
    )
    save_game(record, base)
    return record


def finalize_and_close_match(
    game: GameRecord,
    games_dir: Optional[Path] = None,
    firestore: Optional[Any] = None,
) -> Tuple[bool, str]:
    """
    Unified match finalization helper:
    1. If 0 recorded shots -> marks as STATUS_INCOMPLETE without updating player statistics.
    2. If >= 1 shot:
       - Determines winner or draw based on score_player1 vs score_player2.
       - Marks match status as STATUS_FINISHED (or STATUS_COMPLETED).
       - Updates lifetime player statistics (matches_played, matches_won, total_shots, total_fouls, total_points).
       - Saves match to disk and Firestore.
    Returns (success: bool, summary_message: str).
    """
    from src.player_manager import record_match_result

    if len(game.shots) == 0:
        game.status = STATUS_INCOMPLETE
        game.winner_id = ""
        game.winner_name = "Match Incomplete (No Shots)"
        game.finished_at = utc_now_iso()
        save_game(game, games_dir)
        if firestore is not None and getattr(firestore, "is_connected", False):
            try:
                firestore.upload_game(game, sync_top_level=True)
            except Exception:
                pass
        return True, "Match ended with 0 recorded shots. Marked as incomplete. Player statistics were not modified."

    winner_id, winner_name = determine_winner(game)
    if winner_id == game.player1_id:
        p1_won, p2_won = True, False
    elif winner_id == game.player2_id:
        p1_won, p2_won = False, True
    else:
        p1_won, p2_won = False, False

    game.finish_with_winner(winner_id, winner_name, status=STATUS_FINISHED)

    p1_shots = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name) or s.get("player_id") == game.player1_id)
    p2_shots = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name) or s.get("player_id") == game.player2_id)
    p1_fouls = sum(1 for f in game.fouls if f.get("player") in ("player1", game.player1_name) or f.get("player_id") == game.player1_id)
    p2_fouls = sum(1 for f in game.fouls if f.get("player") in ("player2", game.player2_name) or f.get("player_id") == game.player2_id)

    if game.player1_id:
        record_match_result(
            game.player1_id, game.game_id, won=p1_won,
            shots=p1_shots, fouls=p1_fouls, points=game.score_player1
        )
    if game.player2_id:
        record_match_result(
            game.player2_id, game.game_id, won=p2_won,
            shots=p2_shots, fouls=p2_fouls, points=game.score_player2
        )

    save_game(game, games_dir)
    if firestore is not None and getattr(firestore, "is_connected", False):
        try:
            firestore.upload_game(game, sync_top_level=True)
        except Exception:
            pass

    result_text = f"Winner: {winner_name}" if winner_id != "tie" else "Draw / Tie"
    return True, f"Match finalized successfully! {result_text} (Final Score: {game.score_player1} - {game.score_player2})"


def determine_winner(game: GameRecord) -> Tuple[str, str]:
    """Pure function: returns (winner_id, winner_name) based on score comparison."""
    if game.score_player1 > game.score_player2:
        return game.player1_id, game.player1_name
    elif game.score_player2 > game.score_player1:
        return game.player2_id, game.player2_name
    return "tie", "Draw / Tie"


def get_match_summary(game: GameRecord) -> Dict[str, Any]:
    """Extract structured match summary metrics."""
    winner_id, winner_name = determine_winner(game)
    p1_shots = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name) or s.get("player_id") == game.player1_id)
    p2_shots = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name) or s.get("player_id") == game.player2_id)
    p1_fouls = sum(1 for f in game.fouls if f.get("player") in ("player1", game.player1_name) or f.get("player_id") == game.player1_id)
    p2_fouls = sum(1 for f in game.fouls if f.get("player") in ("player2", game.player2_name) or f.get("player_id") == game.player2_id)
    return {
        "game_id": game.game_id,
        "status": game.status,
        "winner_id": winner_id,
        "winner_name": winner_name,
        "player1_id": game.player1_id,
        "player1_name": game.player1_name,
        "player2_id": game.player2_id,
        "player2_name": game.player2_name,
        "score_player1": game.score_player1,
        "score_player2": game.score_player2,
        "total_shots": len(game.shots),
        "total_fouls": len(game.fouls),
        "player1_shots": p1_shots,
        "player2_shots": p2_shots,
        "player1_fouls": p1_fouls,
        "player2_fouls": p2_fouls,
        "created_at": game.created_at,
        "finished_at": game.finished_at,
        "duration_seconds": game.match_duration_seconds,
    }

