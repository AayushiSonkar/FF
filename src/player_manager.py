"""
FairStrike - player_manager.py
Player registration, login, profiles, and statistics.

Security: Passwords are stored as SHA-256 hashes (stdlib only, no external deps needed).
Data: Stored in data/players/<player_id>/player.json (local-first, persistent).
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src import config

PLAYERS_DIR = config.DATA_DIR / "players"
PLAYER_JSON = "player.json"
GUEST_ID = "guest"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_password(password: str) -> str:
    """SHA-256 hex digest — never store plain-text passwords."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _safe_id(name: str) -> str:
    """Convert a display name or username to a filesystem-safe player ID."""
    lower = name.lower().strip()
    safe = re.sub(r"[^a-z0-9_-]", "_", lower)
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe[:32] or "player"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class PlayerRecord:
    """One player's persistent record."""

    player_id: str
    name: str
    created_at: str
    password_hash: str = ""         # SHA-256 hash (never plain-text)
    username: str = ""
    email: str = ""
    avatar: str = "🎮"              # emoji for profile display
    bio: str = ""
    matches_played: int = 0
    matches_won: int = 0
    total_shots: int = 0
    total_fouls: int = 0
    total_points: int = 0
    match_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.username:
            self.username = self.name.lower().replace(" ", "_")
        if not self.email:
            self.email = f"{self.player_id}@fairstrike.local"

    # ------------------------------------------------------------------ derived
    @property
    def matches_lost(self) -> int:
        return max(0, self.matches_played - self.matches_won)

    @property
    def win_rate(self) -> float:
        return round((self.matches_won / self.matches_played) * 100, 1) if self.matches_played > 0 else 0.0

    @property
    def foul_rate(self) -> float:
        return round((self.total_fouls / self.total_shots) * 100, 1) if self.total_shots > 0 else 0.0

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> Dict[str, Any]:
        return {
            "player_id": self.player_id,
            "name": self.name,
            "created_at": self.created_at,
            "password_hash": self.password_hash,
            "username": self.username,
            "email": self.email,
            "avatar": self.avatar,
            "bio": self.bio,
            "matches_played": self.matches_played,
            "matches_won": self.matches_won,
            "total_shots": self.total_shots,
            "total_fouls": self.total_fouls,
            "total_points": self.total_points,
            "match_ids": self.match_ids,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlayerRecord":
        return cls(
            player_id=data["player_id"],
            name=data["name"],
            created_at=data.get("created_at", ""),
            password_hash=data.get("password_hash", ""),
            username=data.get("username", ""),
            email=data.get("email", ""),
            avatar=data.get("avatar", "🎮"),
            bio=data.get("bio", ""),
            matches_played=data.get("matches_played", 0),
            matches_won=data.get("matches_won", 0),
            total_shots=data.get("total_shots", 0),
            total_fouls=data.get("total_fouls", 0),
            total_points=data.get("total_points", 0),
            match_ids=list(data.get("match_ids", [])),
        )


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _player_path(player_id: str) -> Path:
    return PLAYERS_DIR / player_id / PLAYER_JSON


def list_player_ids() -> List[str]:
    """Return all registered player IDs, sorted alphabetically."""
    if not PLAYERS_DIR.is_dir():
        return []
    return sorted(
        p.name for p in PLAYERS_DIR.iterdir()
        if p.is_dir() and (p / PLAYER_JSON).is_file()
    )


def save_player(record: PlayerRecord) -> Path:
    path = _player_path(record.player_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_player(player_id: str) -> Optional[PlayerRecord]:
    path = _player_path(player_id)
    if not path.is_file():
        return None
    try:
        return PlayerRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError):
        return None


def load_all_players() -> List[PlayerRecord]:
    return [r for pid in list_player_ids() if (r := load_player(pid)) is not None]


# ---------------------------------------------------------------------------
# Registration & Authentication
# ---------------------------------------------------------------------------

class AuthError(ValueError):
    """Raised when registration or login fails."""


def _validate_name(name: str) -> str:
    name = name.strip()
    if len(name) < 2:
        raise AuthError("Player name must be at least 2 characters long.")
    if len(name) > 32:
        raise AuthError("Player name must be 32 characters or fewer.")
    allowed = set(string.ascii_letters + string.digits + " '-_.")
    bad = [c for c in name if c not in allowed]
    if bad:
        raise AuthError(f"Name contains invalid characters: {set(bad)}")
    return name


def _validate_password(password: str) -> None:
    if len(password) < 4:
        raise AuthError("Password must be at least 4 characters.")


def register_player(
    name: str,
    password: str,
    avatar: str = "🎮",
    bio: str = "",
    username: str = "",
    email: str = "",
) -> PlayerRecord:
    """
    Register a new player.
    Raises AuthError if the name is already taken or validation fails.
    Returns the new PlayerRecord.
    """
    name = _validate_name(name)
    _validate_password(password)
    player_id = _safe_id(username or name)

    # Handle duplicate IDs (append suffix number)
    base_id = player_id
    suffix = 1
    while _player_path(player_id).exists():
        existing = load_player(player_id)
        if existing and existing.name.lower() == name.lower():
            raise AuthError(f"A player named '{name}' is already registered. Please log in.")
        suffix += 1
        player_id = f"{base_id}_{suffix}"

    record = PlayerRecord(
        player_id=player_id,
        name=name,
        created_at=_utc_now(),
        password_hash=_hash_password(password),
        username=username or name.lower().replace(" ", "_"),
        email=email or f"{player_id}@fairstrike.local",
        avatar=avatar,
        bio=bio,
    )
    save_player(record)
    return record


def login_player(identifier: str, password: str) -> PlayerRecord:
    """
    Authenticate a player by name, username, or email + password.
    Raises AuthError on failure.
    """
    ident = identifier.strip().lower()
    all_players = load_all_players()
    match = next(
        (
            p for p in all_players
            if p.name.lower() == ident or p.username.lower() == ident or p.email.lower() == ident
        ),
        None,
    )
    if match is None:
        raise AuthError(f"No player named '{identifier}' found. Please register first.")
    if match.password_hash and match.password_hash != _hash_password(password):
        raise AuthError("Incorrect password. Please try again.")
    return match


# ---------------------------------------------------------------------------
# Stats update (called after match completion)
# ---------------------------------------------------------------------------

def record_match_result(
    player_id: str,
    game_id: str,
    won: bool,
    shots: int = 0,
    fouls: int = 0,
    points: int = 0,
) -> None:
    """
    Update a player's lifetime stats after a match ends.
    Safe to call with player_id=GUEST_ID (no-op).
    Prevents updating statistics twice for the same completed match.
    """
    if player_id == GUEST_ID or not player_id:
        return
    record = load_player(player_id)
    if record is None:
        return
    # Guard against updating statistics twice for the same match
    if game_id and game_id in record.match_ids:
        return
    record.matches_played += 1
    if won:
        record.matches_won += 1
    record.total_shots += shots
    record.total_fouls += fouls
    record.total_points += points
    if game_id and game_id not in record.match_ids:
        record.match_ids.append(game_id)
    save_player(record)


# ---------------------------------------------------------------------------
# Dynamic Stats Calculation from Real Match Records
# ---------------------------------------------------------------------------

def calculate_player_stats(player_id: str, games_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Calculate real-time player statistics directly from actual saved match files.
    Ensures numbers are strictly grounded in match records rather than hardcoded.
    Only considers finished matches for played/won/lost/draw counts.
    """
    from src.game_manager import STATUS_FINISHED, list_game_ids, load_game

    player = load_player(player_id)
    if player is None:
        return {}

    all_game_ids = list_game_ids(games_dir)
    matches_involved = []
    total_shots = 0
    total_fouls = 0
    matches_won = 0
    matches_draw = 0
    matches_lost = 0
    total_points = 0
    completed_matches_count = 0

    for gid in all_game_ids:
        rec = load_game(gid, games_dir)
        if rec is None:
            continue
        # Check if player was player 1 or player 2
        is_p1 = (rec.player1_id == player_id) or (rec.player1_name.lower() == player.name.lower())
        is_p2 = (rec.player2_id == player_id) or (rec.player2_name.lower() == player.name.lower())

        if not (is_p1 or is_p2):
            continue

        opponent_name = rec.player2_name if is_p1 else rec.player1_name
        score_for = rec.score_player1 if is_p1 else rec.score_player2
        score_against = rec.score_player2 if is_p1 else rec.score_player1

        # Shots and fouls for this player
        p_role = "player1" if is_p1 else "player2"
        p_shots = sum(1 for s in rec.shots if s.get("player") in (p_role, player.name) or s.get("player_id") == player_id)
        p_fouls = sum(1 for f in rec.fouls if f.get("player") in (p_role, player.name) or f.get("player_id") == player_id)

        is_finished = (rec.status == STATUS_FINISHED or bool(rec.winner_id)) and rec.status not in ("incomplete", "abandoned") and (len(rec.shots) > 0 or bool(rec.winner_id))
        won = False
        is_draw = False

        if is_finished:
            completed_matches_count += 1
            if (rec.winner_id == player_id) or (rec.winner_name and rec.winner_name.lower() == player.name.lower()):
                won = True
                matches_won += 1
            elif rec.winner_id in ("tie", "draw") or rec.winner_name in ("Draw / Tie", "tie", "draw", "Match Tied"):
                is_draw = True
                matches_draw += 1
            else:
                matches_lost += 1

            total_shots += max(p_shots, 0)
            total_fouls += max(p_fouls, 0)
            total_points += max(score_for, 0)

        matches_involved.append({
            "match_id": rec.game_id,
            "created_at": rec.created_at,
            "status": rec.status,
            "opponent": opponent_name,
            "score": f"{score_for} - {score_against}",
            "points": score_for,
            "won": won,
            "is_draw": is_draw,
            "shots": p_shots,
            "fouls": p_fouls,
        })

    win_pct = round((matches_won / completed_matches_count) * 100, 1) if completed_matches_count > 0 else 0.0

    return {
        "player_id": player.player_id,
        "name": player.name,
        "username": player.username,
        "email": player.email,
        "avatar": player.avatar,
        "bio": player.bio,
        "created_at": player.created_at,
        "matches_played": completed_matches_count,
        "matches_won": matches_won,
        "matches_lost": matches_lost,
        "draws": matches_draw,
        "total_shots": total_shots,
        "total_fouls": total_fouls,
        "total_points": total_points,
        "win_percentage": win_pct,
        "recent_matches": list(reversed(matches_involved)),
    }
