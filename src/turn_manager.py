"""
FairStrike - turn_manager.py
Dedicated deterministic turn and scoreboard manager for two-player carrom matches.

Key Engineering Principles:
1. Turn identification is strictly derived from match state machine and explicit turn management.
2. A static carrom-board image alone cannot identify player identity.
3. Every shot is explicitly attributed to the active player.
4. Turn transitions obey official tournament carrom rules:
   - Foul detected -> Turn forfeited, switches to opponent.
   - Valid shot with own coin / queen pocketed -> Player retains turn.
   - Valid shot with no pocketed coin -> Turn passes to opponent.
   - Umpire manual confirmation allows human referee override.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class TurnRecord:
    """Audit record for a single turn in a carrom match."""

    turn_number: int
    shot_number: int
    player_id: str
    player_name: str
    turn_start_time: str = ""
    turn_end_time: str = ""
    shot_status: str = "pending"          # "pending", "in_progress", "completed"
    foul_status: bool = False
    foul_reason: str = ""
    pocketed_coins: List[str] = field(default_factory=list)  # ["white", "black", "queen"]
    score_delta: int = 0
    retained_turn: bool = False
    next_player_id: str = ""
    next_player_name: str = ""
    umpire_confirmed: bool = False
    umpire_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TurnRecord":
        return cls(
            turn_number=data.get("turn_number", 1),
            shot_number=data.get("shot_number", 1),
            player_id=data.get("player_id", ""),
            player_name=data.get("player_name", "Player"),
            turn_start_time=data.get("turn_start_time", ""),
            turn_end_time=data.get("turn_end_time", ""),
            shot_status=data.get("shot_status", "completed"),
            foul_status=data.get("foul_status", False),
            foul_reason=data.get("foul_reason", ""),
            pocketed_coins=list(data.get("pocketed_coins", [])),
            score_delta=data.get("score_delta", 0),
            retained_turn=data.get("retained_turn", False),
            next_player_id=data.get("next_player_id", ""),
            next_player_name=data.get("next_player_name", ""),
            umpire_confirmed=data.get("umpire_confirmed", False),
            umpire_notes=data.get("umpire_notes", ""),
        )


class TurnManager:
    """
    State machine that orchestrates turn lifecycles, active player switching,
    scoreboard tallies, and referee audit histories.
    """

    def __init__(
        self,
        player1_id: str = "PL-001",
        player1_name: str = "Player 1",
        player2_id: str = "PL-002",
        player2_name: str = "Player 2",
        starting_player: str = "player1",
        player1_color: str = "white",
        player2_color: str = "black",
        require_queen_cover: bool = False,
    ) -> None:
        self.player1_id = player1_id
        self.player1_name = player1_name or "Player 1"
        self.player1_color = (player1_color or "white").lower()
        self.player2_id = player2_id
        self.player2_name = player2_name or "Player 2"
        self.player2_color = (player2_color or "black").lower()
        self.scoring_policy: str = "custom_prototype"

        self.current_turn = starting_player if starting_player in ("player1", "player2") else "player1"
        self.turn_number: int = 1
        self.shot_number: int = 0
        self.turn_start_time: str = _now_iso()

        self.score_player1: int = 0
        self.score_player2: int = 0
        self.shots_player1: int = 0
        self.shots_player2: int = 0
        self.fouls_player1: int = 0
        self.fouls_player2: int = 0

        self.turn_history: List[TurnRecord] = []
        self.active_shot_in_progress: bool = False

        # Persistent Queen state across shots (Custom Prototype Queen cover rule)
        self.queen_status: str = "on_board"      # "on_board", "pending_cover", "covered"
        self.queen_claimer: Optional[str] = None # "player1" or "player2"
        self.require_queen_cover: bool = bool(require_queen_cover)

    @property
    def current_player_id(self) -> str:
        return self.player1_id if self.current_turn == "player1" else self.player2_id

    @property
    def current_player_name(self) -> str:
        return self.player1_name if self.current_turn == "player1" else self.player2_name

    @property
    def opponent_player_id(self) -> str:
        return self.player2_id if self.current_turn == "player1" else self.player1_id

    @property
    def opponent_player_name(self) -> str:
        return self.player2_name if self.current_turn == "player1" else self.player1_name

    def start_shot(self) -> int:
        """Mark shot in progress and return the new shot number."""
        self.shot_number += 1
        self.active_shot_in_progress = True
        if self.current_turn == "player1":
            self.shots_player1 += 1
        else:
            self.shots_player2 += 1
        return self.shot_number

    def record_shot_outcome(
        self,
        shot_number: int,
        is_foul: bool,
        foul_reason: str = "",
        pocketed_coins: Optional[List[str]] = None,
        is_needs_review: bool = False,
        umpire_override_retain: Optional[bool] = None,
        umpire_notes: str = "",
    ) -> TurnRecord:
        """
        Evaluate turn progression based on carrom umpiring rules:
        - Foul detected -> -1 penalty point, turn switches to opponent.
        - Needs Review -> 0 penalty, turn switches unless overridden, requires umpire inspection.
        - Valid shot + own coin / queen pocketed -> Point awarded, turn retained.
        - Valid shot + opponent coin pocketed -> Opponent gets point, turn passes to opponent.
        - Valid shot + no coin pocketed -> Turn passes to opponent.
        - Umpire override explicitly takes precedence.
        """
        pocketed = pocketed_coins or []
        turn_end = _now_iso()

        # Synchronize shot counts if start_shot() was not called prior to record_shot_outcome
        if not self.active_shot_in_progress:
            self.shot_number = max(self.shot_number, shot_number)
            if self.current_turn == "player1":
                self.shots_player1 += 1
            else:
                self.shots_player2 += 1
        else:
            self.shot_number = max(self.shot_number, shot_number)

        score_gain = 0
        own_pocketed = False

        if is_foul:
            if self.current_turn == "player1":
                self.fouls_player1 += 1
                self.score_player1 = max(0, self.score_player1 - 1)
            else:
                self.fouls_player2 += 1
                self.score_player2 = max(0, self.score_player2 - 1)
            score_gain = -1
            retained = False
            if self.require_queen_cover and self.queen_status == "pending_cover" and self.queen_claimer == self.current_turn:
                self.queen_status = "on_board"
                self.queen_claimer = None
        elif is_needs_review:
            # Uncertain / insufficient evidence: no foul penalty, no foul count increment
            score_gain = 0
            retained = False
        else:
            # Evaluate persistent queen cover across shots if strict mode enabled
            if self.require_queen_cover and self.queen_status == "pending_cover" and self.queen_claimer == self.current_turn:
                active_color = self.player1_color if self.current_turn == "player1" else self.player2_color
                own_covered = any(str(c).lower().replace("coin_", "") == active_color for c in pocketed)
                if own_covered:
                    if self.current_turn == "player1":
                        self.score_player1 += 3
                    else:
                        self.score_player2 += 3
                    score_gain += 3
                    self.queen_status = "covered"
                    self.queen_claimer = None
                else:
                    self.queen_status = "on_board"
                    self.queen_claimer = None

            # Custom Prototype Scoring Policy:
            # - Own-colour coin pocketed: Shooter +1 and retains turn
            # - Opponent-colour coin pocketed: NO score transfer (0 pts), does NOT retain turn
            # - Queen covered: Shooter +3 (+1 per own coin); uncovered queen returns to board (0 pts)
            active_color = self.player1_color if self.current_turn == "player1" else self.player2_color
            opponent_color = self.player2_color if self.current_turn == "player1" else self.player1_color
            for coin in pocketed:
                c_clean = str(coin).lower().replace("coin_", "")
                if c_clean == "queen":
                    if self.require_queen_cover:
                        covered_same_shot = any(
                            str(c).lower().replace("coin_", "") == active_color
                            for c in pocketed if str(c).lower().replace("coin_", "") != "queen"
                        )
                        if covered_same_shot:
                            if self.current_turn == "player1":
                                self.score_player1 += 3
                            else:
                                self.score_player2 += 3
                            score_gain += 3
                            self.queen_status = "covered"
                            self.queen_claimer = None
                            own_pocketed = True
                        else:
                            self.queen_status = "pending_cover"
                            self.queen_claimer = self.current_turn
                            own_pocketed = True
                    else:
                        if self.current_turn == "player1":
                            self.score_player1 += 3
                        else:
                            self.score_player2 += 3
                        score_gain += 3
                        own_pocketed = True
                elif c_clean == active_color:
                    if self.current_turn == "player1":
                        self.score_player1 += 1
                    else:
                        self.score_player2 += 1
                    score_gain += 1
                    own_pocketed = True
                elif c_clean == opponent_color:
                    # Opponent-colour coin pocketed -> NO score transfer, NO subtraction
                    pass
                else:
                    # Generic / unattributed coin fallback -> shooter +1
                    if self.current_turn == "player1":
                        self.score_player1 += 1
                    else:
                        self.score_player2 += 1
                    score_gain += 1
                    own_pocketed = True

            # Determine if active player retains turn
            retained = own_pocketed

        # Umpire override explicitly takes precedence over rules and fouls
        if umpire_override_retain is not None:
            retained = umpire_override_retain

        record = TurnRecord(
            turn_number=self.turn_number,
            shot_number=shot_number,
            player_id=self.current_player_id,
            player_name=self.current_player_name,
            turn_start_time=self.turn_start_time,
            turn_end_time=turn_end,
            shot_status="completed",
            foul_status=is_foul,
            foul_reason=foul_reason,
            pocketed_coins=pocketed,
            score_delta=score_gain,
            retained_turn=retained,
            next_player_id=self.current_player_id if retained else self.opponent_player_id,
            next_player_name=self.current_player_name if retained else self.opponent_player_name,
            umpire_confirmed=bool(umpire_notes or umpire_override_retain is not None),
            umpire_notes=umpire_notes,
        )
        self.turn_history.append(record)
        self.active_shot_in_progress = False

        # Transition turn state
        if not retained:
            self.switch_turn()
        else:
            self.turn_number += 1
            self.turn_start_time = _now_iso()

        return record

    def switch_turn(self) -> None:
        """Manually or rule-driven turn handoff to the other player."""
        self.current_turn = "player2" if self.current_turn == "player1" else "player1"
        self.turn_number += 1
        self.turn_start_time = _now_iso()
        self.active_shot_in_progress = False

    def add_score(self, player: str, points: int) -> None:
        """Manual referee point adjustments (+1 white/black, +3 queen, -1 penalty)."""
        if player == "player1":
            self.score_player1 = max(0, self.score_player1 + points)
        elif player == "player2":
            self.score_player2 = max(0, self.score_player2 + points)

    def get_scoreboard_data(self) -> Dict[str, Any]:
        """Provides structured scoreboard data for real-time UI rendering."""
        return {
            "player1": {
                "id": self.player1_id,
                "name": self.player1_name,
                "color": self.player1_color,
                "score": self.score_player1,
                "shots": self.shots_player1,
                "fouls": self.fouls_player1,
                "is_turn": self.current_turn == "player1",
            },
            "player2": {
                "id": self.player2_id,
                "name": self.player2_name,
                "color": self.player2_color,
                "score": self.score_player2,
                "shots": self.shots_player2,
                "fouls": self.fouls_player2,
                "is_turn": self.current_turn == "player2",
            },
            "turn_number": self.turn_number,
            "shot_number": self.shot_number,
            "active_turn": self.current_turn,
            "current_player_name": self.current_player_name,
            "queen_status": self.queen_status,
            "queen_claimer": self.queen_claimer,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "player1_id": self.player1_id,
            "player1_name": self.player1_name,
            "player1_color": self.player1_color,
            "player2_id": self.player2_id,
            "player2_name": self.player2_name,
            "player2_color": self.player2_color,
            "current_turn": self.current_turn,
            "turn_number": self.turn_number,
            "shot_number": self.shot_number,
            "score_player1": self.score_player1,
            "score_player2": self.score_player2,
            "shots_player1": self.shots_player1,
            "shots_player2": self.shots_player2,
            "fouls_player1": self.fouls_player1,
            "fouls_player2": self.fouls_player2,
            "queen_status": self.queen_status,
            "queen_claimer": self.queen_claimer,
            "require_queen_cover": self.require_queen_cover,
            "turn_history": [t.to_dict() for t in self.turn_history],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TurnManager":
        tm = cls(
            player1_id=data.get("player1_id", "PL-001"),
            player1_name=data.get("player1_name", "Player 1"),
            player2_id=data.get("player2_id", "PL-002"),
            player2_name=data.get("player2_name", "Player 2"),
            starting_player=data.get("current_turn", "player1"),
            player1_color=data.get("player1_color", "white"),
            player2_color=data.get("player2_color", "black"),
        )
        tm.turn_number = data.get("turn_number", 1)
        tm.shot_number = data.get("shot_number", 0)
        tm.score_player1 = data.get("score_player1", 0)
        tm.score_player2 = data.get("score_player2", 0)
        tm.shots_player1 = data.get("shots_player1", 0)
        tm.shots_player2 = data.get("shots_player2", 0)
        tm.fouls_player1 = data.get("fouls_player1", 0)
        tm.fouls_player2 = data.get("fouls_player2", 0)
        tm.queen_status = data.get("queen_status", "on_board")
        tm.queen_claimer = data.get("queen_claimer", None)
        tm.require_queen_cover = data.get("require_queen_cover", False)
        tm.turn_history = [TurnRecord.from_dict(t) for t in data.get("turn_history", [])]
        return tm

    @classmethod
    def from_game(cls, game: Any, require_queen_cover: Optional[bool] = None) -> "TurnManager":
        """Hydrate an authoritative TurnManager synchronized with an existing GameRecord."""
        cov = (
            getattr(game, "require_queen_cover", True)
            if require_queen_cover is None
            else bool(require_queen_cover)
        )
        tm = cls(
            player1_id=getattr(game, "player1_id", "PL-001") or "PL-001",
            player1_name=getattr(game, "player1_name", "Player 1") or "Player 1",
            player2_id=getattr(game, "player2_id", "PL-002") or "PL-002",
            player2_name=getattr(game, "player2_name", "Player 2") or "Player 2",
            starting_player=getattr(game, "current_turn", "player1"),
            player1_color=getattr(game, "player1_color", "black"),
            player2_color=getattr(game, "player2_color", "white"),
            require_queen_cover=cov,
        )
        tm.score_player1 = int(getattr(game, "score_player1", 0) or 0)
        tm.score_player2 = int(getattr(game, "score_player2", 0) or 0)
        shots = getattr(game, "shots", []) or []
        fouls = getattr(game, "fouls", []) or []
        tm.shot_number = max([int(s.get("shot_number", 0) or 0) for s in shots], default=0) or len(shots)
        tm.shots_player1 = sum(
            1 for s in shots if s.get("player") in ("player1", tm.player1_name) or s.get("player_id") == tm.player1_id
        )
        tm.shots_player2 = sum(
            1 for s in shots if s.get("player") in ("player2", tm.player2_name) or s.get("player_id") == tm.player2_id
        )
        tm.fouls_player1 = sum(
            1 for f in fouls if f.get("player") in ("player1", tm.player1_name) or f.get("player_id") == tm.player1_id
        )
        tm.fouls_player2 = sum(
            1 for f in fouls if f.get("player") in ("player2", tm.player2_name) or f.get("player_id") == tm.player2_id
        )
        tm.queen_status = getattr(game, "queen_status", "on_board") or "on_board"
        tm.queen_claimer = getattr(game, "queen_claimer", None)
        th = getattr(game, "turn_history", []) or []
        tm.turn_history = [TurnRecord.from_dict(t) for t in th]
        tm.turn_number = (int(th[-1].get("turn_number", len(th))) + 1) if th else 1
        return tm
