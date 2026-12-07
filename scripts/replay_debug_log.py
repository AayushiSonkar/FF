"""
scripts/replay_debug_log.py

Phase 1 diagnostic video/frame replay tool: runs FairStrikePipeline over a
recorded video (or frame folder) without changing pipeline behaviour, writes
the per-frame JSONL debug log (`frame_debug.jsonl`), and prints key events.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board.board_calibration import BOARD_VIEW_SIZE, compute_calibration
from src.camera.replay_camera import ReplayCamera
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline

DEFAULT_CORNERS = [[0.0, 0.0], [599.0, 0.0], [599.0, 599.0], [0.0, 599.0]]


def _load_corners(corners_path: Optional[Path]) -> List[List[float]]:
    if corners_path is None:
        return DEFAULT_CORNERS
    data = json.loads(Path(corners_path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "corners" in data:
        return data["corners"]
    return list(data)


def replay_video_to_jsonl(
    source: Path,
    *,
    jsonl_out: Optional[Path] = None,
    games_dir: Optional[Path] = None,
    corners_path: Optional[Path] = None,
    already_warped: bool = True,
    p1_name: str = "Player 1",
    p1_color: str = "black",
    p2_name: str = "Player 2",
    p2_color: str = "white",
    starting_player: str = "player1",
) -> Dict[str, Any]:
    target_dir = Path(games_dir) if games_dir is not None else Path(tempfile.mkdtemp(prefix="fairstrike_dbg_"))
    target_dir.mkdir(parents=True, exist_ok=True)

    cam = ReplayCamera(Path(source))
    if not cam.start():
        raise RuntimeError(f"Unable to open replay source '{source}': {cam.last_error}")

    frames = []
    try:
        while True:
            batch = cam.read_pending_frames(max_batch=32)
            if not batch:
                break
            frames.extend(batch)
    finally:
        cam.release()

    game = create_game(
        target_dir,
        player1_id="player_1",
        player1_name=p1_name,
        player1_color=p1_color,
        player2_id="player_2",
        player2_name=p2_name,
        player2_color=p2_color,
        starting_player=starting_player,
    )
    calibration = compute_calibration(_load_corners(corners_path), BOARD_VIEW_SIZE)
    pipe = FairStrikePipeline(
        calibration,
        game,
        games_dir=target_dir,
        debug_log_path=jsonl_out,
    )

    for frame in frames:
        if already_warped:
            pipe.process_board_view(frame)
        else:
            pipe.process_frame(frame)

    log_path = pipe.debug_log_path
    rows: List[Dict[str, Any]] = []
    if log_path.exists():
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    return {
        "game_id": game.game_id,
        "jsonl_path": str(log_path),
        "shot_jsonl_path": str(pipe.debug_logger.shot_log_path),
        "total_frames": len(rows),
        "shots_recorded": len(game.shots),
        "score_player1": game.score_player1,
        "score_player2": game.score_player2,
        "current_turn": game.current_turn,
        "rows": rows,
        "shots": list(game.shots),
    }


def _print_summary(report: Dict[str, Any]) -> None:
    rows = report["rows"]
    striker_missing = sum(1 for r in rows if not r["striker_detected"])
    invalid_board = sum(1 for r in rows if not r["board_valid"])
    shot_events = [r for r in rows if r.get("verdict") is not None]
    print(
        f"Debug Replay Summary | game={report['game_id']} | frames={report['total_frames']} | "
        f"invalid_board_frames={invalid_board} | striker_missing_frames={striker_missing} | "
        f"shots_recorded={report['shots_recorded']} | score={report['score_player1']}-{report['score_player2']} | "
        f"turn={report['current_turn']}"
    )
    print(f"JSONL log: {report['jsonl_path']}")
    print(f"Shot JSONL log: {report.get('shot_jsonl_path')}")
    for ev in shot_events:
        print(
            f"  frame={ev['frame_number']} shot#{ev.get('shot_number')} fsm={ev['fsm_state']} "
            f"striker={ev['striker_detected']}@{ev['striker_position']} coins={ev['coin_count_by_color']} "
            f"verdict={ev['verdict']} owner={ev.get('shot_owner')} turn={ev['active_turn']} score={ev['score']}"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FairStrike Phase 1 per-frame JSONL debug replay script")
    parser.add_argument("--source", required=True, type=Path, help="Recorded video file or directory of frames")
    parser.add_argument("--jsonl-out", type=Path, default=None, help="Output .jsonl path")
    parser.add_argument("--games-dir", type=Path, default=None, help="Match storage directory (default temp)")
    parser.add_argument("--corners", type=Path, default=None, help="Optional board_corners.json")
    parser.add_argument("--unwarped", action="store_true", help="Warp raw camera frames using corners")
    parser.add_argument("--p1-name", default="Player 1")
    parser.add_argument("--p1-color", default="black")
    parser.add_argument("--p2-name", default="Player 2")
    parser.add_argument("--p2-color", default="white")
    parser.add_argument("--starting-player", default="player1", choices=("player1", "player2"))
    args = parser.parse_args(argv)

    rep = replay_video_to_jsonl(
        args.source,
        jsonl_out=args.jsonl_out,
        games_dir=args.games_dir,
        corners_path=args.corners,
        already_warped=not args.unwarped,
        p1_name=args.p1_name,
        p1_color=args.p1_color,
        p2_name=args.p2_name,
        p2_color=args.p2_color,
        starting_player=args.starting_player,
    )
    _print_summary(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
