"""
scripts/replay.py

Gate 0 offline replay tool: runs FairStrikePipeline on a saved image directory
or video file without requiring a live camera, writes trace JSONs and before/after
frames under `<out-dir>/<match-id>/trace/`, and prints per-shot trace summaries.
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


def run_offline_replay(
    source: Path,
    *,
    out_dir: Optional[Path] = None,
    corners_path: Optional[Path] = None,
    already_warped: bool = True,
    p1_name: str = "Aarushi",
    p1_color: str = "black",
    p2_name: str = "Aayushi",
    p2_color: str = "white",
    starting_player: str = "player1",
) -> Dict[str, Any]:
    target_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="fairstrike_replay_"))
    target_dir.mkdir(parents=True, exist_ok=True)

    cam = ReplayCamera(Path(source))
    if not cam.start():
        raise RuntimeError(f"Failed to open replay source '{source}': {cam.last_error}")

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
        player1_id="p1",
        player1_name=p1_name,
        player1_color=p1_color,
        player2_id="p2",
        player2_name=p2_name,
        player2_color=p2_color,
        starting_player=starting_player,
    )
    corners = _load_corners(corners_path)
    calibration = compute_calibration(corners, BOARD_VIEW_SIZE)
    pipe = FairStrikePipeline(calibration, game, games_dir=target_dir)

    frame_logs: List[Dict[str, Any]] = []
    for frame in frames:
        res = pipe.process_board_view(frame) if already_warped else pipe.process_frame(frame)
        frame_logs.append({
            "frame_id": res.frame_index,
            "board_valid": res.board_valid,
            "striker_found": res.striker is not None,
            "fsm_state": res.state,
            "ui_state": res.ui_state,
        })

    trace_dir = target_dir / game.game_id / "trace"
    trace_files = sorted(trace_dir.glob("*.json")) if trace_dir.exists() else []
    traces = [json.loads(tf.read_text(encoding="utf-8")) for tf in trace_files]

    return {
        "game_id": game.game_id,
        "games_dir": str(target_dir),
        "total_frames": len(frames),
        "score_player1": game.score_player1,
        "score_player2": game.score_player2,
        "current_turn": game.current_turn,
        "shots_count": len(game.shots),
        "trace_dir": str(trace_dir),
        "trace_files": [str(p) for p in trace_files],
        "traces": traces,
        "frame_logs": frame_logs,
        "game": game.to_dict(),
    }


def _print_trace_report(summary: Dict[str, Any]) -> None:
    print(
        f"Replay complete: game={summary['game_id']} | frames={summary['total_frames']} | "
        f"shots={summary['shots_count']} | score={summary['score_player1']}-{summary['score_player2']} | "
        f"turn={summary['current_turn']}"
    )
    print(f"Trace dir: {summary['trace_dir']}")
    for tr in summary["traces"]:
        ro = tr.get("rule_outputs") or {}
        sb = tr.get("score_before") or {}
        sa = tr.get("score_after") or {}
        p_start = (tr.get("active_player_at_shot_start") or {}).get("turn")
        p_end = (tr.get("active_player_at_shot_end") or {}).get("turn")
        print(
            f"  [Attempt {tr.get('attempt_number')} / Shot {tr.get('shot_number')}] "
            f"status={tr.get('status')} frames={tr.get('frame_ids')} "
            f"states={tr.get('shot_detector_states')} "
            f"verdict={ro.get('final_result')} ({ro.get('final_primary_rule_id') or '-'}) "
            f"score={sb.get('player1')}-{sb.get('player2')}->{sa.get('player1')}-{sa.get('player2')} "
            f"player={p_start}->{p_end}"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FairStrike Gate 0 offline replay runner with shot traces")
    parser.add_argument("--source", required=True, type=Path, help="Video file or directory of sequential images")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output games directory (default temp dir)")
    parser.add_argument("--corners", type=Path, default=None, help="Optional board_corners.json for unwarped sources")
    parser.add_argument("--unwarped", action="store_true", help="Apply perspective calibration warp before detection")
    parser.add_argument("--p1-name", default="Aarushi")
    parser.add_argument("--p1-color", default="black")
    parser.add_argument("--p2-name", default="Aayushi")
    parser.add_argument("--p2-color", default="white")
    parser.add_argument("--starting-player", default="player1", choices=("player1", "player2"))
    args = parser.parse_args(argv)

    summary = run_offline_replay(
        args.source,
        out_dir=args.out_dir,
        corners_path=args.corners,
        already_warped=not args.unwarped,
        p1_name=args.p1_name,
        p1_color=args.p1_color,
        p2_name=args.p2_name,
        p2_color=args.p2_color,
        starting_player=args.starting_player,
    )
    _print_trace_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
