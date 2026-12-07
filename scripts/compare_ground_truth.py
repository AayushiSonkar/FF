"""
scripts/compare_ground_truth.py

Gate 0 CLI comparison tool: compares `data/ground_truth/session_01.csv`
against a match ledger (`data/games/<match_id>/game.json`) shot by shot.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.ground_truth import compare_files, format_comparison_table


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare ground truth CSV against FairStrike match ledger")
    parser.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "data" / "ground_truth" / "session_01.csv",
        help="Path to ground truth CSV",
    )
    parser.add_argument("--game-id", type=str, default=None, help="Match ID under data/games/")
    parser.add_argument("--game-json", type=Path, default=None, help="Explicit path to game.json")
    args = parser.parse_args(argv)

    game_json = args.game_json
    if game_json is None:
        if not args.game_id:
            parser.error("Provide either --game-id or --game-json.")
        game_json = Path(config.GAMES_DIR) / args.game_id / "game.json"

    report = compare_files(args.csv, game_json)
    print(format_comparison_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
