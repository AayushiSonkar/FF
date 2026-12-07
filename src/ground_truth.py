"""
src/ground_truth.py

Gate 0 ground-truth CSV loader and shot-by-shot comparison against a match ledger.

Required CSV columns:
    shot_no, player_color, expected_result,
    own_coins_pocketed, opponent_coins_pocketed,
    queen_pocketed, striker_pocketed, notes
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


GROUND_TRUTH_BASE_COLUMNS = (
    "shot_no",
    "expected_result",
    "own_coins_pocketed",
    "opponent_coins_pocketed",
    "queen_pocketed",
    "striker_pocketed",
    "notes",
)
GROUND_TRUTH_COLUMNS = ("shot_no", "player") + GROUND_TRUTH_BASE_COLUMNS[1:]


def _parse_int(val: Any, default: int = 0) -> int:
    s = str(val or "").strip()
    if not s:
        return default
    return int(float(s))


def _parse_bool(val: Any) -> bool:
    s = str(val or "").strip().lower()
    if s in ("1", "true", "yes", "y"):
        return True
    if s in ("0", "false", "no", "n", ""):
        return False
    raise ValueError(f"Invalid boolean value in ground truth CSV: {val!r}")


@dataclass
class GroundTruthShot:
    shot_no: int
    player_color: str
    expected_result: str
    own_coins_pocketed: int
    opponent_coins_pocketed: int
    queen_pocketed: bool
    striker_pocketed: bool
    notes: str = ""


@dataclass
class ShotComparisonRow:
    shot_no: int
    expected_player_color: str
    actual_player_color: str
    expected_result: str
    actual_result: str
    expected_pockets: Dict[str, Any]
    actual_pockets: Dict[str, Any]
    matched: bool
    mismatches: List[str] = field(default_factory=list)
    notes: str = ""


def load_ground_truth_csv(csv_path: Path) -> List[GroundTruthShot]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Ground truth CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Ground truth CSV has no header: {path}")
        cols = [c.strip() for c in reader.fieldnames]
        missing = [c for c in GROUND_TRUTH_BASE_COLUMNS if c not in cols]
        has_player_col = ("player" in cols) or ("player_color" in cols)
        if missing or not has_player_col:
            need = list(GROUND_TRUTH_COLUMNS) if not has_player_col else missing
            raise ValueError(f"Ground truth CSV missing required columns {need}. Found: {cols}")

        rows: List[GroundTruthShot] = []
        for raw in reader:
            row = {k.strip(): (v or "").strip() for k, v in raw.items() if k is not None}
            if not row.get("shot_no"):
                continue
            p_val = (row.get("player") or row.get("player_color") or "").strip().lower()
            rows.append(
                GroundTruthShot(
                    shot_no=_parse_int(row["shot_no"]),
                    player_color=p_val,
                    expected_result=row["expected_result"].upper(),
                    own_coins_pocketed=_parse_int(row["own_coins_pocketed"]),
                    opponent_coins_pocketed=_parse_int(row["opponent_coins_pocketed"]),
                    queen_pocketed=_parse_bool(row["queen_pocketed"]),
                    striker_pocketed=_parse_bool(row["striker_pocketed"]),
                    notes=row.get("notes", ""),
                )
            )
    rows.sort(key=lambda r: r.shot_no)
    return rows


def _shooter_color_from_shot(shot: Dict[str, Any], game_dict: Dict[str, Any]) -> str:
    p1_color = str(game_dict.get("player1_color") or "black").lower()
    p2_color = str(game_dict.get("player2_color") or "white").lower()
    owner = str(shot.get("shot_owner") or shot.get("player") or "").lower()
    if owner == "player1" or owner == str(game_dict.get("player1_name") or "").lower():
        return p1_color
    if owner == "player2" or owner == str(game_dict.get("player2_name") or "").lower():
        return p2_color
    return "unknown"


def _normalize_pocketed_counts(shot: Dict[str, Any], shooter_color: str) -> Dict[str, Any]:
    raw_colors = shot.get("pocketed_coin_colors")
    if raw_colors is None:
        raw_colors = shot.get("pocketed_coins") or []
    own = 0
    opp = 0
    queen = False
    for c in raw_colors:
        cn = str(c).lower().replace("coin_", "").strip()
        if cn == "queen":
            queen = True
        elif shooter_color in ("black", "white") and cn == shooter_color:
            own += 1
        elif cn in ("black", "white"):
            opp += 1

    rule_id = str(shot.get("rule_id") or "").upper()
    foul_reason = str(shot.get("foul_reason") or "").lower()
    foul_ids = {str(f.get("rule_id") or "").upper() for f in (shot.get("foul_information") or [])}
    striker_pocketed = (
        rule_id == "R001"
        or "R001" in foul_ids
        or "striker pocketed" in foul_reason
    )
    return {
        "own": own,
        "opponent": opp,
        "queen": queen,
        "striker": striker_pocketed,
    }


def _normalize_verdict(shot: Dict[str, Any]) -> str:
    v = str(shot.get("verdict") or shot.get("result") or "UNKNOWN").upper()
    if v == "NEEDS_REVIEW":
        return "UNKNOWN"
    return v


def compare_ledger_with_ground_truth(
    gt_shots: List[GroundTruthShot],
    game_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare GroundTruthShot rows against ledger shots inside `game_dict` by shot_no."""
    ledger_shots = list(game_dict.get("shots") or [])
    by_num: Dict[int, Dict[str, Any]] = {}
    for idx, s in enumerate(ledger_shots, start=1):
        snum = int(s.get("shot_number") or idx)
        by_num[snum] = s

    rows: List[ShotComparisonRow] = []
    matched_count = 0

    for gt in gt_shots:
        p1_color = str(game_dict.get("player1_color") or "black").lower()
        p2_color = str(game_dict.get("player2_color") or "white").lower()
        expected_color = gt.player_color
        if expected_color in ("player1", "p1", str(game_dict.get("player1_name") or "").lower()):
            expected_color = p1_color
        elif expected_color in ("player2", "p2", str(game_dict.get("player2_name") or "").lower()):
            expected_color = p2_color

        actual = by_num.get(gt.shot_no)
        exp_pockets = {
            "own": gt.own_coins_pocketed,
            "opponent": gt.opponent_coins_pocketed,
            "queen": gt.queen_pocketed,
            "striker": gt.striker_pocketed,
        }
        if actual is None:
            rows.append(
                ShotComparisonRow(
                    shot_no=gt.shot_no,
                    expected_player_color=expected_color,
                    actual_player_color="MISSING",
                    expected_result=gt.expected_result,
                    actual_result="MISSING",
                    expected_pockets=exp_pockets,
                    actual_pockets={"own": 0, "opponent": 0, "queen": False, "striker": False},
                    matched=False,
                    mismatches=["shot_missing_from_ledger"],
                    notes=gt.notes,
                )
            )
            continue

        actual_color = _shooter_color_from_shot(actual, game_dict)
        actual_res = _normalize_verdict(actual)
        actual_pockets = _normalize_pocketed_counts(actual, actual_color)

        mismatches: List[str] = []
        if actual_color != expected_color:
            mismatches.append(f"player_color({actual_color}!={expected_color})")
        if actual_res != gt.expected_result:
            mismatches.append(f"result({actual_res}!={gt.expected_result})")
        if actual_pockets["own"] != gt.own_coins_pocketed:
            mismatches.append(f"own_coins({actual_pockets['own']}!={gt.own_coins_pocketed})")
        if actual_pockets["opponent"] != gt.opponent_coins_pocketed:
            mismatches.append(f"opp_coins({actual_pockets['opponent']}!={gt.opponent_coins_pocketed})")
        if actual_pockets["queen"] != gt.queen_pocketed:
            mismatches.append(f"queen({actual_pockets['queen']}!={gt.queen_pocketed})")
        if actual_pockets["striker"] != gt.striker_pocketed:
            mismatches.append(f"striker_pocketed({actual_pockets['striker']}!={gt.striker_pocketed})")

        ok = len(mismatches) == 0
        if ok:
            matched_count += 1
        rows.append(
            ShotComparisonRow(
                shot_no=gt.shot_no,
                expected_player_color=expected_color,
                actual_player_color=actual_color,
                expected_result=gt.expected_result,
                actual_result=actual_res,
                expected_pockets=exp_pockets,
                actual_pockets=actual_pockets,
                matched=ok,
                mismatches=mismatches,
                notes=gt.notes,
            )
        )

    gt_nums = {g.shot_no for g in gt_shots}
    extra_shots = sorted(n for n in by_num if n not in gt_nums)
    total = len(gt_shots)
    match_rate = round((matched_count / total) * 100.0, 2) if total else 0.0

    return {
        "game_id": game_dict.get("game_id", ""),
        "expected_count": total,
        "ledger_count": len(ledger_shots),
        "matched_count": matched_count,
        "match_rate_pct": match_rate,
        "extra_ledger_shots": extra_shots,
        "rows": rows,
    }


def format_comparison_table(report: Dict[str, Any]) -> str:
    lines = [
        f"Ground Truth Comparison — Match: {report['game_id']} | "
        f"Expected={report['expected_count']} Ledger={report['ledger_count']} "
        f"ExactMatches={report['matched_count']}/{report['expected_count']} ({report['match_rate_pct']}%)"
    ]
    if report["extra_ledger_shots"]:
        lines.append(f"Extra spurious ledger shot(s) not in ground truth: {report['extra_ledger_shots']}")
    lines.append(
        "shot | exp_clr | act_clr | exp_res | act_res | exp_pockets(o/op/q/s) | act_pockets(o/op/q/s) | ok | diffs"
    )
    lines.append("-" * 108)
    for r in report["rows"]:
        ep = r.expected_pockets
        ap = r.actual_pockets
        ep_s = f"{ep['own']}/{ep['opponent']}/{int(ep['queen'])}/{int(ep['striker'])}"
        ap_s = f"{ap['own']}/{ap['opponent']}/{int(ap['queen'])}/{int(ap['striker'])}"
        diff_s = ", ".join(r.mismatches) if r.mismatches else "-"
        lines.append(
            f"{r.shot_no:>4} | {r.expected_player_color:<7} | {r.actual_player_color:<7} | "
            f"{r.expected_result:<7} | {r.actual_result:<7} | {ep_s:<21} | {ap_s:<21} | "
            f"{'OK' if r.matched else 'NO':<2} | {diff_s}"
        )
    return "\n".join(lines)


def compare_files(csv_path: Path, game_json_path: Path) -> Dict[str, Any]:
    gt_shots = load_ground_truth_csv(csv_path)
    game_dict = json.loads(Path(game_json_path).read_text(encoding="utf-8"))
    return compare_ledger_with_ground_truth(gt_shots, game_dict)
