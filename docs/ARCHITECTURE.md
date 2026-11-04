# Architecture

## Data flow
```
Camera / uploaded image
  -> WorkerCamera (camera index, isolated process) or CameraManager (URL / in-process)
     -> PhoneCamera (OpenCV source/backends)
  -> board_detection (auto)  or  board_selection (manual corners)
  -> board_calibration (perspective warp -> 600x600 top-down board view)
  -> striker_detection + coin_detection   (shared helpers in detection_common)
  -> object_tracker                        (centroid / nearest-neighbour, track IDs)
  -> shot_detector                         (READY -> STRIKER_MOVING -> OBJECTS_MOVING -> complete)
  -> rule_engine                           (facts -> VALID / FOUL + per-rule limitation)
  -> evidence_manager (on foul)            data/games/<game_id>/evidence/
  -> game_manager (game.json) -> firestore_manager (Firestore integration; project credentials required for live upload)
  -> streamlit_app (UI only; calls pipeline.py)
```
Principle: **CV provides facts, the rule engine decides.** One module = one responsibility.

## Files added beyond the original list (and why)
- `src/game_manager.py`: unique game IDs (game_001, game_002 ...) and game.json; required by evidence, Firestore and UI.
- `src/pipeline.py`: glue between stages so the UI stays thin and the whole flow is testable without Streamlit.
- `src/objects/detection_common.py`: shared Detection type and circle helpers, so striker and coin code do not duplicate logic.
- `tests/conftest.py`: synthetic board image builder for tests.

## Coordinates
All object positions, tracks, shots and rules use the calibrated **board view** (600 x 600 px).

## Board geometry assumptions (prototype, not official measurements)
- Pocket radius = 4.5% of board size, pocket centres 7.5% in from each corner (`POCKET_INSET_RATIO` in `board_calibration.py`).
- Striker baseline zone: 4%-16% in from any edge, 14%-86% along that edge.
- Striker radius 17-26 px, coin radius 9-16 px in the board view. A digital board with different proportions needs these values changed (`StrikerParams`, `CoinParams`).

## Implemented rules (prototype)
| ID | Rule | Fouls when | Limitation |
|----|------|-----------|------------|
| R001 | Striker pocketed | striker not visible at shot end and its last position is near a pocket | Hand/glare occlusion can look like pocketing; striker missing far from a pocket is NOT_EVALUATED |
| R002 | Invalid striker placement | striker start position outside the baseline zone (or unknown) | Zone is an approximation; wrong calibration = wrong judgement |
| R003 | Illegal shot state (movement never settled) | shot never settled (timeout) | Motion noise or jitter can also cause timeout; review the evidence image |
| R004 | Striker out of bounds | striker vanished near a board edge (not at a pocket) | Hand/glare at the edge can look the same |

Not implemented (future scope): coin touch rules, due, queen cover, double-hit, out-of-board coin.

## Tracking and shot limitations
- Tracker can swap IDs if coins cross or overlap.
- Shot thresholds are in pixels/frame; they may need tuning for a different frame rate.
- A striker moved by hand without hitting anything is treated as "not a shot".

## Firestore structure

Firestore is an implemented project component. The app can run locally without credentials, but actual cloud upload requires a configured Firebase project and service-account key.
```
<collection>/<game_id>                 game summary
<collection>/<game_id>/shots/shot_NNN  one document per shot
<collection>/<game_id>/fouls/foul_NNN  one document per foul (evidence PATH only, no images)
```

## Camera layer
- `phone_camera.py`: one OpenCV capture. Backends are tried in order (Windows: Media Foundation, DirectShow, default; URL: FFmpeg, default). A source counts as working only after a real frame was received.
- `camera_manager.py`: `scan_cameras()` (opened vs frame received, releases every probe), `CameraManager` (start with fallback, read, release, capture_once) and a diagnostic: `python -m src.camera.camera_manager`.
- The UI opens a camera only inside try/finally blocks and releases it again; no handle is kept between Streamlit reruns.
- OpenCV cannot report reliable device names, so none are shown.

## Workspace layout and preserved material

- Active application: `src/`; maintained tests and the real-frame regression image: `tests/`.
- Documentation and camera diagnostics: `docs/` and `diagnostics/`.
- Local records: `data/games/`; these are runtime/user data and must be preserved.
- `archive/src_backup_batch1/` and `archive/tests_backup_batch1_old_DO_NOT_TEST/` are retained historical snapshots, not active imports/test discovery.
- Study files in `docs/study/` supplement the module guide.
- Historical patch scripts and source sidecars are retained under `archive/`; debug images and logs are in `diagnostics/artifacts/`.
- A pre-restructure ZIP is stored in `project_backups/`; it excludes `.venv/` and Python/pytest caches to avoid duplicating generated environment data.
