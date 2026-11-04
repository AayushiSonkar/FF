# Testing

## Test types
- **UNIT TEST**: one module, synthetic data, no camera/Firebase/internet.
- **INTEGRATION TEST**: several modules together on synthetic frame sequences (`tests/test_pipeline.py`).
- **SMOKE TEST**: Streamlit pages open without exception (`tests/test_app.py`, no buttons pressed).
- **MANUAL CAMERA TEST**: needs your phone + laptop. NOT automated, NOT yet performed.

## Run
```powershell
python -m pytest -v
```

`pytest.ini` limits discovery to the maintained `tests/` suite. The historical copy under `archive/tests_backup_batch1_old_DO_NOT_TEST/` is preserved and intentionally excluded.

## What the automated tests cover
| File | Type | Covers |
|------|------|--------|
| test_config.py | unit | paths, game paths, Firebase "not configured" |
| test_camera.py | unit (synthetic) | source parsing, backend candidates, scanner (opened vs frame received), release on every path, manager fallback, honest failure (FAKE devices only) |
| test_board.py | unit | corner ordering, calibration, pockets/baseline, board detection on synthetic scenes, manual corners, capture I/O |
| test_objects.py | unit | striker/coin detection on synthetic boards |
| test_tracking.py | unit | IDs, velocity, missing/reappearing objects |
| test_shot.py | unit | shot state machine with hand-made tracks |
| test_rules.py | unit | each rule, verdicts, limitations present |
| test_evidence.py | unit | evidence naming, no overwrite, game IDs, Firestore formatting + fake client |
| test_pipeline.py | integration | valid shot, pocketed striker -> foul + evidence, wrong placement, perspective calibration |
| test_app.py | smoke + UI flow (synthetic) | every page renders; Detect -> Select -> Test -> Capture flow with fake cameras; selected camera survives page changes; no Hinglish strings |

## Verified in this workspace

On 2026-10-20, after the folder reorganization and using the existing `.venv`, `python -m pytest -q` completed with **161 passed**. A package walk imported all **30 importable modules** under `src/` (including package `__init__.py` modules), `python -m compileall -q src tests` succeeded, and Streamlit started locally; `http://127.0.0.1:8765/_stcore/health` returned HTTP 200. The Streamlit AppTest flow is synthetic and does not prove a physical camera works.

## What is NOT verified
- Real camera / DroidCam behaviour on Windows (the fake-camera tests prove the logic, NOT that DroidCam delivers frames).
- Detection on real screen captures of a digital board (moire, glare, colours).
- Real Firebase connection and uploads (only a fake client is tested; configure credentials and run the manual check before claiming live verification).
- Physical laptop/phone camera behavior in this verification run.
- Any accuracy percentage. No accuracy figure should be quoted until measured.

## Manual camera test checklist (run yourself, then record results)
1. Phone connected, DroidCam (free) running; camera source index set in the app.
2. Camera/Board: capture a frame of the digital board. Result: ____
3. Auto-detect board; if wrong, enter manual corners. Result: ____
4. Calibration: warped view looks square and upright. Result: ____
5. Live Detection: striker and coins detected on the digital board. Result: ____
6. Play a normal shot -> VALID; pocket the striker -> FOUL + evidence image. Result: ____
7. Game History shows the game; configure your Firebase project, connect and upload. Result: ____
Record failures with a screenshot and the frame that caused them.

## Manual hardware test (not automated)
Run `python -m src.camera.camera_manager` first and record the table. Then follow the checklist above.
Camera acceptance test: Vivo V25 -> DroidCam -> Windows -> FairStrike -> frame received -> preview shown -> board frame captured.
Result on the development laptop: ____ (fill in; do not claim success unless a frame was actually received).
