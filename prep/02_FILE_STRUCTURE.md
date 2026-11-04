# File structure: kahan kya hai

## Root

- `README.md`: project scope, setup, camera, Firebase, limitations aur run/test commands.
- `requirements.txt`: pinned Python libraries; `pytest.ini`: test discovery config.
- `.env.example`: Firebase config ka placeholder format; `.gitignore`: generated/secrets files ignore rules. `.env` ya credential file share na karein.
- `src/`: active application code; `tests/`: maintained automated tests and fixture; `docs/`: user, architecture, testing, code/study reference.
- `data/games/`: existing runtime data, per-game JSON/board images/evidence; preserve karein.
- `diagnostics/`: camera diagnostic utility, dated camera snapshots and logs/debug images.
- `archive/`: old source/test snapshots, patch scripts, backups; active code nahi samjhein.
- `project_backups/`: pre-restructure ZIP backup.
- `.venv/`: local Python environment; generated, machine-specific.
- `prep/`: is review ke liye banaye gaye study notes.

## Active source modules

| Path | Zimmedari |
|---|---|
| `src/app/streamlit_app.py` | Streamlit entry point, pages, session state, user actions, camera lifecycle. |
| `src/config.py` | Root/data paths, environment and Firebase config helpers. |
| `src/game_manager.py` | Game IDs, GameRecord, JSON save/load/list. |
| `src/pipeline.py` | Calibration, detection, tracking, shot, rules, evidence and persistence ko jodta hai. |
| `src/camera/phone_camera.py` | OpenCV VideoCapture, backends, frame read/release. |
| `src/camera/camera_manager.py` | Device scans, backend fallback, settled capture and CLI diagnostic. |
| `src/camera/worker_camera.py` | Optional camera worker process, JPEG frame exchange/heartbeat. |
| `src/camera/camera_probe.py` | Standalone root-cause diagnostic; main pipeline se imported nahi. |
| `src/board/board_capture.py` | Board image save/load and paths. |
| `src/board/board_detection.py` | Wood/edge mask aur contour se automatic four-corner candidate. |
| `src/board/board_selection.py` | Manual corners validate/save/load, calibration load, mouse helper. |
| `src/board/click_calibration.py` | Streamlit clicks ko frame coordinates mein convert, corner validation, diagnostics. |
| `src/board/board_calibration.py` | Corner ordering, homography, 600x600 warp, pocket/baseline geometry. |
| `src/objects/detection_common.py` | Detection data types, Hough candidates and reusable geometry/colour filters. |
| `src/objects/striker_detection.py` | Striker candidate selection, confidence and manual striker helper. |
| `src/objects/coin_detection.py` | Coin candidates and black/white/queen classification. |
| `src/tracking/object_tracker.py` | Centroid matching, IDs, velocity, missed-track cleanup. |
| `src/shot/shot_detector.py` | READY/MOVING state machine and ShotInfo facts. |
| `src/rules/rule_engine.py` | R001-R004 decisions with PASS/FOUL/NOT_EVALUATED outcomes. |
| `src/evidence/evidence_manager.py` | Detections annotate karna, unique evidence JPG save/list. |
| `src/firebase/firestore_manager.py` | Optional Firebase connection and game/shot/foul upload. |
| `__init__.py` files | Python packages ko mark karte hain; mostly package initialization. |

## Text flow diagram

```text
User -> streamlit_app.main()
         |-- game_manager: game folder / game.json
         |-- camera modules OR uploaded image
         |-- board_detection OR manual corners (board_selection/click_calibration)
         |-- board_calibration: source frame -> 600x600
         `-- FairStrikePipeline.process_frame()
                |-- striker_detection + coin_detection (detection_common)
                |-- ObjectTracker.update()
                |-- ShotDetector.update()
                |-- RuleEngine.evaluate() [shot complete hone par]
                |-- evidence_manager [foul par]
                |-- game_manager.save_game()
                `-- FirestoreManager [optional explicit upload]
```

## Tests, docs aur stored files

`tests/test_*.py` config, board, objects, tracker, shot, rules, evidence, pipeline, camera lifecycle/worker aur app behavior cover karte hain. `tests/conftest.py` synthetic fixture banata hai; `tests/data/real_board_frame_game014.png` digital-board regression image hai. `docs/ARCHITECTURE.md`, `docs/USER_GUIDE.md`, `docs/TESTING.md`, `docs/HINGLISH_CODE_GUIDE.md` aur `docs/study/` pehle se detailed references hain.

Har `data/games/game_NNN/` runtime record ho sakta hai: `game.json`, `board_frame.jpg`, `board_corners.json`, `board_calibrated.jpg`, aur `evidence/` JPGs. Kuch game folders mein sirf JSON hai. Yeh generated/cache files nahi, user/project history hain.
