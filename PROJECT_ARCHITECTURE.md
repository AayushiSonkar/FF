# 🏛️ FairStrike – System Architecture & Data Flow Specification

> **Project:** FairStrike – AI-Powered Real-Time Carrom Umpiring & Foul Detection System  
> **Repository Root:** `D:\FairStrike_Final`  
> **Author/Maintainer:** Senior Computer Vision & Systems Architecture Team  
> **Audience:** Incoming Software Engineers, CV Engineers, Evaluators & Academic Reviewers  

---

## 1. High-Level Architecture Overview

FairStrike is designed as a **modular, classical computer vision pipeline** paired with an **authoritative match state machine** and a **Streamlit live umpiring interface**. The system processes overhead camera video, normalizes perspective into a canonical board coordinate space, tracks game pieces, detects shot events, enforces international carrom rules, and syncs match records to local disk and Google Cloud Firestore.

```mermaid
flowchart TD
    subgraph VideoIngestion ["1. Video Ingestion & Hardware Abstraction"]
        CAM["Camera Stream\n(USB Webcam / Phone MJPEG URL)"] --> WORKER["Subprocess Worker\n(src/camera/worker_camera.py)"]
        WORKER --> MGR["Camera Manager\n(src/camera/camera_manager.py)"]
    end

    subgraph GeometricNormalization ["2. Spatial & Geometric Calibration"]
        MGR --> VAL["Board Validator\n(src/board/board_validator.py)"]
        VAL --> WARP["Perspective Homography\n(src/board/board_calibration.py)"]
        WARP --> BOARD600["Canonical Board View\n(600 x 600 px BGR)"]
    end

    subgraph ComputerVision ["3. Object Detection & Motion Tracking"]
        BOARD600 --> DETECT["Detection Engine\n(striker_detection.py & coin_detection.py)"]
        DETECT --> TRACK["Centroid Object Tracker\n(src/tracking/object_tracker.py)"]
        TRACK --> FSM["Shot State Machine\n(src/shot/shot_detector.py)"]
    end

    subgraph GameLogic ["4. Umpiring, Rules & State Authority"]
        FSM --> RULE["Rule Engine (R001–R005)\n(src/rules/rule_engine.py)"]
        RULE --> TM["Turn & Score Manager\n(src/turn_manager.py)"]
        TM --> GM["Match Manager\n(src/game_manager.py)"]
    end

    subgraph OutputPersistence ["5. Evidence, Persistence & Presentation"]
        GM --> EVID["Forensic Evidence Generator\n(src/evidence/evidence_manager.py)"]
        GM --> DISK["Local Storage (data/games/)\nAuthoritative JSON Ledger"]
        GM --> FIRE["Cloud Firestore Sync\n(src/firebase/firestore_manager.py)"]
        GM --> UI["Streamlit Dashboard\n(src/app/streamlit_app.py)"]
    end
```

---

## 2. Complete Project Directory Structure

```
D:\FairStrike_Final\
│
├── .env.example                       # Environment template for Firebase & camera settings
├── .gitignore                         # Excludes virtual env, private keys, local match cache
├── pytest.ini                         # Pytest configuration and test path filters
├── requirements.txt                   # Pinned production dependencies
├── README.md                          # Primary project documentation & quickstart
├── PROJECT_ARCHITECTURE.md            # Complete architecture & data flow (this file)
├── DEVELOPER_HANDOVER.md              # Technical handover, status, & roadmap for new devs
├── TESTING_GUIDE.md                   # Complete test execution, simulation, & camera guide
├── BUG_REPORT.md                      # Detailed root-cause investigations & case studies
│
├── data/                              # Persistent storage (Authoritative)
│   ├── games/                         # Match session folders: game_001, game_002, ...
│   │   └── game_XXX/
│   │       ├── game.json              # Canonical match record (shots, fouls, turns, score)
│   │       ├── board_corners.json     # Calibrated 4 corner coordinates in camera space
│   │       ├── board_frame.jpg        # Raw captured frame used for calibration
│   │       ├── board_calibrated.jpg   # Perspective-rectified 600x600 board snapshot
│   │       └── evidence/              # Forensic foul snapshots (JPEG)
│   └── players/                       # Persistent player profiles (JSON)
│
├── src/                               # Main Application Source Code
│   ├── __init__.py
│   ├── config.py                      # Global directory paths, constants, thresholds
│   ├── pipeline.py                    # Master orchestrator: connects CV, FSM, and rules
│   ├── game_manager.py                # GameRecord model, lifecycle, disk save/load
│   ├── player_manager.py              # Player profile CRUD, PBKDF2 hashing, stats
│   ├── turn_manager.py                # Turn rotation, score rules, carrom turn logic
│   │
│   ├── app/                           # Presentation Layer (Streamlit)
│   │   ├── __init__.py
│   │   └── streamlit_app.py           # Multi-page interactive umpiring interface
│   │
│   ├── board/                         # Board Geometry & Homography
│   │   ├── __init__.py
│   │   ├── board_calibration.py       # 600x600 homography transform & baseline zones
│   │   ├── board_capture.py           # Snapshot utilities
│   │   ├── board_detection.py         # Automatic contour & square detection
│   │   ├── board_selection.py         # Candidate filtering
│   │   ├── board_validator.py         # Surface color, pocket darkness, anti-screen checks
│   │   ├── click_calibration.py       # 4-point corner click registration logic
│   │   └── replay_3d.py               # Pure OpenCV 3D isometric board renderer
│   │
│   ├── camera/                        # Hardware Ingestion & Process Isolation
│   │   ├── __init__.py
│   │   ├── camera_manager.py          # Unified camera interface (read, test, probe)
│   │   ├── camera_probe.py            # OpenCV backend probe (DirectShow, MSMF, Auto)
│   │   ├── phone_camera.py            # Phone camera abstraction (Iriun, DroidCam URL)
│   │   └── worker_camera.py           # Subprocess worker for crash-proof capture
│   │
│   ├── evidence/                      # Forensic Artifacts
│   │   ├── __init__.py
│   │   └── evidence_manager.py        # Annotated forensic foul frame generator
│   │
│   ├── firebase/                      # Cloud Synchronization
│   │   ├── __init__.py
│   │   └── firestore_manager.py       # Google Cloud Firestore bi-directional sync
│   │
│   ├── objects/                       # Classical Computer Vision Detectors
│   │   ├── __init__.py
│   │   ├── detection_common.py        # Detection dataclass, Point, distance, kinds
│   │   ├── striker_detection.py       # HoughCircles + contour striker heuristics
│   │   └── coin_detection.py          # HoughCircles + HSV/CIELAB color classification
│   │
│   ├── rules/                         # Carrom Rule Engine
│   │   ├── __init__.py
│   │   └── rule_engine.py             # R001, R002, R003, R004, R005 rule implementations
│   │
│   ├── shot/                          # Finite State Machine
│   │   ├── __init__.py
│   │   └── shot_detector.py           # Shot FSM: READY -> MOVING -> STOPPED -> COMPLETE
│   │
│   └── tracking/                      # Multi-Object Tracking
│       ├── __init__.py
│       └── object_tracker.py          # Centroid nearest-neighbour with striker dynamics
│
└── tests/                             # Comprehensive Pytest Suite (32 Files, 302 Passing Tests)
    ├── conftest.py                    # Shared fixtures: synthetic board image generator
    ├── test_aarushi_vs_aayushi_final_acceptance.py # Head-to-head match validation
    ├── test_aarushi_vs_aayushi_match.py # Match simulation
    ├── test_app.py                    # Streamlit page render tests without exceptions
    ├── test_autosync_and_baseline.py  # Turn auto-sync and stable baseline tests
    ├── test_baseline_detection_diagnostics.py # Diagnostic HUD tests
    ├── test_board.py                  # Perspective calibration and homography math
    ├── test_board_detection_and_gating.py # Board validation & pipeline gating
    ├── test_calibration_diagnostics.py# Calibration metrics & error calculation
    ├── test_camera.py                 # Camera manager probing and fallbacks
    ├── test_camera_lifecycle.py       # Camera start/stop resource cleanup
    ├── test_camera_settle.py          # Camera frame settle verification
    ├── test_click_calibration.py      # Corner ordering and click geometry
    ├── test_config.py                 # Central config and path resolution
    ├── test_evidence.py               # Forensic evidence annotation and disk output
    ├── test_final_audit_verification.py# Sequential multi-shot match tests
    ├── test_firestore_manager.py      # Firestore document formatters and offline mode
    ├── test_game_engine_features.py   # Winner determination and match summaries
    ├── test_objects.py                # Striker and coin circle detection
    ├── test_phase10_realistic_match.py# 12-scenario end-to-end match simulation
    ├── test_pipeline.py               # Pipeline orchestration with synthetic frames
    ├── test_player_manager.py         # Player authentication, profiles, and metrics
    ├── test_real_board_frame.py       # Real captured frame tests
    ├── test_replay_3d.py              # 3D isometric replay rendering
    ├── test_rules.py                  # Foul evaluation (R001–R005)
    ├── test_shot.py                   # Shot FSM state transitions and timeouts
    ├── test_striker_side_detection.py # Baseline ROI classification tests
    ├── test_tracker_and_counter_fixes.py # Striker max distance and counter sync
    ├── test_tracking.py               # Object tracker ID retention and grouping
    ├── test_turn_manager.py           # Turn management, scoring deltas, and overrides
    ├── test_turn_switching_lifecycle.py # 6 real-camera alternating turn scenarios
    └── test_worker_camera.py          # Subprocess worker lifecycle and crash safety
```

---

## 3. End-to-End 17-Stage Data Flow Specification

The table below traces the exact path of data through the entire system from physical photons to persisted match statistics:

| Stage # | Stage Name | Source File & Function | Input Data | Output Data | Called By | Error / Uncertainty Handling | Known Limitations |
|:---:|---|---|---|---|---|---|---|
| **1** | **Frame Capture** | `src/camera/camera_manager.py`:<br>`CameraManager.read_frame()` | Camera device index (int) or stream URL (str) | Raw camera frame `np.ndarray` (BGR, e.g. 1920x1080 or 1280x720) | `_run_live()` in `streamlit_app.py` | If read fails, returns `None`, logs `FrameStatus.READ_FAILED`, attempts restart | Network cameras (DroidCam) may drop frames if Wi-Fi bandwidth fluctuates |
| **2** | **Board Validation** | `src/board/board_validator.py`:<br>`validate_board_view(board_bgr)` | Perspective-warped board view (600x600 BGR) | `ValidationResult(valid: bool, confidence: float, message: str)` | `FairStrikePipeline.process_board_view()` | If invalid, marks `live_state=BOARD_NOT_DETECTED`; suspends detection to prevent false fouls | Low ambient lighting or dark wooden carrom boards may fail pocket darkness check |
| **3** | **Perspective Calibration** | `src/board/board_calibration.py`:<br>`BoardCalibration.warp(frame)` | Raw frame `np.ndarray` and 4 ordered corners `[[x,y]..]` | Rectified top-down board view `np.ndarray` (600x600 BGR) | `FairStrikePipeline.process_frame()` | Corners must be convex quadrilateral with area >= 1000 px, else raises `ValueError` | Requires camera to remain stationary relative to board after calibration |
| **4** | **Striker Detection** | `src/objects/striker_detection.py`:<br>`detect_striker()` | Warped board image, optional `previous_center`, color reference | `StrikerDetectionResult` containing `best: Detection` (center, radius, confidence) | `FairStrikePipeline.process_board_view()` | If not detected, returns `None`; falls back to `manual_striker` if enabled by user | Circular reflections from overhead bulbs can mimic a striker |
| **5** | **Coin Detection** | `src/objects/coin_detection.py`:<br>`detect_coins()` | Warped board image, striker exclusion list, color references | `CoinDetectionResult` containing `coins: List[Detection]` with kinds: `black`, `white`, `queen` | `FairStrikePipeline.process_board_view()` | Circle candidates checked against CIELAB contrast and HSV saturation | Heavily clustered coins touching each other can be merged into a single contour |
| **6** | **Object Tracking** | `src/tracking/object_tracker.py`:<br>`ObjectTracker.update()` | `List[Detection]`, `frame_index` | `List[Track]` with `track_id`, `position`, `velocity`, `speed`, `missed` | `FairStrikePipeline.process_board_view()` | Striker matched within 140px; coins within 45px. Unmatched detections get new IDs | Coins crossing paths at high speed can swap track IDs |
| **7** | **Shot FSM Monitoring** | `src/shot/shot_detector.py`:<br>`ShotDetector.update()` | `List[Track]`, `frame_index` | `Optional[ShotInfo]` (returns `ShotInfo` only on shot completion) | `FairStrikePipeline.process_board_view()` | Hand placement without settling (<2 frames) ignored; motion timeout after 300 frames | If striker moves very slowly (<3 px/frame), movement is classed as placement adjustment |
| **8** | **Shot Owner ID** | `src/board/board_calibration.py`:<br>`classify_baseline_side_stable()` | 15-frame history of pre-shot striker coordinates | `baseline_side: str` (`"player1"`, `"player2"`, or `"unknown"`) | `ShotDetector._update_ready()` | Requires >= 50% majority agreement across history buffer | Striker placed exactly on lateral boundary border may be classified as "unknown" |
| **9** | **Shot Completion** | `src/shot/shot_detector.py`:<br>`ShotDetector._finish()` | Striker track, coin tracks, frame index, status (`complete`/`timeout`) | Complete `ShotInfo` dataclass instance | `ShotDetector._update_objects_moving()` | Waits for all pieces to remain below 1.0 px/frame for 6 consecutive frames | Prolonged piece vibration or camera shake delays shot completion |
| **10** | **Pocket Detection** | `src/shot/shot_detector.py`:<br>`_finish()` lines 250–269 | `lost_coin_ids`, `_last_coin_positions`, pocket centers | `pocketed_coins: List[str]` (`["white"]`, `["black"]`, `["queen"]`) | `ShotDetector._finish()` | Lost coins whose last known position was within 2.5x pocket radius (67.5px) marked pocketed | Coin temporarily occluded by hand near pocket can be misclassified as pocketed |
| **11** | **Foul Evaluation** | `src/rules/rule_engine.py`:<br>`RuleEngine.evaluate()` | `RuleContext(shot: ShotInfo, board_size: 600)` | `Verdict(result: str, outcomes: List[RuleOutcome])` | `FairStrikePipeline.process_board_view()` | Evaluates R001 (striker pocketed), R002 (placement), R003 (timeout), R004 (out of bounds) | Striker disappearing near pocket corner during retrieval by player can trigger R001 |
| **12** | **Foul Safety Gate** | `src/pipeline.py`:<br>`FairStrikePipeline._record_shot()` | `verdict: Verdict`, `shot: ShotInfo` | Filtered `verdict: Verdict` | `FairStrikePipeline._record_shot()` | If foul declared but `striker_start is None` or `baseline_side == "unknown"`, converted to `NEEDS_REVIEW` | Prevents camera glitches from penalizing players |
| **13** | **Turn Auto-Sync** | `src/pipeline.py`:<br>`_record_shot()` lines 250–268 | `shot.baseline_side`, `turn_manager.current_turn` | Synchronized `turn_manager.current_turn` | `FairStrikePipeline._record_shot()` | If baseline is valid (`player1`/`player2`) but doesn't match `current_turn`, auto-syncs turn | Physical striker placement takes absolute priority over software state |
| **14** | **Turn & Score Update** | `src/turn_manager.py`:<br>`TurnManager.record_shot_outcome()` | `shot_number`, `is_foul`, `foul_reason`, `pocketed_coins`, `is_needs_review` | `TurnRecord` dataclass, updated scores and turn | `FairStrikePipeline._record_shot()` | +1 own coin, +3 queen, -1 foul penalty (floor at 0). Foul/no-pocket passes turn; pocket retains | Complex queen cover sequences rely on configured cover flags |
| **15** | **Evidence Persistence** | `src/evidence/evidence_manager.py`:<br>`save_evidence()` | Warped board image, detections, verdict, game ID, shot number | Saved JPEG path `Path` in `data/games/{game_id}/evidence/` | `FairStrikePipeline._record_shot()` | Only saved when verdict is `FOUL` or `NEEDS_REVIEW` | Requires local filesystem write permissions |
| **16** | **Authoritative Save** | `src/game_manager.py`:<br>`save_game(game, games_dir)` | `GameRecord` instance | Writes canonical `data/games/{game_id}/game.json` | `FairStrikePipeline._record_shot()` and `streamlit_app.py` | Atomic overwrite of existing game JSON; previous games never modified | Disk full or read-only filesystem |
| **17** | **Cloud Firestore Sync** | `src/firebase/firestore_manager.py`:<br>`FirestoreManager.upload_game()` | `GameRecord` instance | Uploads document to Firestore collection `'games'` / `'matches'` | `FairStrikePipeline._record_shot()` | If Firebase credentials missing or network down, operates in graceful Local Mode | Firebase quota limits or bad service account keys |

---

## 4. Subsystem Responsibilities & Key Classes

### 4.1. Hardware Ingestion (`src/camera/`)
- **`CameraManager`:** Main camera abstraction. Supports index devices and MJPEG network URLs. Implements probe backends (`cv2.CAP_DSHOW`, `cv2.CAP_MSMF`).
- **`WorkerCamera` / `worker_camera.py`:** Runs `cv2.VideoCapture` in an isolated operating-system subprocess. Communicates frames via shared temp files or IPC pipes, ensuring camera driver faults cannot crash the Streamlit web server.

### 4.2. Spatial Geometry & Calibration (`src/board/`)
- **`BoardCalibration`:** Stores 4 ordered corners ($TL, TR, BR, BL$), $3 \times 3$ perspective transformation matrix, inverse matrix, and normalized size (600 px).
  - `warp(frame)`: Transforms camera BGR image into orthogonal top-down view.
  - `to_board(pt)` / `to_frame(pt)`: Coordinate projection between camera and board spaces.
- **`BoardValidator`:** Inspects surface wood/felt HSV color coverage ($>35\%$) and dark pocket corner absorption ratios ($>=3$ dark pockets). Prevents laptop displays or blank walls from running in the pipeline.
- **`click_calibration.py`:** Registers 4 manual corner clicks in Streamlit browser via `streamlit-image-coordinates`.

### 4.3. Detection & Tracking (`src/objects/`, `src/tracking/`)
- **`detect_striker()`:** Runs OpenCV Hough Circles with radius bounds [18, 26] px, verified with shape regularity and color contrast against baseline markings.
- **`detect_coins()`:** Identifies physical circular discs (radius [10, 16] px), categorizes into `'black'`, `'white'`, or `'queen'` (crimson red) via HSV mask ranges and CIELAB luminance checks.
- **`ObjectTracker`:** Centroid tracker maintaining persistent `track_id` values.
  - **Striker Max Distance:** Set to **140.0 px/frame** to tolerate high-velocity flicks and 1-frame motion blur.
  - **Coin Max Distance:** Set to **45.0 px/frame** to prevent ID swapping in dense clusters.

### 4.4. State Machine & Rules (`src/shot/`, `src/rules/`)
- **`ShotDetector`:** 3-state motion finite state machine:
  1. `READY`: Striker settled on baseline for $\ge 2$ frames. Locks pre-shot baseline side via 15-frame history majority vote.
  2. `STRIKER_MOVING`: Striker velocity $> 3.0\text{ px/frame}$. If speed drops without coin displacement, cancels as hand adjustment.
  3. `OBJECTS_MOVING`: Coins displaced or striker flicked. Waits for all velocities $< 1.0\text{ px/frame}$ for 6 consecutive frames.
- **`RuleEngine`:** Evaluates discrete rules:
  - **R001:** Striker disappeared within $2.5 \times \text{pocket\_radius}$ (67.5 px) $\rightarrow$ Striker pocketed foul (-1 penalty).
  - **R002:** Striker launched from outside baseline boundaries $\rightarrow$ Invalid placement foul (-1 penalty).
  - **R003:** Motion duration $> 300\text{ frames}$ (10 seconds) $\rightarrow$ Motion timeout foul.
  - **R004:** Striker jumped off the board $\rightarrow$ Out-of-bounds foul.
  - **R005:** Queen pocketed without cover $\rightarrow$ Prototype rule flagging `NEEDS_REVIEW` for referee review.

### 4.5. Match Authority & Persistence (`src/turn_manager.py`, `src/game_manager.py`)
- **`TurnManager`:** Single authority for match turn progression:
  - Foul $\rightarrow$ -1 point penalty (capped at 0), forfeits turn to opponent.
  - Valid shot with own coin / queen pocketed $\rightarrow$ +1 / +3 points, retains turn.
  - Valid shot with no pocketed coin $\rightarrow$ 0 points, passes turn to opponent.
  - Auto-synchronizes shot counters (`shots_player1`, `shots_player2`, `shot_number`) on every outcome.
- **`GameRecord`:** Canonical dataclass serialized to `data/games/{game_id}/game.json`. Holds complete shot list, foul list, score tallies, start/end timestamps, and final winner.
- **`FirestoreManager`:** Handles Google Cloud Firestore synchronization. Reads service account JSON from `.env` (`FIREBASE_CREDENTIALS_PATH`). Defaults to Local Mode if credentials are not configured.

---

## 5. Prototype Testing Environment Statement

> **Academic Prototype Testing Disclosure:**  
> "Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available."

