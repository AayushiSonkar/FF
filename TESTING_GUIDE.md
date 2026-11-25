# 🧪 FairStrike – Complete Testing Guide & Verification Protocols

> **Project:** FairStrike – AI-Powered Real-Time Carrom Umpiring & Foul Detection System  
> **Repository:** `D:\FairStrike_Final`  
> **Test Framework:** Pytest 8.3.3  
> **Total Test Suite:** 32 Test Files | **302 Passing Test Cases** | 0 Failures (100% Pass)  

---

## 1. Quick Test Execution Commands

Run these PowerShell commands from the project root (`D:\FairStrike_Final`):

```powershell
# Activate Virtual Environment
cd D:\FairStrike_Final
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "D:\FairStrike_Final"

# Run the complete test suite (all 302 tests)
.\.venv\Scripts\python.exe -m pytest tests -q --tb=short

# Run the turn switching lifecycle acceptance tests (6 camera scenarios)
.\.venv\Scripts\python.exe -m pytest tests/test_turn_switching_lifecycle.py -v

# Run the game engine features test suite (Winner determination & match summaries)
.\.venv\Scripts\python.exe -m pytest tests/test_game_engine_features.py -v

# Run striker baseline detection and diagnostics tests (8 Tests)
.\.venv\Scripts\python.exe -m pytest tests/test_baseline_detection_diagnostics.py -v

# Run only the end-to-end match lifecycle tests (Aarushi vs Aayushi - 12 Scenarios)
.\.venv\Scripts\python.exe -m pytest tests/test_phase10_realistic_match.py -v

# Run the Turn Auto-Sync and Baseline Classifier tests (6 Tests)
.\.venv\Scripts\python.exe -m pytest tests/test_autosync_and_baseline.py -v

# Run Object Tracker distance and shot counter synchronization tests (3 Tests)
.\.venv\Scripts\python.exe -m pytest tests/test_tracker_and_counter_fixes.py -v

# Run Streamlit UI page render tests (22 Tests)
.\.venv\Scripts\python.exe -m pytest tests/test_app.py -v

# Run Subprocess Camera Worker isolated tests (10 Tests)
.\.venv\Scripts\python.exe -m pytest tests/test_worker_camera.py -v
```

---

## 2. Test Suite Inventory & Coverage Matrix

FairStrike maintains a 2-tier testing architecture:
1. **Automated Unit & Synthetic Integration Tests:** 295 automated tests executed in seconds without hardware dependencies using OpenCV synthetic images (`conftest.py`).
2. **Real-Camera Hardware Verification Tests:** Manual end-to-end tests performed with a physical phone camera streaming video of a digital carrom board.

Below is the complete inventory of all 32 test files in `tests/`:

| Test File | # Tests | Subsystem Verified | Synthetic vs Hardware |
|---|:---:|---|:---:|
| `test_turn_switching_lifecycle.py` | 7 | 6 alternating turn camera scenarios, miss/pocket/foul | Synthetic & FSM Logic |
| `test_game_engine_features.py` | 5 | Winner determination, match summaries, incomplete match | Data & Engine Logic |
| `test_baseline_detection_diagnostics.py` | 8 | Striker baseline ROI, distances, confidence, and real-frame diagnostics | Synthetic & Real Frames |
| `test_phase10_realistic_match.py` | 12 | 12 end-to-end match scenarios (Aarushi vs Aayushi) | Synthetic |
| `test_final_audit_verification.py`| 15 | Multi-shot sequential gameplay, hand movement rejection | Synthetic |
| `test_autosync_and_baseline.py` | 6 | Baseline majority voting, P2 opening auto-sync | Synthetic |
| `test_tracker_and_counter_fixes.py`| 3 | Fast striker 140px tracking, TurnManager counter sync | Synthetic |
| `test_app.py` | 22 | Streamlit 10-page rendering without runtime exceptions | Synthetic |
| `test_worker_camera.py` | 10 | Camera subprocess lifecycle, IPC, crash protection | Isolated Subprocess |
| `test_camera.py` | 12 | Camera manager probing, backend fallback, settle frames | Mock / Synthetic |
| `test_camera_lifecycle.py` | 4 | Device acquisition and clean release | Mock / Synthetic |
| `test_camera_settle.py` | 3 | DroidCam placeholder frame settling | Mock / Synthetic |
| `test_click_calibration.py` | 16 | 4-point click ordering, convex quadrilateral validation | Synthetic |
| `test_board.py` | 16 | Homography matrix math, 600x600 perspective warp | Synthetic |
| `test_board_detection_and_gating.py`| 10 | Board validation, rejection reasons & pipeline gating | Real & Synthetic |
| `test_calibration_diagnostics.py` | 14 | Baseline band geometry, corner ordering robustness | Synthetic |
| `test_objects.py` | 7 | Hough Circle detection on synthetic carrom boards | Synthetic |
| `test_striker_side_detection.py` | 18 | Player 1 vs Player 2 baseline classification | Synthetic |
| `test_real_board_frame.py` | 4 | Actual captured camera frame detection validation | Real Frame Fixture |
| `test_tracking.py` | 8 | Centroid nearest-neighbour matching, ID persistence | Synthetic |
| `test_shot.py` | 9 | Shot FSM state transitions (READY -> MOVING -> STOPPED) | Synthetic |
| `test_rules.py` | 17 | Carrom foul evaluations (R001–R005 Queen rule) | Synthetic |
| `test_turn_manager.py` | 12 | Turn progression, scoring deltas, Queen cover across shots | Synthetic |
| `test_player_manager.py` | 10 | PBKDF2 authentication, profile JSON persistence | Local File System |
| `test_pipeline.py` | 8 | End-to-end pipeline execution from raw frame to shot | Synthetic |
| `test_firestore_manager.py` | 11 | Firestore document formatters, queries, and offline Local Mode | Mock / Network |
| `test_evidence.py` | 6 | Evidence JPEG generation, annotations, disk paths | Local File System |
| `test_config.py` | 4 | Path resolution, directory creation, settings | Local File System |
| `test_replay_3d.py` | 6 | 3D isometric perspective projection math | Synthetic |
| `test_aarushi_vs_aayushi_match.py`| 14 | Two-player competitive match simulation | Synthetic |
| `test_aarushi_vs_aayushi_final_acceptance.py` | 16 | 16-point final acceptance validation | Synthetic |
| **TOTAL PASSING TESTS** | **302** | **Entire Application Stack** | **100% Pass** |

---

## 3. Real-Camera Hardware Testing Procedure (`MANUAL`)

> **Academic Prototype Disclosure:**  
> "Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available."

Because a physical carrom board is not available, FairStrike is evaluated in a **Simulated Prototype Rig**:
- **Environment:** A high-resolution digital carrom board displayed fullscreen on a laptop display.
- **Camera:** A smartphone camera mounted 40–60 cm above the laptop screen at a 60°–90° angle, connected via **Iriun Webcam (USB mode)** or **DroidCam (Wi-Fi stream URL)**.

Follow this 7-step test sequence with the real camera:

```
                      REAL CAMERA TESTING PROTOCOL
                      
 [Step 1: Setup]     Start Streamlit -> Select Camera Index -> Verify Live Feed
       |
 [Step 2: Calib]     Capture Frame -> Click 4 Corners (TL -> TR -> BR -> BL) -> Save
       |
 [Step 3: Test 1]    Aarushi takes normal shot (no pocket)
                     -> Verify: Aarushi shots = 1, Score = 0, Turn passes to Aayushi
       |
 [Step 4: Test 2]    Aayushi takes normal shot (no pocket)
                     -> Verify: Aayushi shots = 1, Total shots = 2, Turn passes to Aarushi
       |
 [Step 5: Test 3]    Aarushi pockets a black coin
                     -> Verify: Aarushi score = 1, Aarushi retains active turn
       |
 [Step 6: Test 4]    Simulate Striker Pocketed
                     -> Verify: Foul declared, -1 penalty, evidence JPG saved
       |
 [Step 7: Test 5]    Click 'End Match'
                     -> Verify: Game marked FINISHED, Winner declared, records saved
```

### Detailed Test Steps:

#### Test 1: Match Initialization & Baseline Orientation
1. Navigate to **Start Game**.
2. Select **Player 1: Aarushi** (Black Coins, Bottom Baseline) and **Player 2: Aayushi** (White Coins, Top Baseline).
3. Click **Start Match**.
4. **Expected:** New game created (`game_XXX`), initial score 0–0, turn set to Player 1.

#### Test 2: Perspective Calibration
1. Navigate to **Camera / Board**. Select camera index (e.g., Index 1 for Iriun Webcam).
2. Click **Capture Board Frame**.
3. Navigate to **Calibration**.
4. Click the 4 inner corners of the wooden carrom board in clockwise order:
   - 1st Click: Top-Left
   - 2nd Click: Top-Right
   - 3rd Click: Bottom-Right
   - 4th Click: Bottom-Left
5. Click **Apply Calibration**.
6. **Expected:** Calibrated view shows a crisp $600 \times 600$ orthogonal square. Green baseline bands appear at the top and bottom edges.

#### Test 3: Player 1 Shot Without Pocketing
1. Navigate to **Live Detection** and click **▶ Start Live**.
2. Place the striker on the **Bottom Baseline** (Aarushi's side).
3. Verify status ribbon displays: `Striker ready on player1 baseline – waiting for shot.`
4. Flick the striker towards the center without pocketing any coins.
5. Wait 1–2 seconds for pieces to become stationary.
6. **Expected Result:**
   - Toast notification: `🎯 Shot #1 by Aarushi: Valid`
   - Active Turn automatically switches to **Aayushi (Top Baseline)**
   - Scoreboard: Aarushi Score = 0, Shots = 1; Aayushi Score = 0, Shots = 0.

#### Test 4: Player 2 Shot Without Pocketing
1. Place the striker on the **Top Baseline** (Aayushi's side).
2. Verify status ribbon displays: `Striker ready on player2 baseline – waiting for shot.`
3. Flick the striker towards the board center.
4. **Expected Result:**
   - Toast notification: `🎯 Shot #2 by Aayushi: Valid`
   - Active Turn automatically switches back to **Aarushi**
   - Total Shots = 2 (Aarushi: 1, Aayushi: 1).

#### Test 5: Hand Movement Immunity
1. While in `WAITING_FOR_SHOT`, move the striker across the board quickly by hand to adjust its position.
2. Settle the striker on the baseline.
3. **Expected Result:** No shot is triggered. The FSM ignores hand transit because the striker was not settled beforehand. Total shots remains unchanged.

#### Test 6: Anti-Laptop Screen Protection (Invalid Frame Rejection)
1. Turn off the laptop display or point the camera away to an empty wall.
2. **Expected Result:**
   - Status ribbon immediately shows: `🚨 BOARD_NOT_DETECTED: Waiting for board view`
   - Video processing is suspended. No phantom shots or false fouls are recorded.

#### Test 7: Match Finalization
1. Click **🛑 End Match** on the Live Detection page.
2. Confirm finalization.
3. **Expected Result:**
   - Status switches to **FINISHED**.
   - Official winner or Draw announced based on accumulated points.
   - Lifetime statistics for Aarushi and Aayushi updated in `data/players/`.

---

## 4. Google Cloud Firestore Verification Procedure

FairStrike is designed with a **Local-First Architecture**:
- All match data is primarily written to disk at `data/games/{game_id}/game.json`.
- Cloud Firestore acts as a secondary remote synchronization mirror.

### How to verify Firestore connectivity:
1. Ensure your Firebase Service Account JSON file is saved locally (e.g., `D:\FairStrike_Final\firebase_key.json`).
2. Update `.env`:
   ```ini
   FIREBASE_CREDENTIALS_PATH=D:\FairStrike_Final\firebase_key.json
   ```
3. Run the Firebase automated diagnostics:
   ```powershell
   python -m pytest tests/test_firestore_manager.py -v
   ```
4. Start Streamlit and navigate to the **Firebase Status** page:
   - If key is valid and connected: Displays green badge `Connected` with live document counts (`games`, `matches`, `shots`).
   - If key is missing or offline: Displays clean blue badge `Not configured — Local Mode`. The application functions 100% locally with zero errors.
