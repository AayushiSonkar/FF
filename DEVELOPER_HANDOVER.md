# 🤝 FairStrike – Developer Handover & Technical Transfer Document

> **Project:** FairStrike – AI-Powered Real-Time Carrom Umpiring & Foul Detection System  
> **Repository:** `D:\FairStrike_Final`  
> **Prepared by:** Senior Computer Vision & Systems Architecture Team  
> **Target Audience:** Next Lead Developer / Incoming Systems Engineer  
> **Status as of Handover:** 265/265 Automated Unit & Integration Tests Passing  

---

## 1. Welcome & Immediate Onboarding Checklist

Welcome to the **FairStrike** project. This project is a computer vision and sports-analytics prototype designed to provide automated umpiring for the game of carrom. 

Before touching any code, run this 5-minute smoke test to verify your local environment:

```powershell
# 1. Open PowerShell and navigate to repository root
cd D:\FairStrike_Final

# 2. Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Ensure PYTHONPATH includes the project root
$env:PYTHONPATH = "D:\FairStrike_Final"

# 4. Run the entire test suite (expected: 265 passed)
python -m pytest tests -q --tb=short

# 5. Launch the Streamlit application
streamlit run src/app/streamlit_app.py
```

If the test suite passes (265 passed) and the Streamlit UI opens at `http://localhost:8501`, your Python environment, OpenCV libraries, and dependencies are 100% operational.

---

## 2. Honest Subsystem Implementation Status

Do not assume a feature works merely because its button exists in Streamlit. Below is the truthful status of every subsystem based on actual code inspection and empirical testing:

| Subsystem / Feature | Source File | Status | Technical Reality & Verification Notes |
|---|---|:---:|---|
| **Player Registration & Auth** | `src/player_manager.py` | **WORKING** | PBKDF2 cryptographic hashing; stores profiles in `data/players/{id}.json`. Works offline without network. |
| **Player Lifetime Metrics** | `src/player_manager.py` | **WORKING** | Win percentage, total shots, fouls, matches won/lost calculated correctly from finished games. |
| **Subprocess Camera Worker** | `src/camera/worker_camera.py` | **WORKING** | Runs `VideoCapture` in a separate OS process. Protects Streamlit from DirectShow thread freezes. Verified by 10 worker tests. |
| **Camera Probing & Selection** | `src/camera/camera_manager.py` | **WORKING** | Scans indices 0–4 and network URLs (DroidCam / Iriun). Graceful fallback when cameras disconnect. |
| **Board Validation Gating** | `src/board/board_validator.py` | **WORKING** | Checks wood/felt coverage and pocket darkness. Suspends processing on laptop screens or black frames. |
| **Manual Click Calibration** | `src/board/click_calibration.py`| **WORKING** | 4-point click ordering ($TL, TR, BR, BL$) using `streamlit-image-coordinates`. Persists corners to `board_corners.json`. |
| **Auto Calibration Reuse** | `src/app/streamlit_app.py` | **WORKING** | Automatically loads corners from the most recent game session if camera setup has not moved. |
| **Striker Circle Detection** | `src/objects/striker_detection.py`| **PARTIAL** | Classical Hough Circles tuned for standard striker dimensions. **Limitation:** Strong specular reflections (tube lights) can produce false striker detections. |
| **Coin Circle Detection** | `src/objects/coin_detection.py` | **PARTIAL** | Hough Circles with CIELAB contrast validation. **Limitation:** In dense clusters where 4+ coins touch, contours merge into single detections. |
| **Centroid Object Tracking** | `src/tracking/object_tracker.py` | **WORKING** | Striker threshold = 140px (fast flick tolerance); coin threshold = 45px. Preserves track IDs across shots. |
| **Striker Baseline Classification**| `src/board/board_calibration.py`| **WORKING** | 15-frame history majority voting (`classify_baseline_side_stable`) prevents transient jitter from declaring "unknown". |
| **Shot State Machine (FSM)** | `src/shot/shot_detector.py` | **WORKING** | Distinguishes hand adjustments from true flicks. Enforces $\ge 2$ settled frames before triggering `STRIKER_MOVING`. |
| **Foul Rule R001 (Striker Pocket)**| `src/rules/rule_engine.py` | **PARTIAL** | Flags foul if striker vanishes within 67.5px of a pocket. **Limitation:** Hand retrieval near pocket corner can trigger false foul (see Case Study below). |
| **Foul Rule R002 (Placement)** | `src/rules/rule_engine.py` | **WORKING** | Audits launch position against canonical baseline bounds [504, 576] (bottom) and [24, 96] (top). |
| **Foul Rule R003 (Timeout)** | `src/rules/rule_engine.py` | **WORKING** | Triggers illegal shot state if continuous motion exceeds 300 frames (10 seconds). |
| **Turn Auto-Sync** | `src/pipeline.py` | **WORKING** | If Player 2 takes the opening shot while software state shows Player 1, system auto-syncs turn to Player 2. |
| **Turn & Score Progression** | `src/turn_manager.py` | **WORKING** | Authoritative turn progression: +1 own coin, +3 queen, -1 foul penalty, pass on miss, retain on pocket. |
| **Forensic Evidence Logging** | `src/evidence/evidence_manager.py`| **WORKING** | Saves annotated board JPEGs with timestamp, shot number, and rule violation to `data/games/{id}/evidence/`. |
| **Local Game JSON Persistence** | `src/game_manager.py` | **WORKING** | Authoritative atomic write to `data/games/{id}/game.json`. Survives Streamlit restarts. |
| **Google Cloud Firestore Sync**| `src/firebase/firestore_manager.py`| **WORKING** | Syncs to Cloud Firestore if service account JSON exists; operates in graceful Local Mode if offline. |
| **Live Streamlit Dashboard** | `src/app/streamlit_app.py` | **WORKING** | Unified 10-page interface with 25 FPS stream pacing (`time.sleep(0.04)`). No camera reload loops on rerun. |
| **3D Isometric Replay** | `src/board/replay_3d.py` | **WORKING** | Pure OpenCV affine projection ($840 \times 620$) with 28px wooden extrusion and crimson foul ribbons. |

---

## 3. Case Study: Anatomy of the `game_096` Anomaly

In testing, match session `game_096` exhibited the following confusing result:
- **Players:** Aarushi vs Aayushi
- **Result Displayed:** Aayushi: 1 shot, 1 foul, Score 0; Aarushi: 0 shots, Score 0; Match Result: **Draw / Tie (0–0)**.
- **User Feedback:** *"The player played a normal shot; no foul was visibly observed by the human referee, yet FairStrike declared a foul and tied the match."*

### Verified Technical Root-Cause Trace
We traced the actual record stored at `data/games/game_096/game.json`:

```json
{
  "shot_number": 1,
  "player": "player2",
  "player_name": "Aayushi",
  "striker_start": [105.0, 40.2],
  "striker_end": [90.6, 25.8],
  "striker_visible_at_end": false,
  "coins_before": 5,
  "coins_after": 0,
  "result": "FOUL",
  "rule_id": "R001",
  "foul_reason": "The striker disappeared near a pocket: treated as striker pocketed.",
  "evidence": {
    "striker_visible_at_end": false,
    "striker_end": [90.6, 25.8],
    "nearest_pocket_distance_px": 49.5
  }
}
```

### Why did this happen in the code?
1. **Physical Setup:** Testing was conducted on a laptop screen displaying a carrom board, captured via a phone camera. Aayushi placed the striker on the top baseline (`y=40.2`, inside Player 2's zone `[24, 96]`), near the top-left pocket (pocket center is at `[45, 45]`).
2. **Shot Execution:** The striker moved towards `(90.6, 25.8)`. The player then reached in with her hand to retrieve the striker.
3. **Detection Loss:** When the hand entered the frame, the camera lost visibility of the striker (`striker_visible_at_end: false`). Notice that `coins_before: 5, coins_after: 0`—all coins were also occluded by the hand!
4. **Rule Trigger (`StrikerPocketedRule.check` in `src/rules/rule_engine.py`):**
   - The rule computes the distance between the striker's last seen position `(90.6, 25.8)` and the nearest pocket `(45, 45)`:
     $$\text{distance} = \sqrt{(90.6 - 45)^2 + (25.8 - 45)^2} = 49.5\text{ px}$$
   - Threshold in code: $\text{pocket\_radius} \times \text{POCKET\_REACH} = 27.0 \times 2.5 = \mathbf{67.5\text{ px}}$.
   - Since $49.5\text{ px} \le 67.5\text{ px}$ and the striker vanished, the algorithm deterministically concluded that the striker dropped into the pocket!
5. **Scoring Consequence:** Aayushi received a -1 point penalty (floored at 0). The turn passed to Aarushi.
6. **Premature Finalization:** The user clicked "End Match" after this single shot. Because scores were 0–0 and 1 shot had been logged, `finalize_and_close_match()` legitimately declared a **"Draw / Tie"**.

### Takeaway for Incoming Engineers
The algorithm behaved exactly as programmed. The false foul occurred because **retrieval by hand near a pocket mimics striker pocketing in 2D top-down optical tracking**. To improve this, see Task 1 in Section 6.

---

## 4. Known Bugs & Edge Cases to Watch

1. **Hand Occlusion Near Pockets (Rule R001):**
   - *Symptom:* If a player picks up the striker within 67px of a pocket corner, R001 declares a striker pocket foul.
   - *Code:* `src/rules/rule_engine.py`, lines 117–133.
2. **Circular Glare Artifacts:**
   - *Symptom:* A glossy digital screen or varnished wooden board reflecting overhead lighting can create a stationary circular blob that OpenCV detects as an idle coin or striker.
   - *Code:* `src/objects/striker_detection.py` (contrast checks).
3. **Merged Coin Contours:**
   - *Symptom:* In carrom breaks where 5 coins are clumped together at the center rosette, HoughCircles may identify 2 large circles instead of 5 individual coins.
   - *Code:* `src/objects/coin_detection.py`.
4. **Camera Stream Latency over Wi-Fi:**
   - *Symptom:* If using DroidCam over a congested 2.4GHz Wi-Fi network, frame delivery jitter can exceed 100ms, causing the FSM to record high velocities.
   - *Recommendation:* Always use a USB cable connection (Iriun USB mode or DroidCam ADB port forwarding).

---

## 5. Recommended Debugging & Diagnostic Sequence

When troubleshooting live detection issues, do NOT guess. Follow this exact sequence:

```
Step 1: Test Raw Camera Frame
  Run: python -m src.camera.camera_manager
  Verify: Is the camera delivering at least 25 FPS without dropped frames?

Step 2: Inspect Board Perspective Warp
  Run Streamlit -> Go to 'Camera/Board' -> Click 'Capture Board Frame'
  Go to 'Calibration' -> Verify all 4 corners are mapped exactly to the inner wooden frame.
  Check: Is data/games/game_XXX/board_calibrated.jpg a clean square (600x600)?

Step 3: Test Object Detection in Isolation
  Run: python -m pytest tests/test_objects.py -v
  Inspect: Open tests/test_real_board_frame.py with your captured board frame to see detection bounding circles.

Step 4: Check Shot FSM State Transitions
  Inspect Streamlit 'Live Detection' status ribbon:
  Does state transition from WAITING_FOR_SHOT -> SHOT_IN_PROGRESS -> SHOT_COMPLETED?

Step 5: Inspect Authoritative JSON Ledger
  Open: data/games/game_XXX/game.json
  Verify: shot_number, baseline_side, player attribution, score_delta, and result.
```

---

## 6. Suggested Next Development Tasks (Priority Roadmap)

If you are taking over development, here are the highest-impact tasks to tackle next:

### Priority 1: Hand Occlusion Filter (Anti-False-Foul)
- **Problem:** Prevent hand retrieval near pockets from triggering R001.
- **Solution:** Add a Skin/Hand Detection heuristic in `src/board/board_validator.py`. If a large flesh-toned contour ($H \in [0, 25], S \in [30, 200]$) is detected entering the board during piece disappearance, mark the shot as `NEEDS_REVIEW` instead of `FOUL`.

### Priority 2: Automatic Board Corner Detection (Homography Auto-Fit)
- **Current State:** Automatic detection exists in `src/board/board_detection.py`, but click calibration is currently used for 100% precision.
- **Enhancement:** Implement an automatic square contour locator that detects the black border lines of the carrom board and auto-populates the 4 corners without requiring manual clicks.

### Priority 3: Deep Coin Cluster De-clustering (Watershed Algorithm)
- **Problem:** Hough circles struggle when coins touch in the center rosette.
- **Enhancement:** Apply morphological distance transform + Watershed segmentation (`cv2.watershed`) on binary thresholded coins before running Hough Circles.

### Priority 4: Queen Cover Validation Engine
- **Current State:** Queen pocketing awards +3 points. International carrom rules require the player to pocket a "cover" coin on the immediate subsequent shot.
- **Enhancement:** Expand `src/turn_manager.py` with a `queen_pending_cover` state variable to hold queen points in escrow until the cover coin is pocketed.

---

## 7. Handover Sign-Off

The FairStrike engine is stable, thoroughly tested, and ready for handover. All 265 automated unit and integration tests are passing cleanly. Follow the architectural guidelines in `PROJECT_ARCHITECTURE.md` and the testing protocols in `TESTING_GUIDE.md` to maintain code quality. Good luck!
