# 🎯 FAIRSTRIKE
### AI-Powered Real-Time Carrom Umpiring & Foul Detection System

> **Final-Year B.Tech Computer Science & Engineering (CSE) Capstone Project**  
> *Developed with Classical Computer Vision (OpenCV), NumPy, Streamlit & Google Cloud Firestore*

---

## 📌 Executive Summary

**FairStrike** is an intelligent, automated sports-umpiring system designed for the game of Carrom. By leveraging overhead optical camera feeds and classical computer vision algorithms, FairStrike eliminates human umpire subjectivity, detects board state transformations, tracks real-time motion trajectories of coins and the striker, audits discrete shot life-cycles via a Finite State Machine (FSM), evaluates automated foul rules (R001–R004), captures timestamped annotated forensic evidence, and presents an interactive 3D isometric replay arena.

The entire core vision and 3D rendering pipeline is built on **pure mathematical projective geometry and classical image processing (OpenCV + NumPy)**, guaranteeing high execution performance (>30 FPS) on standard CPU hardware (Intel Core i3 laptops) without requiring expensive dedicated GPUs or heavy deep learning models.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Overhead Camera Feed\n(Webcam / DroidCam Phone Stream)"] --> B["Subprocess Camera Worker\n(OS-Level Process Isolation)"]
    B --> C["Board Calibration & Homography\n(cv2.warpPerspective to 600x600 Top-Down View)"]
    C --> D["Feature Extraction & Detection\n(Hough Circles, Edge Support, HSV/CIELAB Color)"]
    D --> E["Duplicate Suppression & Filtering\n(Non-Maximum Suppression, Marker Rejection)"]
    E --> F["Centroid Object Tracker\n(Nearest-Neighbour Matching + Velocity Smoothing)"]
    F --> G["Shot State Machine (FSM)\n(READY -> STRIKER_MOVING -> OBJECTS_MOVING -> COMPLETE)"]
    G --> H["Computational Rule Engine\n(R001 Pocketed, R002 Placement, R003 Timeout, R004 Out-of-Bounds)"]
    H --> I["Decision & Forensic Evidence Generation\n(Annotated Frame Saved to data/games/game_XXX/evidence/)"]
    I --> J["Streamlit Dashboard & 3D Isometric Replay\n(10 Unified Pages + Pure OpenCV 3D Homography View)"]
    I --> K["Cloud Database Persistence\n(Google Cloud Firestore: games -> shots -> fouls)"]
```

---

## ⚡ Core Technical Capabilities

1. **Subprocess Camera Worker (Process Isolation):**
   Runs the video capture loop in an independent child process (`worker_camera.py`) to prevent camera driver hangs or DirectShow/MSMF thread locks from freezing the Streamlit UI.
2. **Perspective Homography Calibration:**
   Maps perspective-distorted trapezoidal camera frames into a normalized $600 \times 600$ orthogonal board plane with sub-pixel click calibration.
3. **Robust Circular Detection (OpenCV HoughCircles):**
   Extracts coin candidates using Canny edge gradients and circular voting. Enhanced with:
   - **Edge-support verification:** Computes perimeter hit ratios to filter out weak gradients.
   - **CIELAB contrast validation:** Distinguishes physical coins from flat printed wooden markings.
   - **HSV desaturation drop:** Differentiates white coins from wood background variations.
   - **Single-Queen domain rule:** Filters out printed baseline red circles.
4. **Centroid-Based Tracking:**
   Greedy nearest-neighbour tracking with isolated groups (`striker` vs `coin`), velocity smoothing via exponential moving average, and 30-frame temporal history buffers.
5. **Shot Detection State Machine (FSM):**
   Distinguishes real strikes from idle hand adjustments, tracks displaced coin IDs, and triggers settlement evaluations.
6. **Decoupled Rule Engine (R001–R004):**
   - **R001 (Striker Pocketed):** Evaluates terminal disappearance distance against pocket radii.
   - **R002 (Invalid Striker Placement):** Audits pre-shot launch coordinates against geometric baseline bands.
   - **R003 (Illegal Shot State):** Catches motion timeouts (>300 frames) caused by continuous lighting flicker.
   - **R004 (Striker Out of Bounds):** Catches off-board jumps near perimeter borders.
7. **Pure OpenCV 3D Isometric Replay:**
   Mathematically projects 2D top-down coordinates into an isometric 3D slanted plane ($840 \times 620$) with 28px wooden extrusion, 3D cylindrical coin discs, specular highlights, and crimson-red foul trajectory ribbons.
8. **Local-First Architecture with Firestore Fallback:**
   Saves complete game records and forensic JPGs locally on disk. Automatically uploads to Firestore if credentials exist, operating in graceful offline mode otherwise.
9. **Player Management & Cryptographic Authentication:**
   Secure local profile creation utilizing SHA-256 password hashing (never plaintext), customizable avatar badges, and persistent lifetime stats (win rates, matches won/lost, total shots, and foul frequencies).
10. **Live Match Management & Turn Scoreboard:**
    Real-time turn tracking with automated turn rotation on foul detection, manual in-match score adjustments, and official match finalization with lifetime leaderboard indexing.

---

## 🛠️ Technology Stack

| Component | Technology | Version | Purpose |
|---|---|:---:|---|
| **Core Language** | Python | 3.10+ | Primary application runtime |
| **Computer Vision** | OpenCV (`opencv-python`) | 4.10.0.84 | Hough transforms, Canny edge, Homography, Color spaces |
| **Array & Vector Math** | NumPy | 1.26.4 | Distance matrices, projective transformations, stats |
| **Interactive Dashboard** | Streamlit | 1.39.0 | Web interface, telemetry widgets, responsive UI |
| **Coordinate Picker** | Streamlit-Image-Coordinates | 0.1.9 | In-browser 4-corner board click registration |
| **Cloud Database** | Firebase Admin SDK | 6.5.0 | Google Cloud Firestore document sync |
| **Environment Config** | Python-Dotenv | 1.0.1 | `.env` path and camera configuration |
| **Testing** | Pytest | 8.3.3 | Automated regression and mock testing |

---

## 📂 Project Directory Structure

```
D:\FairStrike_Final\
├── .env.example                 # Configuration template for Firebase & camera
├── .gitignore                   # Excludes venv, keys, and game binary data
├── pytest.ini                   # Pytest test discovery settings
├── requirements.txt             # Locked project dependencies
├── README.md                    # Project documentation (this file)
│
├── src/                         # Source Code Root
│   ├── config.py                # Centralized paths and settings
│   ├── pipeline.py              # Full end-to-end vision pipeline orchestrator
│   ├── game_manager.py          # Game sessions (game_001, etc.) & JSON serialization
│   ├── player_manager.py        # Player profiles, SHA-256 auth & lifetime metrics
│   │
│   ├── app/
│   │   └── streamlit_app.py     # 10-page Streamlit Dashboard & UI
│   │
│   ├── board/
│   │   ├── board_detection.py   # Automatic wood & edge board detector
│   │   ├── board_calibration.py # Homography warp & baseline geometry
│   │   ├── board_selection.py   # Coordinate validation & JSON save/load
│   │   ├── board_capture.py     # High-resolution image capture
│   │   ├── click_calibration.py # 4-corner interactive calibration & diagnostics
│   │   └── replay_3d.py         # Pure OpenCV 3D Isometric Replay Engine
│   │
│   ├── camera/
│   │   ├── phone_camera.py      # Low-level multi-backend video capture
│   │   ├── camera_manager.py    # Camera probing, lifecycle & settle delay
│   │   ├── worker_camera.py     # Subprocess camera worker for OS isolation
│   │   └── camera_probe.py      # Standalone diagnostic diagnostic script
│   │
│   ├── objects/
│   │   ├── detection_common.py  # HoughCircles, edge support, HSV & CIELAB contrast
│   │   ├── coin_detection.py    # White, black, and queen classification & NMS
│   │   └── striker_detection.py # Striker detection with temporal tracking bonus
│   │
│   ├── tracking/
│   │   └── object_tracker.py    # Centroid nearest-neighbour tracker & velocity
│   │
│   ├── shot/
│   │   └── shot_detector.py     # FSM state machine (READY, MOVING, COMPLETE)
│   │
│   ├── rules/
│   │   └── rule_engine.py       # Strategy-pattern foul rules (R001–R004)
│   │
│   ├── evidence/
│   │   └── evidence_manager.py  # Timestamped annotated forensic evidence generator
│   │
│   └── firebase/
│       └── firestore_manager.py # Firestore document schema & offline fallback
│
├── data/games/                  # Local game records (game_001 to game_060)
├── tests/                       # Unit and integration test suite
└── docs/                        # Architecture, user guides & viva study packs
```

---

## 🚀 Setup & Execution Guide

### 1. Prerequisites
- Windows 10/11 (or Linux/macOS)
- Python 3.10 or 3.11
- Overhead USB Webcam OR a Smartphone connected via DroidCam / Iriun Webcam

### 2. Environment Setup
```powershell
# Navigate to project directory
cd D:\FairStrike_Final

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Verify dependencies
pip install -r requirements.txt
```

### 3. Run the FairStrike Application
```powershell
streamlit run src\app\streamlit_app.py
```
Open your browser at `http://localhost:8501`.

---

## 🖥️ Navigation Pages Guide

FairStrike provides a streamlined 10-page workflow:

1. **🏠 Home Dashboard:** System overview, match statistics, quick-start workflow.
2. **🎮 Game Setup:** Initializes a new match session (`game_001`, `game_002`, etc.) without overwriting prior data.
3. **📷 Camera / Board:** Detects connected cameras across DirectShow/MSMF/FFmpeg backends, supports DroidCam IP URLs, captures or uploads calibration frames.
4. **📐 Calibration:** Interactive 4-corner click calibration, auto-detect assistance, calibration quality report (green background percentage, resolution scale), and coin color sampling.
5. **🎯 Live Detection:** Real-time visual board stream with color-coded bounding circles, striker status, and live shot state.
6. **⚖️ Results:** Unified umpiring page featuring:
   - **Umpire Verdict:** VALID / FOUL status banner, violation reason, evidence facts, and rulebook limitations.
   - **Shot Telemetry:** Duration (frames), max striker speed (px/fr), displaced coin count, and launch/rest coordinates.
7. **🖼️ Evidence:** Forensic image gallery displaying annotated snapshots generated during foul shots.
8. **📜 History:** Browse past matches stored on local disk and sync records to Cloud Firestore.
9. **⚙️ Settings:** Configuration display, hardware camera index, and engineering limitations.
10. **🧊 Optional 3D Replay:** Isometric 3D arena rendering with extruded wood borders, cylindrical coin discs, and 3D foul motion ribbons.

---

## ⚖️ Implemented Umpiring Rules (R001–R005)

| Rule ID | Rule Name | Trigger Condition | Real-World Limitation |
|---|---|---|---|
| **R001** | Striker Pocketed | Striker disappears and last seen within $2.5 \times R_{\text{pocket}}$ ($67.5\text{ px}$) of any pocket. | Striker hidden by a player's hand near a pocket can mimic pocketing. |
| **R002** | Invalid Striker Placement | Striker launch center outside the $4\% - 16\%$ baseline band before shot initiation. | Sensitive to perspective calibration alignment; hand occlusion at start yields `striker_start_unknown`. |
| **R003** | Illegal Shot State | Motion fails to settle within 300 frames (~10 seconds). | Ambient lighting flicker or moving room shadows can cause timeouts. |
| **R004** | Striker Out of Bounds | Striker disappears near the board edge ($\le 6\%$) away from pockets. | Hand or light glare near the edge can mimic an off-board jump. |
| **R005** | Queen Not Covered (Prototype) | Queen pocketed without covering coin in same shot. Flagged as `NEEDS_REVIEW`. | Multi-shot cover tracking requires umpire confirmation in prototype. |

---

## 📊 Empirical Ground-Truth Validation Benchmarks

Validation was conducted on diverse real-world and digital calibrated boards:

| Scenario | Board Condition | Striker | Queen | Total Detected | Outcome |
|---|---|:---:|:---:|:---:|:---:|
| **Scenario 1 (`game_060`)** | "Popular Carrom" Photo (Center cluster + 8 red markers) | **Found** ✅ | **1** ✅ | **11** (Cluster coins) | **Clean (0 Warnings)** |
| **Scenario 2 (`game_045`)** | Digital App Mid-Game (Sparse layout) | **Found** ✅ | **1** ✅ | **6** | **Clean (0 Warnings)** |
| **Scenario 3 (`game_014`)** | Mobile Screen (Floral center + scattered coins) | **Found** ✅ | **1** ✅ | **13** | **Clean (0 Warnings)** |

*Zero fake accuracy claims: Results represent actual measured object counts.*

---

## 📚 Developer Handover & Documentation Index

Comprehensive documentation has been prepared for developers, users, and examiners:

- **[PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md):** 17-stage end-to-end pipeline data flow, module inventory, architecture diagrams, and design principles.
- **[DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md):** Full setup, virtual environment, dependencies, coding standards, and step-by-step instructions for adding rules.
- **[TESTING_GUIDE.md](TESTING_GUIDE.md):** Complete test inventory (32 suites, **302 passing tests**), automated test commands, and live camera testing protocols.
- **[USER_GUIDE.md](USER_GUIDE.md):** End-user operational manual covering match setup, calibration, live umpiring, scoreboard management, and results export.
- **[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md):** Explicit documentation of computer vision limitations, prototype constraints, and hardware assumptions.
- **[FAIRSTRIKE_VIVA_MASTER_GUIDE.md](FAIRSTRIKE_VIVA_MASTER_GUIDE.md):** Complete viva examination preparation guide, defense scripts, and top technical questions.

---

## 🧪 Testing Suite Execution

The project features a suite of **302 automated unit, integration, and end-to-end tests** (100% pass rate) covering computer vision, tracking, foul evaluation, turn management, and the Streamlit dashboard:

```powershell
# Run the entire test suite (302 passing tests)
$env:PYTHONPATH='D:\FairStrike_Final'
.\.venv\Scripts\python.exe -m pytest tests/

# Run the turn switching lifecycle acceptance tests (6 camera scenarios)
.\.venv\Scripts\python.exe -m pytest tests/test_turn_switching_lifecycle.py -v

# Run the game engine winner and summary tests
.\.venv\Scripts\python.exe -m pytest tests/test_game_engine_features.py -v

# Run the striker baseline detection and diagnostics test suite
.\.venv\Scripts\python.exe -m pytest tests/test_baseline_detection_diagnostics.py

# Run the rule engine test suite (R001–R005)
.\.venv\Scripts\python.exe -m pytest tests/test_rules.py

# Run realistic full-match simulation tests (Aarushi vs Aayushi)
.\.venv\Scripts\python.exe -m pytest tests/test_phase10_realistic_match.py
```

> **Note on Testing Environments:**  
> "Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available." Automated Pytest tests run against synthetic frames and captured digital carrom matrices. Testing with physical hardware and phone cameras requires interactive human play following the manual test protocol described in [TESTING_GUIDE.md](TESTING_GUIDE.md).

---

## 🔒 Security & Cloud Privacy

- **Zero Credential Exposure:** Private keys and service account JSONs are strictly excluded via `.gitignore`.
- **Graceful Local Mode:** In the absence of `.env` cloud credentials or a valid Firebase service account JSON, the system functions seamlessly in offline local mode. All match records and forensic images are saved to `data/games/` and player profiles to `data/players/`.
- **Zero-Blob Database Policy:** Heavy binary images remain on local disk; only lightweight string references are stored in Firestore.

---

## ⚠️ Known Academic & Prototype Limitations

1. **Digital / Simulated Screen Testing:** Prototype testing is conducted using a simulated/digital carrom-board environment displayed on a laptop screen and captured through a phone camera (DroidCam / Iriun) due to the unavailability of a physical wooden carrom board.
2. **Hand Occlusion Near Pockets (Case Study: `game_096`):** When a player quickly retrieves a striker near a pocket with their hand, the sudden occlusion can cause the striker to disappear near the pocket zone ($< 67.5\text{ px}$), deterministically triggering an R001 Striker Pocketed foul.
3. **Center Cluster Occlusion:** In tight center coin clusters, overlapping coins (>50%) hide circular edge perimeters, leading to partial candidate detection.
4. **Fixed-Angle Overhead Geometry:** Single 2D overhead camera cannot measure sub-millimeter baseline circle touching ("cut foul") or track player elbow fouls.
5. **Lighting Sensitivity:** Direct specular sunlight or extreme yellow/blue room lighting shifts HSV color values, requiring the user to sample color references via the Calibration UI.

---

## 🎓 Academic Viva & Presentation Notes

For comprehensive viva preparation, examiners' frequently asked questions (Top 10 technical concepts with 6-point explanations, demo script, and defense answers), refer to:
- [`FAIRSTRIKE_VIVA_MASTER_GUIDE.md`](FAIRSTRIKE_VIVA_MASTER_GUIDE.md)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/study/VIVA_QA.md`](docs/study/VIVA_QA.md)

---

## 👥 Authors & Acknowledgments

- **Student / Developer:** Final-Year B.Tech Computer Science & Engineering Student(AAYUSHI SONKAR)
- **Mentorship & Guidance:** Senior Computer Vision & Software Architecture Lead
- **Project Repository:** D:\FairStrike_Final
