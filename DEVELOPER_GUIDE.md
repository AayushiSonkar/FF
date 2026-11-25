# 🛠️ FairStrike – Comprehensive Developer & Contributor Guide

> **Project:** FairStrike – AI-Powered Real-Time Carrom Umpiring & Foul Detection System  
> **Repository Root:** `D:\FairStrike_Final`  
> **Python Version:** Python 3.10+  
> **Target Audience:** Software Developers, CV Engineers, Evaluators & Open-Source Contributors  

---

## 📌 1. Project Overview & Architecture Philosophy

FairStrike is an automated sports umpiring system designed for the tabletop game of Carrom. It solves the problem of subjective human umpiring by tracking pieces with overhead optical cameras, computing projective transformations, classifying piece colors, monitoring discrete shot lifecycles via a Finite State Machine (FSM), and enforcing international carrom rules mathematically.

### Key Engineering Decisions:
1. **Classical Computer Vision Only (No Deep Learning):**  
   All vision algorithms utilize Hough circle voting, Canny gradients, CIELAB luminance, and HSV chromatic masks. This guarantees $>30\text{ FPS}$ throughput on standard non-GPU laptop CPUs.
2. **Deterministic State Management:**  
   Every frame yields an immutable, authoritative `FrameResult`. Downstream components (turn manager, scoreboard, rule engine, UI) read from this single source of truth.
3. **Local-First with Cloud Synchronization:**  
   Disk JSON (`data/games/`) is the primary source of truth. Google Cloud Firestore syncs opportunistically; network outages or missing cloud keys never stop or corrupt local gameplay.
4. **Academic Prototype Testing Environment:**  
   "Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available."

---

## 🚀 2. Quickstart & Development Environment Setup

### 2.1 Prerequisites
- **Operating System:** Windows 10/11, macOS, or Ubuntu 20.04+
- **Python:** Python 3.10.x or 3.11.x (installed and available in `PATH`)
- **Git:** Git 2.30+
- **Camera (Optional for physical testing):** Overhead USB webcam or smartphone running DroidCam / Iriun Webcam

### 2.2 Installation Steps
```powershell
# 1. Clone repository and navigate to root
cd D:\FairStrike_Final

# 2. Create isolated virtual environment
python -m venv .venv

# 3. Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
# (For macOS / Linux: source .venv/bin/activate)

# 4. Upgrade pip and install locked dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2.3 Environment Variables Configuration
Copy `.env.example` to `.env` (or configure system variables):
```ini
# Camera Index: 0 for integrated laptop webcam, 1/2 for USB/DroidCam
CAMERA_INDEX=0

# Firebase / Firestore Cloud Storage (Optional)
# Leave blank to operate in 100% offline local-storage mode
FIREBASE_PROJECT_ID=
FIREBASE_CREDENTIALS_PATH=
FIRESTORE_COLLECTION=games
```

### 2.4 Running the Application
```powershell
# Launch the Streamlit dashboard
streamlit run src\app\streamlit_app.py
```
The browser will automatically open to `http://localhost:8501`.

---

## 📂 3. Directory Layout & Module Inventory

| Module / Package | Path | Responsibility |
|---|---|---|
| **Configuration** | `src/config.py` | Centralized paths, `.env` parsing, game directory getters |
| **Pipeline Orchestrator** | `src/pipeline.py` | Glues camera, calibration, detectors, tracking, and rules |
| **Game State Manager** | `src/game_manager.py` | `GameRecord` lifecycle, atomic JSON persistence, summaries |
| **Player Management** | `src/player_manager.py` | Local profiles, SHA-256 auth, lifetime stats |
| **Turn & Scoreboard** | `src/turn_manager.py` | Official turn progression, foul penalties, queen points |
| **Board Geometry** | `src/board/` | Homography calibration, 600x600 warping, baseline zones |
| **Hardware Ingestion** | `src/camera/` | DirectShow/MSMF camera probe, worker subprocess isolation |
| **Object Detectors** | `src/objects/` | Hough circle extraction, HSV/CIELAB color classification |
| **Motion Tracking** | `src/tracking/` | Centroid nearest-neighbour matching, velocity smoothing |
| **Shot State Machine** | `src/shot/` | `READY` $\rightarrow$ `STRIKER_MOVING` $\rightarrow$ `OBJECTS_MOVING` $\rightarrow$ `COMPLETE` |
| **Rule Engine** | `src/rules/` | Decoupled Strategy Pattern rules (R001–R005) |
| **Forensic Evidence** | `src/evidence/` | Annotated JPEG snapshot generator for fouls |
| **Cloud Firestore** | `src/firebase/` | Google Cloud Firestore bidirectional sync & ledger |
| **User Interface** | `src/app/` | 10-page Streamlit dashboard & live umpiring HUD |

---

## 🧪 4. Testing & Quality Assurance

FairStrike enforces strict regression testing. Every modification must pass the full 32-file suite:

```powershell
# Set Python module search path
$env:PYTHONPATH = "D:\FairStrike_Final"

# Run all 302 automated tests
.\.venv\Scripts\python.exe -m pytest tests/

# Run with verbose output and short traceback
.\.venv\Scripts\python.exe -m pytest -v --tb=short

# Run specific domain test suites
.\.venv\Scripts\python.exe -m pytest tests/test_turn_switching_lifecycle.py
.\.venv\Scripts\python.exe -m pytest tests/test_rules.py
.\.venv\Scripts\python.exe -m pytest tests/test_game_engine_features.py
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py
```

---

## 📐 5. How-To Developer Recipes

### 5.1 Recipe: Adding a New Foul Rule

Rules follow the **Strategy Pattern** via protocol `Rule` and abstract base `_BaseRule` in `src/rules/rule_engine.py`.

To add rule `R006` (e.g., "Striker Pocketed with Own Coin"):
1. Subclass `_BaseRule`:
   ```python
   class StrikerAndCoinPocketedRule(_BaseRule):
       rule_id = "R006"
       name = "Striker and coin pocketed simultaneously"
       description = "Striker and one or more coins were pocketed in the same shot."
       limitation = "Requires both striker disappearance near pocket and valid pocketed coins."

       def check(self, context: RuleContext) -> RuleOutcome:
           shot = context.shot
           striker_pocketed = not shot.striker_visible_at_end and shot.striker_end is not None
           has_coins = len(shot.pocketed_coins) > 0
           facts = {"striker_pocketed": striker_pocketed, "pocketed_coins": shot.pocketed_coins}

           if striker_pocketed and has_coins:
               return self._outcome(STATUS_FOUL, "Both striker and coin were pocketed in this shot.", facts)
           return self._outcome(STATUS_PASS, "No combined striker-coin foul detected.", facts)
   ```
2. Add instance to `default_rules()` or `all_rules()`:
   ```python
   def all_rules() -> List[Rule]:
       return default_rules() + [QueenNotCoveredRule(), StrikerAndCoinPocketedRule()]
   ```
3. Add unit test in `tests/test_rules.py`:
   ```python
   def test_r006_striker_and_coin_pocketed():
       engine = RuleEngine(all_rules())
       shot = make_shot(striker_visible_at_end=False, striker_end=(30.0, 575.0), pocketed_coins=["white"])
       verdict = engine.evaluate(RuleContext(shot))
       assert status_of(verdict, "R006") == STATUS_FOUL
   ```

### 5.2 Recipe: Adding a New Streamlit Navigation Page
1. Define page function in `src/app/streamlit_app.py`:
   ```python
   def page_my_new_feature() -> None:
       st.header("My Feature")
       st.caption("Description of new capability")
       # UI implementation...
   ```
2. Register in sidebar navigation options list:
   ```python
   PAGES = [
       "Home",
       "Start Game",
       "Camera & Board",
       "Calibration",
       "Live Detection",
       "Match Results",
       "History",
       "Evidence",
       "Statistics",
       "Settings",
       "My New Feature",  # <-- Added
   ]
   ```
3. Map in the page router `dispatch_page()`:
   ```python
   elif current_page == "My New Feature":
       page_my_new_feature()
   ```

---

## 🔒 6. Coding Standards & Best Practices

1. **Strict Type Annotations:** Use `from __future__ import annotations`, `typing.Optional`, `typing.List`, `typing.Dict`.
2. **Dataclasses for Data Transfer:** Use `@dataclass` or `@dataclass(frozen=True)` for all structured payloads (`FrameResult`, `ShotInfo`, `RuleOutcome`, `Verdict`, `TurnRecord`, `GameRecord`).
3. **No Bare Print Statements:** Use structured logging, Streamlit status widgets, or return informative outcome dataclasses.
4. **Never Commit Secrets:** `.env` and `serviceAccountKey.json` are strictly excluded in `.gitignore`.
5. **No Deep Learning Bloat:** Maintain CPU real-time execution (>30 FPS) with classical OpenCV and NumPy math.
