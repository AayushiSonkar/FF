# FairStrike

**AI-Powered Real-Time Carrom Umpiring & Foul Detection System**
Final Year B.Tech CSE Project

> Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available.
> This is a prototype, not a production umpiring system. Real-world accuracy is not guaranteed and has not been measured.

## Problem statement
Carrom fouls (for example the striker going into a pocket) are judged by people and can be disputed. FairStrike explores whether a camera plus classical computer vision can detect the board, the striker and the coins, follow a shot, and apply a small set of clearly documented prototype rules.

## Objectives
- Capture frames from a laptop webcam or a phone exposed as a Windows webcam.
- Detect and calibrate the board (automatic detection with a manual-corner fallback).
- Detect and track the striker and coins with lightweight, CPU-friendly methods.
- Detect shots, apply prototype rules, produce VALID / FOUL, save evidence, keep game history.
- Store history locally and integrate with Firebase / Firestore when project credentials are configured (offline mode remains available).

## Features (implemented)
Camera scanning that checks real frame delivery, backend fallback (Media Foundation / DirectShow / default), board detection, manual corners, perspective calibration, striker and coin detection, centroid tracking, shot state machine, rule engine with 4 prototype rules, evidence images, local game history (JSON), Firestore integration and Streamlit UI.

## Pipeline
Camera -> frame capture -> board detection -> board selection (manual fallback) -> perspective calibration -> striker detection -> coin detection -> object tracking -> shot detection -> shot information -> rule engine -> foul detection -> evidence image -> result -> game history -> Firestore (if connected) -> Streamlit UI.

## Technology stack
Python 3.10.8, OpenCV, NumPy, Streamlit, Firebase Admin SDK / Firestore, python-dotenv, JSON, JPG/PNG and pytest. Firebase integration is part of the project; credentials and a live connection are deployment settings. Without them, local JSON history remains usable. Matplotlib is not used or listed as a project dependency. No deep learning is used.

## Folder structure

Active code and preserved historical material are both shown below. Historical scripts and backups are categorized under `archive/`; the app entry point is `src/app/streamlit_app.py`.

```
.
|-- src/                         active application package
|   |-- app/streamlit_app.py     Streamlit entry point and page orchestration
|   |-- board/                   capture, automatic/manual selection, calibration
|   |-- camera/                  OpenCV, backend scan and worker process
|   |-- objects/                 shared helpers, striker and coin detection
|   |-- tracking/                centroid tracker
|   |-- shot/                    shot state machine
|   |-- rules/                   prototype rule engine
|   |-- evidence/                annotated foul evidence images
|   |-- firebase/                Firebase Admin / Firestore integration
|   |-- config.py                environment and data paths
|   |-- game_manager.py          local game records
|   `-- pipeline.py              connects CV, rules, evidence and storage
|-- tests/                       maintained automated tests and one real-image fixture
|-- docs/                        architecture, testing, user and Hinglish code guides
|-- diagnostics/                 camera diagnostics, snapshots and preserved artifacts
|-- data/games/                  existing local game history and evidence
|-- docs/study/                  study pack, viva, presentation and practice material
|-- archive/                     preserved historical source, tests, scripts and backups
|-- project_backups/             verified pre-restructure ZIP; excluded from Git
|-- .venv/                       local Python environment (not moved)
|-- README.md, requirements.txt, pytest.ini
|-- .env.example, .gitignore
`-- local secrets                `.env` / service account stay untracked and are not included in source control

```

For responsibilities of each active Python module, see [docs/HINGLISH_CODE_GUIDE.md](docs/HINGLISH_CODE_GUIDE.md). Viva and practice material is in [docs/study/](docs/study/).

## Installation (Windows 11, PowerShell, project root)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to run
```powershell
python -m streamlit run src/app/streamlit_app.py
```

## Camera setup (important, read honestly)
FairStrike does **not** create the phone-to-PC connection. A phone camera app (for example the free DroidCam client) must first expose the phone as a Windows webcam. FairStrike then selects that webcam through OpenCV.

1. Check that the Windows Camera app shows the phone feed, then **close the Windows Camera app** (a camera can usually be used by one app at a time).
2. Run the diagnostic: `python -m src.camera.camera_manager`. It lists every camera index, every backend, whether the device **opened** and whether a **frame was received**.
3. In the app (Camera/Board page): Detect Cameras -> Select Camera -> Test Selected Camera -> Start Preview -> Capture Board Frame.

A camera is reported as working only after a real frame was received. On the development laptop, DroidCam (index 1) opened through Media Foundation but delivered no frames, and DirectShow could not open it. The code now tries several backends, sets an optional OpenCV Media Foundation option (`OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0`), and supports a network-stream URL. **Whether DroidCam delivers frames on a given laptop has not been confirmed by automated tests**; it depends on Windows/DroidCam/OpenCV compatibility. If it does not work, use the upload option with screenshots/photos of the digital board.

## Digital board testing method
No physical carrom board was available. Testing uses a digital/simulated board shown on the laptop screen and observed by a camera, plus screenshots/photos and synthetic images in automated tests.

## Calibration workflow
Capture or upload a frame -> Auto-detect board corners (or enter the 4 corners manually) -> check the preview -> Apply calibration. The corners are saved to `data/games/<game_id>/board_corners.json` and the top-down board to `board_calibrated.jpg`.

## Detection workflow
Calibrated board view (600 x 600) -> striker (circle candidates + filters + confidence) -> coins (circle candidates + colour classification) -> tracker -> shot detector -> rule engine.

## Foul detection (prototype rules)
| ID | Rule | Limitation |
|----|------|-----------|
| R001 | Striker pocketed | Occlusion near a pocket can look like pocketing |
| R002 | Invalid striker placement | Baseline zone is an approximation |
| R003 | Illegal shot state (movement never settled) | Jitter/noise can cause a timeout |
| R004 | Striker out of bounds (vanished at the edge, not at a pocket) | Hand/glare at the edge can look the same |

Each rule returns its name, PASS/FOUL/NOT_EVALUATED, a reason and evidence information. Rules can be disabled via `RuleEngine(disabled_rule_ids=[...])`. Official carrom rules (coin touch, due, queen cover, ...) are NOT implemented.

## Firebase / Firestore setup
Firebase/Firestore integration is part of FairStrike. A real Firebase project and service-account credential are needed for cloud use; the local JSON fallback is for offline development and does not count as live Firebase verification.

1. Create/use your own Firebase project and enable Firestore.
2. In the project settings, create a service-account key only if your institution permits it. Store the downloaded JSON **outside this project folder** in a private location; never paste its contents into chat, source files, or screenshots.
3. Copy `.env.example` to `.env` and set your own project ID and key path. Example format only (these are placeholders, not credentials):

   ```dotenv
   FIREBASE_PROJECT_ID=your-firebase-project-id
   FIREBASE_CREDENTIALS_PATH=C:/private/fairstrike/service-account.json
   FIRESTORE_COLLECTION=games
   ```

4. Keep `.env` and the key file untracked/private. In Game History, press **Connect to Firebase**, then **Upload this game to Firestore**. Check the Firebase console for the game document and `shots` / `fouls` subcollections.

The app reports only safe error types and does not print key contents. Automated tests use a fake Firestore client. No live Firebase connection or upload has been performed in this workspace.

## Testing
```powershell
python -m pytest -q
```
Pytest is configured to run maintained tests from `tests/`; dated backup tests are preserved but are not collected. See `docs/TESTING.md` for automated tests and manual hardware checks. See `docs/HINGLISH_CODE_GUIDE.md` for module explanations and viva preparation.

## Limitations
- Tested on synthetic images, a fake-camera test suite and a simulated/digital board; no physical board.
- Phone camera operation depends on Windows/DroidCam compatibility with OpenCV.
- Real-world accuracy is not guaranteed; lighting, camera angle, glare, screen moire and occlusion can break detection.
- Only a few prototype foul rules exist; shot detection uses simple motion thresholds, not physics.

## Future scope
Physical-board testing, more rules, better occlusion handling, a Windows-native capture path for stubborn virtual cameras, an optional learned detector if classical CV proves insufficient, evidence upload to cloud storage.
