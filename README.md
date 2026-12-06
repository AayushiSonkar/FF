# FairStrike

FairStrike is a Python and Streamlit carrom umpiring application. It uses OpenCV and NumPy to calibrate a board image, detect and track coins and the striker, evaluate shot outcomes, and save game history and evidence locally. Firebase Cloud Firestore is an optional cloud sync target.

## Features

- Board calibration and live or uploaded image analysis
- Coin and striker detection, tracking, shot state handling, and foul evaluation
- Streamlit interface for match setup, results, evidence, and game history
- Local game records under `data/games/`
- Optional Firebase Admin SDK integration with Cloud Firestore

## Requirements

- Python 3.10 or newer
- Windows, macOS, or Linux
- A webcam or phone camera stream for live capture; uploaded board images can be used without a camera

## Install and run

From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run src/app/streamlit_app.py
```

On macOS or Linux, activate with `source .venv/bin/activate` and run the same `pip` and `streamlit` commands. Streamlit prints the local URL when the app starts (usually `http://localhost:8501`).

## Firebase / Cloud Firestore setup

Firebase is optional. Without Firebase credentials, FairStrike continues to use local game storage. To enable cloud sync:

1. Create or choose a project in the [Firebase Console](https://console.firebase.google.com/).
2. Create a Cloud Firestore database for that project.
3. In Google Cloud IAM, create a service account for the app and grant it the permissions needed to access Firestore (for example, **Cloud Datastore User**). Create and download a JSON key for that account.
4. Keep the downloaded key private and outside the repository. Do not commit it or paste its contents into issues, chat, or screenshots. The repository ignores common service-account key filenames.
5. Copy `.env.example` to `.env`, then set the values below. Keep `.env` out of version control.

```dotenv
FIREBASE_PROJECT_ID=your-lowercase-project-id
FIREBASE_CREDENTIALS_PATH=C:/secure/path/serviceAccountKey.json
FIRESTORE_COLLECTION=games
CAMERA_INDEX=0
```

`FIREBASE_CREDENTIALS_PATH` may be absolute or relative to the repository root. If omitted, the app checks for `serviceAccountKey.json` and `firebase-credentials.json` in the repository root. The project ID can be read from the service-account JSON if `FIREBASE_PROJECT_ID` is blank.

Restart the app after changing `.env`. In **Game History**, use **Connect to Firebase** and then the upload or sync controls. The connection check performs a temporary read/write/delete round trip in the `_diagnostics` collection, so the service account needs permission to create, read, and delete that test document. Match data is uploaded to the configured collection (default `games`) with `shots` and `fouls` subcollections. Player profiles use the `players` collection. Match collection helpers also support `matches`, `shots`, `fouls`, and `match_results` top-level collections.

Local game files remain available if the cloud is not configured or reachable. Cloud sync is not a backup for the local files; configure and protect your own Firebase project and credentials.

## Configuration and data

- `.env.example`: environment variable template
- `src/config.py`: project paths, camera setting, and Firebase configuration resolution
- `src/firebase/firestore_manager.py`: Firebase Admin SDK connection and Firestore operations
- `data/games/<game_id>/`: local game JSON, board images, and evidence
- `data/players/`: local player profiles

Do not store service-account keys, `.env` files, or private player data in a public repository.

## Useful commands

```powershell
# Check resolved project and Firebase configuration (does not connect to Firebase)
python -m src.config

# Inspect available camera backends/devices
python -m src.camera.camera_probe

# Run automated tests
python -m pytest tests/
```

The automated Firestore tests use test doubles and do not verify access to a live Firebase project. To check a real project, configure credentials and connect from the app.

## Project layout

```text
src/
  app/          Streamlit interface
  board/        Board capture, calibration, and validation
  camera/       Camera handling and diagnostics
  evidence/     Evidence generation
  firebase/     Firestore integration
  objects/      Coin and striker detection
  rules/        Foul evaluation
  shot/         Shot state handling
  tracking/     Object tracking
data/           Local games and player profiles
docs/           User, testing, and project documentation
tests/          Automated tests
```
