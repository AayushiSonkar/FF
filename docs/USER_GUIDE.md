# User Guide

> Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available.

## Start
```powershell
cd D:\FairStrike_Final
.\.venv\Scripts\Activate.ps1
python -m streamlit run src/app/streamlit_app.py
```

Activation ka alternative, jo PowerShell execution-policy issue se bachata hai:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py
```

## Before using a phone camera
FairStrike does not create the phone-to-PC connection. The phone camera software (for example the free DroidCam client) must first expose the phone as a Windows webcam. Check it in the Windows Camera app, then CLOSE the Windows Camera app so that only FairStrike uses the camera.
Optional diagnostic (shows which camera index and backend really delivers frames):
```powershell
python -m src.camera.camera_manager
```

## Steps in the app
1. **Start Game**: creates game_001, game_002, ... (old games are never overwritten).
2. **Camera/Board**
   - Detect Cameras: tests indices 0-4 and shows "Device opened" and "Frame received" separately.
   - Select Camera: choose the index you want (names are not shown because OpenCV cannot report them reliably).
   - Test Selected Camera: grabs one real frame and releases the camera.
   - Start Preview / Stop Camera: live preview. The camera is released when you stop, change page or press another button.
   - Capture Board Frame: saves a real frame; then Save Board Frame and Continue to Calibration.
   - Upload Frame / Image: use a screenshot or photo of the digital board if the camera does not work.
3. **Calibration**: Auto-detect board corners, or enter the 4 corners manually (TL, TR, BR, BL). Check the preview and press Apply calibration. You should see a square top-down board.
4. **Live Detection**: Start Live Detection uses the selected camera and the calibration. Stop Camera ends it.
5. **Shot Result / Foul Result / Evidence / Game History / Settings-About**: latest shot, rule outcomes with limitations, evidence images, saved games, configuration and limitations.

## Firebase / Firestore demo

Firestore integration code project ka part hai. Live cloud use ke liye apna Firebase project ID aur service-account JSON path `.env` mein set karein; key file project folder ke bahar rakhein. Game History page par **Connect to Firebase**, phir **Upload this game to Firestore** dabayein. Firebase console mein game summary aur `shots` / `fouls` subcollections check karein. Fake-client automated tests live Firebase ko verify nahi karte. Current workspace mein live credentials available nahi the, isliye live test pending hai; setup steps README mein hain.

## Common problems
- *No frame received*: close other apps that use the camera, make sure the phone app is connected and started, try another backend in "Backend (advanced)", run the diagnostic command above. If it still fails, use the upload option.
- *Board not found*: use manual corners.
- *Wrong detections*: improve lighting, reduce glare and screen moire, keep the camera steady, adjust radius values in `StrikerParams` / `CoinParams` for your digital board size.
- *Firebase: Not configured - Local Mode*: local JSON still works. To use the required Firestore integration, configure your own project ID and external service-account file as described in README, then connect and upload from Game History.
