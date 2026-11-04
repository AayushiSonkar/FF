# Safe demo guide

## Demo se pehle

1. Project root `D:\FairStrike_Final` mein terminal kholo. `.\.venv\Scripts\python.exe` se run karo; activation zaroori nahi.
2. Charger/browser tab ready rakho. Windows Camera, Teams, OBS jaise camera users band karo. Phone camera use karni ho to phone-to-webcam app pehle connected ho.
3. Demo file `tests\data\real_board_frame_game014.png` available hai; live camera fail ho to upload/image workflow dikhao. Yeh digital-board example hai, physical-board proof nahi.
4. App start: ` .\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py` (leading space nahi). Browser URL terminal mein aayega.
5. Firebase ko demo dependency na banao. “Local Mode” expected hai jab credentials configured nahi.

## Safe flow

Home par scope/limitation dikhao -> Start Game -> Camera/Board mein upload ya capture -> corners auto-detect; fail ho to manual/click fallback -> preview mein board orientation verify -> Apply Calibration -> calibrated board par detections inspect -> Shot/Foul Result aur Evidence/History pages dikhayein. Real shot event demo karna uncertain ho sakta hai; pre-existing saved game/evidence ko example bol kar dikhana, naye live result ka daawa na karna. Panel ko har screen par result ko prototype output ke roop mein batayein.

## Common errors and fixes

- **PowerShell activation policy:** activation skip karke `\.venv\Scripts\python.exe -m ...` use karein.
- **`No module named streamlit/cv2`:** correct project venv use ho rahi hai check karein; demo se pehle environment verify karein. Install internet/permission chahiye ho sakta hai; last-minute dependency install risky.
- **Port 8501 busy:** Streamlit terminal mein alternate local URL/port deta hai; wahi kholein.
- **Camera open but no frame:** Windows Camera/other app band, phone feed running, backend scan/diagnostic; otherwise upload flow.
- **Board not detected:** four outer board corners manual set karein, order TL -> TR -> BR -> BL, preview dekhein.
- **Wrong/zero objects:** focus/lighting/glare/moire check, warp/corner order verify. Confidence score ko accuracy na bolen.
- **Camera locked after action:** app Stop Camera/page flow se release; dusre camera apps band karke app rerun. Camera driver can be machine-specific.
- **Firebase local-mode/error:** expected without private config; local history use karein, secrets/key screen par na dikhayein.
- **Evidence path absent:** evidence foul par hi generate hoti hai; valid shot ke baad file na hona normal ho sakta hai.

## Backup plan

Board PNG upload demo + existing `data/games/game_034`/`game_035`/`game_038` records and available evidence inspect karein. If app/UI fails, explain architecture with this prep and `docs/ARCHITECTURE.md`, open `src/pipeline.py` + `src/rules/rule_engine.py`, and show maintained tests as logic evidence (only if already installed and time permits). Backup ZIP exists at `project_backups/FairStrike_before_restructure_20261020_214722.zip`; no need to extract during presentation. Kal ke liye never depend on live internet, physical board, camera, or Firebase.
