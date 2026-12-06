# FairStrike — Beginner Teaching Guide (Hinglish)

**Source of truth:** actual files in `D:\FairStrike_Final` (this repo).  
**Code was not changed while writing this guide.**  
**Do not invent accuracy numbers.** Code comments themselves say `confidence` is a **heuristic score**, not measured accuracy.

Official honesty line (also in `src/app/streamlit_app.py` and `GameRecord.testing_environment`):

> Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available.

---

## 1. FairStrike kya hai?

FairStrike ek **Python + Streamlit** college prototype hai. Iska kaam:

1. Camera / photo se **carrom board** ko dekhna  
2. Board ko **top-down square** banana (calibration)  
3. **Striker** aur **coins** detect karna (OpenCV, **no neural network**)  
4. Shot start/end **motion state machine** se nikalna  
5. Kuch fouls **rule engine** se lagana  
6. Score + turn **TurnManager** se update karna  
7. Shot/foul **local JSON** me save karna (`data/games/`)  
8. Optional: **Firebase Cloud Firestore** pe sync  

Run command (`README.md`):

```powershell
streamlit run src/app/streamlit_app.py
```

Tech stack (`requirements.txt`): OpenCV, NumPy, Streamlit, firebase-admin, python-dotenv, pytest, streamlit-image-coordinates, pandas, altair.

**FairStrike kya nahi hai**

- Official ICF tournament umpire replacement nahi  
- Deep learning / YOLO model nahi  
- Player ka elbow, body foul, table shake detect nahi karta (2D overhead camera)  
- Accuracy paper jaisa “98%” claim code me nahi hai  

---

## 2. Kyun develop hua?

Problem: carrom me foul/score human umpire pe depend karta hai. FairStrike **overhead camera + classical CV** se *assistive* umpiring try karta hai.

Project khud bolta hai:

- Single 2D camera, warped **600×600** board view (`BOARD_VIEW_SIZE` in `src/board/board_calibration.py`)  
- Physical board nahi mila, isliye **digital/simulated board** + phone webcam stream (DroidCam / Iriun)  
- Local storage **authoritative** hai; Firebase optional  

Yeh academic prototype hai: modules alag files me, tests `tests/` me, Streamlit demo UI.

---

## 3. Complete architecture (asli flow)

```
Camera / Upload
      │
      ▼
camera_manager / worker_camera / PhoneCamera
      │  raw BGR frame
      ▼
FairStrikePipeline.process_frame()     ← src/pipeline.py  (brain)
      │
      ├─ calibration.warp(frame)       → 600×600 top-down
      ├─ validate_board_view()         → invalid? STOP (tracker + shot reset)
      ├─ detect_striker()
      ├─ detect_coins()
      ├─ ObjectTracker.update()
      ├─ ShotDetector.update()         → shot complete? ShotInfo
      ├─ RuleEngine.evaluate()         → Verdict VALID / FOUL / NEEDS_REVIEW / UNKNOWN
      ├─ TurnManager.record_shot_outcome()
      ├─ save_evidence() + save_game()
      └─ optional FirestoreManager.upload_game()
      │
      ▼
Streamlit pages (session_state me pipeline, game, camera)
```

**Layers**

| Layer | Folder / file | Role |
|---|---|---|
| UI | `src/app/streamlit_app.py` | Pages, camera buttons, live loop |
| Orchestration | `src/pipeline.py` | Ek frame = full umpire step |
| Vision | `src/board/*`, `src/objects/*` | Board, striker, coins |
| Tracking | `src/tracking/object_tracker.py` | IDs across frames |
| Shot FSM | `src/shot/shot_detector.py` | READY → moving → complete |
| Rules | `src/rules/rule_engine.py` | R001–R004 (live default) |
| Match | `src/turn_manager.py`, `src/game_manager.py` | Score, turns, JSON |
| Players | `src/player_manager.py` | Register/login, stats |
| Cloud | `src/firebase/firestore_manager.py` | Optional sync |
| Config | `src/config.py` | Paths, `.env`, camera index |

---

## 4. Har important Python module (ek-ek karke)

### 4.1 `src/config.py`

Sirf settings. Firebase **connect nahi** karta, camera **kholta nahi**.

- `PROJECT_ROOT`, `DATA_DIR`, `GAMES_DIR`  
- `.env` se `CAMERA_INDEX`, `FIREBASE_*`  
- `get_game_dir()`, `get_game_json_path()`, `is_firebase_configured()`  

Check: `python -m src.config`

### 4.2 `src/pipeline.py` — `FairStrikePipeline`

Yahi poora match loop hai. `process_frame(frame)`:

1. Calibration se warp  
2. Board validate  
3. Detect + track + shot FSM  
4. Shot complete hone par rules + scoring + JSON  

`FrameResult` me UI ke liye: detections, `live_state`, `ui_state`, verdict, evidence path.

### 4.3 Board modules (`src/board/`)

| File | Kaam |
|---|---|
| `board_detection.py` | Auto 4 corners (Canny + contours + wood/felt colour) |
| `board_selection.py` | Manual 4 corners validate/save |
| `click_calibration.py` | Streamlit image click → original pixel |
| `board_calibration.py` | Perspective warp 600×600, pockets, baselines |
| `board_validator.py` | Warped image actually board hai ya nahi |
| `board_capture.py` | Frame save helpers |
| `replay_3d.py` | **Isometric drawing** (real 3D physics nahi) |

### 4.4 Objects (`src/objects/`)

| File | Kaam |
|---|---|
| `detection_common.py` | `Detection`, Hough circles, colour stats |
| `striker_detection.py` | Bada circle, baseline bonus |
| `coin_detection.py` | Black / white / queen classify |

### 4.5 `src/tracking/object_tracker.py`

Nearest-neighbour centroid tracker. ML nahi.  
Coins: `max_distance=45`. Striker: `striker_max_distance=140` (fast flick).  
Limitation (file comment): overlapping coins pe **track ID swap** ho sakta hai.

### 4.6 `src/shot/shot_detector.py`

Motion thresholds (px/frame), not physics. States: `READY`, `STRIKER_MOVING`, `OBJECTS_MOVING`.

### 4.7 `src/rules/rule_engine.py`

Live pipeline `RuleEngine()` **bina extra list** ke `default_rules()` use karta hai = **R001, R002, R003, R004**.  
`QueenNotCoveredRule` (R005) code me hai, `all_rules()` me, **default live engine me nahi**.

### 4.8 `src/turn_manager.py`

Score + turn state machine. Policy string: `"custom_prototype"`.

### 4.9 `src/game_manager.py`

`GameRecord` → `data/games/game_XXX/game.json`. IDs overwrite nahi (`game_001`, `game_002`, …).

### 4.10 `src/player_manager.py`

Local `data/players/<id>/player.json`. Password **SHA-256 hash** (production auth nahi, salt/bcrypt nahi).

### 4.11 Camera (`src/camera/`)

| File | Kaam |
|---|---|
| `phone_camera.py` | OpenCV `VideoCapture` wrappers, backends |
| `camera_manager.py` | Start/read/release; frame aaye tabhi “working” |
| `worker_camera.py` | Background thread + ring buffer (live ke liye) |
| `camera_probe.py` | Devices list karna |
| `replay_camera.py` | Saved frames / replay source |

FairStrike **khud phone se Wi-Fi connect nahi** karta. DroidCam/Iriun pehle Windows virtual webcam banate hain.

### 4.12 `src/firebase/firestore_manager.py`

Optional cloud. Local JSON truth. “Connected” tabhi jab diagnostic **write/read/delete** `_diagnostics/connection_test` pass ho.

### 4.13 `src/evidence/evidence_manager.py`

Annotated JPG: circles, baseline boxes, foul filename `evidence_shot003_R001_....jpg`.

### 4.14 `src/app/streamlit_app.py`

Poori UI. `PAGES` list = 17 pages. `main()` sidebar se handler call karta hai.

---

## 5. OpenCV board, striker, coins kaise detect karta hai?

**Important:** yeh **classical computer vision** hai (edges, circles, HSV). Trained AI model nahi.

### 5.1 Board detection (`detect_board`)

1. Image chhoti (max side 640)  
2. HSV **wood** mask (H 3–40) **OR felt** (H 35–85)  
3. Gray → blur → **Canny** → morphology  
4. Contours → 4-corner polygon (`approxPolyDP`)  
5. Score = rectangularity + squareness + wood fraction  
6. Accept only if score ≥ **0.60** (`MIN_ACCEPT_SCORE`)  
7. Kabhi Hough lines se outer wooden border refine  

Agar fail: user **4 corners click** karta hai (`click_calibration.py`).

### 5.2 Calibration (`compute_calibration`)

4 corners → `cv2.getPerspectiveTransform` → `cv2.warpPerspective` → **600×600** square.

Us square pe:

- 4 pockets: inset `0.075 * size`, radius `0.045 * size`  
- Player 1 baseline = **bottom** band  
- Player 2 baseline = **top** band  
- Lateral x ≈ 12%–88% (pockets avoid)

### 5.3 Board validator (har live frame)

Warp ke baad colour coverage ≥ 35%, aur pockets dark **ya** almost full wood. Fail → pipeline **gating**: tracker + shot detector reset. Foul timeout is invalid view pe nahi chalna chahiye.

### 5.4 Circles (`find_circle_candidates`)

`cv2.HoughCircles` on blurred gray. Har circle pe **edge support** (perimeter pe kitne edge pixels).

### 5.5 Striker (`detect_striker`)

- Radius ≈ 19–28 px (coins se thoda bada; expected ~21.5)  
- Pockets / printed arrows / low contrast / too-red (queen-like) skip  
- Baseline ROI pe **confidence bonus**  
- Previous frame centre ke paas ho to temporal bonus  
- Best confidence wala circle = striker  
- Auto fail → UI se **manual striker** fallback  

### 5.6 Coins (`detect_coins`)

- Radius ≈ 12–20 px  
- HSV/value vs surrounding **ring**: dark → black, pale → white, red hue → queen  
- Centre rosette aur border artwork skip  
- Striker circle `exclude` list me  
- Nearby duplicates merge  

Dense opening cluster me overlapping coins **miss** ho sakte hain (Hough ko full circle chahiye). Yeh limitation code/docs dono mehai.

**Confidence ≠ accuracy.** `Detection` comment: heuristic 0..1.

---

## 6. Shot detection aur rule engine

### 6.1 Shot FSM (`ShotDetector`)

```
READY  --striker settled ≥2 frames, then speed > move_threshold→  STRIKER_MOVING
STRIKER_MOVING  --real displacement (not placement fidget)→  OBJECTS_MOVING
OBJECTS_MOVING  --all still for stop_frames OR timeout→  ShotInfo, back to READY
```

`ShotParams` (actual code):

- `move_threshold = 3.5` px/frame  
- `stop_threshold = 2.6`  
- `stop_frames = 4`  
- `max_shot_frames = 150` (~5–6 s if ~25–30 fps)  

**Placement vs shot:** chhota move + stop = shot cancel (striker adjust).  
**Hand-carry:** jump > 90 px (or 150 from valid baseline) = shot start nahi.  
Shot start par **baseline side lock** (history majority vote).

Pocketed coin: vanished track last position **near pocket** OR velocity **trajectory into pocket**. Occlusion/frame-drop flags `anomalies` me.

### 6.2 Rules (live default = R001–R004)

| ID | Name | FOUL kab |
|---|---|---|
| R001 | Striker pocketed | End pe striker nahi dikha, last pos pocket ke paas, speed enough, anomalies nahi |
| R002 | Invalid placement | Start position baseline zone ke bahar |
| R003 | Motion timeout | `anomalies` me `"timeout"` |
| R004 | Out of bounds | Vanish board edge pe, pocket ke paas nahi |

R001 **uncertain** cases → `NEEDS_REVIEW` (hand_occlusion, frame_drop, low speed, no start pos). Yeh FOUL nahi.

R005 Queen cover: class exist karti hai; **default `RuleEngine()` use nahi karta**. Queen cover **TurnManager** me alag se (`require_queen_cover`).

`evaluate()`: koi FOUL → overall FOUL; else NEEDS_REVIEW; else coin-count sanity fail → UNKNOWN; else VALID.

Pipeline extra gate: FOUL but `striker_start` missing / baseline unknown → FOUL ko **NEEDS_REVIEW** me downgrade.

---

## 7. Scoring aur turn management

`TurnManager.scoring_policy = "custom_prototype"` — official ICF scorecard 1-to-1 nahi.

**Foul**

- Shooter score `max(0, score - 1)`  
- Turn opponent ko  

**Needs review / UNKNOWN**

- Score 0 change  
- **Turn retain** (umpire confirm kare)  

**Valid**

- Own colour pocket → +1, **turn retain**  
- Opponent colour pocket → **0 points, no transfer**, turn **pass**  
- Queen + same-shot own coin (cover on) → +3  
- Queen without cover → `queen_status = pending_cover`; next shot me cover fail → queen “on_board” (points nahi)  
- Kuch nahi pocket → turn pass  

Winner: `determine_winner()` sirf `score_player1` vs `score_player2`. Tie = `"Draw / Tie"`.

0 shots pe match close → status `incomplete`, player stats update nahi.

---

## 8. Firebase / Firestore

**Optional.** Credentials nahi → local mode.

Setup (`.env.example` + README):

- `FIREBASE_PROJECT_ID`  
- `FIREBASE_CREDENTIALS_PATH` (service account JSON, repo me commit mat karna)  
- `FIRESTORE_COLLECTION` default `games`  

Connect:

1. `firebase_admin.initialize_app`  
2. `_diagnostics/connection_test` set → get → delete  
3. Tabhi status `"Connected"`  

Upload (`upload_game`):

- `games/<game_id>` summary  
- subcollections `shots`, `fouls`  
- `sync_top_level=True` → top-level `matches`, `match_results`, `shots`, `fouls`  
- players collection alag `upload_player`  

Fail → local `game.json` safe. Automated tests **live Firebase nahi** hit karte (doubles).

---

## 9. Streamlit UI

Entry: `src/app/streamlit_app.py` → `main()`.

Pages (`PAGES`):

Home, Login/Register, Player Profile, Player Management, Start Game, Camera/Board, Calibration, Live Detection, Scoreboard & Turn, Shot Result, Foul Result, Match Results, Evidence, Game History, Player Statistics, Firebase Status, Settings/About.

Typical demo path:

1. Register/login  
2. Start Game (2 players, colours, starting turn)  
3. Camera/Board (index 0 laptop, 1/2 phone virtual cam, ya upload)  
4. Calibration (auto detect **or** 4 clicks)  
5. Live Detection → `_run_live` loop: frames → `pipeline.process_frame`  
6. Scoreboard / Shot / Foul / Evidence / History  
7. Match Results → finalize  

State `st.session_state` me: `game`, `pipeline`, `turn_manager`, `calibration`, camera. Camera pages chhod ke dusri page pe `stop_camera_activity()`.

Live loop worker camera se pending frames batch me process karta hai taaki Streamlit rerun ke beech fast shot miss na ho.

---

## 10. Modules kaise baat karte hain

**Data objects (contract):**

- `Detection` — kind, center, radius, confidence  
- `Track` — id, position, velocity, missed  
- `ShotInfo` — start/end, pocketed coins, baseline, anomalies  
- `Verdict` — result + rule outcomes  
- `GameRecord` — match JSON  
- `TurnRecord` — ek shot ka score/turn audit  

**Call chain (one frame):**

`streamlit _run_live` → `CameraManager.read_*` → `FairStrikePipeline.process_frame` → `BoardCalibration.warp` → `validate_board_view` → `detect_striker` / `detect_coins` → `ObjectTracker.update` → `ShotDetector.update` → (if shot) `RuleEngine.evaluate` → `_record_shot` → `TurnManager.record_shot_outcome` → `GameRecord.add_shot` → `save_game` → maybe `FirestoreManager.upload_game` → `save_evidence`.

UI sirf `FrameResult` + `game` dikhati hai; rules UI me hardcode nahi.

---

## 11. Genuinely working vs incomplete (code-based, no hype)

### Kaam karta hai (code + local files exist)

- Streamlit app pages aur navigation  
- Camera open (webcam / virtual phone cam / URL) + image upload  
- Auto **or** click 4-corner calibration + warp  
- Continuous board validation gate  
- Striker/coin Hough detection on **calibrated** view  
- Shot FSM, pocket heuristic, R001–R004 evaluation  
- Custom scoring + turn switch  
- Local `game.json`, evidence JPGs, player JSON  
- Manual referee confirm (`apply_manual_referee_confirmation`: VALID / FOUL / POCKET)  
- Firebase **client code** (credentials + permissions hone par)  
- Pytest suite under `tests/` (unit/acceptance; live physical tournament accuracy nahi)  
- Isometric replay **drawing** (`replay_3d.py`)  

### Incomplete / limited (code khud kehta hai)

| Item | Reality |
|---|---|
| Physical tournament board | `testing_environment` = simulated/digital |
| Measured accuracy % | Code me official metric nahi; confidence heuristic |
| R005 auto in live | `default_rules()` me nahi |
| Queen multi-shot | TurnManager prototype + umpire |
| Opponent-coin scoring | No point transfer (custom policy) |
| Elbow / body fouls | Out of scope |
| Dense 19-coin cluster | Occlusion; inner coins miss |
| Transparent / same-size striker | Params assume distinct disc |
| Ultra-soft tap | Placement, shot nahi |
| Hand near pocket | False R001 risk; often NEEDS_REVIEW |
| 3D replay | Fake isometric art, not 3D reconstruction |
| Auth | SHA-256, no salt, local files |
| Firebase | Optional; not backup of disk |
| Deep learning | None |

Viva me **yeh honestly bolo.** Examiners limitation pasand karte hain jo code se match kare.

---

## 12. Report outline + presentation

### 12.1 College report outline (copy/adapt)

1. **Title / certificate / abstract** — FairStrike: computer-vision carrom umpiring prototype (Python, OpenCV, Streamlit). Digital-board testing statement.  
2. **Introduction** — problem (human umpire), objective (assistive CV), scope (overhead 2D).  
3. **Literature / related work** — sports CV, Hough circles, perspective transform (short).  
4. **System requirements** — Python 3.10+, webcam, optional Firebase.  
5. **Architecture** — section 3 diagram.  
6. **Modules** — section 4 table.  
7. **Methodology**  
   - Board detection & calibration  
   - Object detection  
   - Tracking  
   - Shot FSM  
   - Rule engine  
   - Scoring  
8. **Implementation** — Streamlit pages, `data/games` schema, optional Firestore.  
9. **Testing** — pytest; digital board; **do not invent %**. Qualitative demo + known failures.  
10. **Results & discussion** — what demo shows; false fouls; lighting.  
11. **Limitations & future work** — physical board, DL detector, extra cameras, official rules, better auth.  
12. **Conclusion**  
13. **References**  
14. **Appendix** — how to run, `.env.example`, sample `game.json` fields (no secrets).

### 12.2 Presentation (8–10 slides, ~8 minutes)

| # | Slide | Bolne wale 2 sentences |
|---|---|---|
| 1 | Title + team | FairStrike = OpenCV carrom umpire prototype. Streamlit demo. |
| 2 | Problem | Fouls/score human pe. Camera se evidence chahiye. |
| 3 | Architecture | Camera → warp → detect → track → shot FSM → rules → JSON. |
| 4 | CV pipeline | Hough + HSV; 600×600; **not** neural net. |
| 5 | Shot + rules | READY/MOVING; R001–R004; uncertain = review. |
| 6 | Scoring | Custom prototype; foul −1; own coin +1 retain. |
| 7 | Demo path | Start game → calibrate → live → evidence. |
| 8 | Firebase | Optional; local is source of truth. |
| 9 | Limitations | Digital board; 2D camera; cluster occlusion; no body fouls. |
| 10 | Conclusion + Q&A | Working prototype, not production umpire. |

### 12.3 Viva cheat-sheet

**Q: AI kahan hai?**  
A: Project “AI-assisted” bola ja sakta hai loosely, lekin detection **classical OpenCV** hai, trained model nahi.

**Q: Accuracy kitni hai?**  
A: Measured official accuracy report code me nahi. Confidence heuristic hai. Testing digital board pe hui.

**Q: Perspective transform kyun?**  
A: Tilted camera ko square board banana, taaki pockets/baselines ratios se measure hon.

**Q: Player kaise pata?**  
A: Face recognition nahi. Striker **top vs bottom baseline** + TurnManager.

**Q: Firebase ke bina?**  
A: Poora match `data/games/` pe chalta hai.

**Q: Foul galat ho to?**  
A: NEEDS_REVIEW + manual referee + evidence image.

### 12.4 2-din study plan

**Din 1:** sections 1–7 + locally app chalao (Home → Start Game → upload/calibrate). `pipeline.py` `process_board_view` padho.  
**Din 2:** sections 8–12 + 10 slides banana + 3 limitations rat lo + `rule_engine.py` R001–R004.

---

## Quick file map (yaad rakhne ke liye)

```
src/app/streamlit_app.py      UI
src/pipeline.py               Brain
src/config.py                 Paths / .env
src/board/*                   Board CV
src/objects/*                 Striker / coins
src/tracking/object_tracker.py
src/shot/shot_detector.py
src/rules/rule_engine.py
src/turn_manager.py
src/game_manager.py
src/player_manager.py
src/firebase/firestore_manager.py
src/camera/*
src/evidence/evidence_manager.py
data/games/                   Match JSON
data/players/                 Profiles
tests/                        Pytest
```

Source code is guide ke liye **modify nahi** kiya gaya.
