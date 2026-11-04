# FairStrike Study Pack (Hinglish)

Yeh file **kal ke guide + panel review** ke liye hai. Simple language mein: project kya hai, kaise chalta hai, har file kya karti hai, mushkil code ka matlab, aur panel pe kya bolna hai.

**Seedhi baat pehle:** FairStrike **deep learning model nahi** hai. Yeh **classical computer vision** (OpenCV) + **rules** ka prototype hai. Physical carrom board par accuracy measure **nahi** hui. Testing digital/simulated board (laptop screen + camera / screenshot) par hui.

---

## 1. Project overview

### Problem
Carrom mein foul (jaise striker pocket ho jana) insaan decide karta hai. Dispute ho sakta hai. Official umpire har jagah nahi milta.

### Objective
Camera se board dekho, striker aur coins dhoondo, ek shot follow karo, chhote **prototype rules** se **VALID / FOUL** bolo, evidence image save karo, game history rakho. Firebase optional hai.

### Solution (short)
Laptop webcam **ya** phone jo DroidCam se Windows webcam ban chuka ho → frame aata hai → board ke 4 corners se **top-down 600×600** view banta hai → circles dhoondhte hain (Hough) → tracker IDs deta hai → shot start/end decide hota hai → RuleEngine facts par rules chalata hai → result + evidence + `game.json`.

### Tech stack (jo actually use ho raha hai)

| Cheez | Version / file | Role |
|-------|----------------|------|
| Python | 3.10.8 (README claim) | Language |
| OpenCV | `opencv-python==4.10.0.84` | Camera, edges, circles, warp |
| NumPy | `1.26.4` | Arrays, geometry |
| Streamlit | `1.39.0` | UI dashboard |
| streamlit-image-coordinates | `0.1.9` | Calibration page par click |
| Pillow (PIL) | Streamlit ke saath aata hai | Click overlay image |
| firebase-admin | `6.5.0` | Firestore upload (optional) |
| python-dotenv | `1.0.1` | `.env` settings |
| pytest | `8.3.3` | Tests |
| JSON + JPG/PNG | local files | History + evidence |

**Nahi use:** TensorFlow, PyTorch, YOLO, Haar cascade (code mein nahi), Matplotlib (README explicitly kehta hai install nahi / use nahi).

### Analogy (yaad rakhne ke liye)

Soch: **cricket mein 3rd umpire**.

1. Camera = stadium camera (sirf picture).
2. Calibration = camera tilt ko seedha karke “field map” banana.
3. Detection = “ball kahan hai, batsman kahan hai” circles se guess.
4. Tracker = har object ko jersey number (ID) dena.
5. Shot detector = “ball chali → objects hile → ruk gaye = ek delivery complete”.
6. Rule engine = third umpire: facts dekho, written rule lagao, VALID/FOUL.
7. Evidence = screenshot jo dispute ke time dikhao.
8. `game.json` / Firestore = scorecard.

CV **facts** deti hai. Rule engine **faisla** karti hai. Yeh architecture ka sabse important sentence hai.

### Input se output tak flow

```
INPUT
  webcam index 0/1/...  OR  DroidCam webcam  OR  network URL  OR  uploaded image
        |
        v
Camera layer (PhoneCamera / CameraManager / WorkerCamera)
  - device open hona enough NAHI
  - tabhi "working" jab real BGR frame mile
        |
        v
Board frame save  ->  data/games/game_XXX/board_frame.jpg
        |
        v
Board corners (auto detect  OR  4 clicks / numbers)
        |
        v
Homography warp  ->  600 x 600 top-down board_calibrated.jpg
        |
        v
Striker detect (bade circles) + Coin detect (chhote circles + HSV colour)
        |
        v
Centroid tracker (nearest neighbour + ID)
        |
        v
Shot state machine: READY -> STRIKER_MOVING -> OBJECTS_MOVING -> complete/timeout
        |
        v
RuleEngine: R001..R004  ->  VALID ya FOUL
        |
        v
OUTPUT
  UI status, evidence JPG (foul par), game.json, optional Firestore docs
```

---

## 2. Run command aur entry point

Project root: `D:\FairStrike_Final`

```powershell
cd D:\FairStrike_Final
.\.venv\Scripts\Activate.ps1
python -m streamlit run src/app/streamlit_app.py
```

Browser mein local Streamlit URL khulegi (generally `http://localhost:8501`).

**Asli entry point:** `src/app/streamlit_app.py` → function `main()` (file ke end mein).  
Streamlit har button par poori script **top-to-bottom rerun** karti hai. Isliye state `st.session_state` mein rakhi hai.

**Doosre useful commands (demo se pehle):**

```powershell
python -m pytest -q
python -m src.config
python -m src.camera.camera_manager
```

Import karte hi camera **nahi** khulti, Firebase **nahi** connect hota. User button dabaye tab kaam hota hai.

---

## 3. File structure

```
FairStrike_Final/
  README.md, requirements.txt, pytest.ini, .env.example, .gitignore
  src/                 <-- LIVE CODE (yahi samajhna hai)
  tests/               <-- pytest
  docs/                <-- architecture / user guide / testing
  data/games/          <-- har game ka folder + game.json + images
  diagnostics/         <-- camera tools, snapshots aur artifacts
  docs/study/          <-- study pack, viva, presentation, practice
  archive/             <-- purane scripts/source/tests/backups (active nahi)
  project_backups/     <-- restructure se pehle ka verified ZIP
  .venv/               <-- installed libraries
```

### `src/` — har file ka kaam

| File | Kya karti hai |
|------|----------------|
| `config.py` | Paths, `.env` (CAMERA_INDEX, Firebase). Camera/Firebase open nahi karti. |
| `game_manager.py` | `game_001`, `game_002`... unique ID. `game.json` save/load. Overwrite nahi. |
| `pipeline.py` | **Glue.** Warp → detect → track → shot → rules → evidence → JSON. UI yahi call karti hai. |
| `camera/phone_camera.py` | Low-level OpenCV `VideoCapture`. MSMF/DirectShow/FFmpeg. Cooldown after release. |
| `camera/camera_manager.py` | Scan indices 0–4, start with fallback, settle 2s, read, release. CLI diagnostic. |
| `camera/worker_camera.py` | Camera **alag process** mein. Hang hone par UI na ruke. JPEG file se frame. |
| `camera/camera_probe.py` | Standalone debug table. App pipeline import nahi karti isko. |
| `board/board_capture.py` | `board_frame.jpg` save/load. |
| `board/board_detection.py` | Auto 4 corners: wood colour + Canny + contours + Hough outer-edge refine. |
| `board/board_selection.py` | Manual 4 corners validate, preview, JSON save. Optional OpenCV mouse tool. |
| `board/click_calibration.py` | Streamlit click → original pixel. Bow-tie check. Diagnostics (green fraction). |
| `board/board_calibration.py` | Homography, warp 600×600, pocket centres, baseline zone. |
| `archive/source_snapshots/board_detection_before_wood_fix.py` | Purana detection copy. Live import nahi. |
| `objects/detection_common.py` | Shared: `Detection`, HoughCircles, HSV stats, contrast, duplicate suppress. |
| `objects/striker_detection.py` | Bada circle + edge support + radius + red-queen reject. |
| `objects/coin_detection.py` | Chhota circle + colour: black/white/queen. |
| `tracking/object_tracker.py` | Centroid nearest-neighbour IDs + velocity. |
| `shot/shot_detector.py` | Shot state machine + `ShotInfo` facts. |
| `rules/rule_engine.py` | 4 prototype rules. CV facts → VALID/FOUL. |
| `evidence/evidence_manager.py` | Foul par annotated JPG. Overwrite nahi. |
| `firebase/firestore_manager.py` | Connect/upload. Credentials missing ho to local mode. |
| `app/streamlit_app.py` | 10 pages wali UI. |

### Text flow diagram (modules)

```
streamlit_app.main()
   |-- create_game()                    game_manager
   |-- scan / WorkerCamera / CameraManager / PhoneCamera
   |-- detect_board() OR click 4 corners
   |-- compute_calibration()            board_calibration
   |-- FairStrikePipeline.process_frame()
          |-- calibration.warp()
          |-- detect_striker() / detect_coins()
          |-- ObjectTracker.update()
          |-- ShotDetector.update()
          |-- RuleEngine.evaluate()
          |-- save_evidence() if foul
          |-- save_game()
          |-- FirestoreManager.upload_game() if connected
```

---

## 4. Code walkthrough

Neeche **logic** hai. Line numbers approximate hain — file khol ke function name se match karna.

### 4.1 `config.py`

- `PROJECT_ROOT = Path(__file__).resolve().parents[1]` → `src/config.py` se ek folder upar = project root.
- `load_dotenv(ENV_FILE)` → `.env` na ho to crash nahi.
- `_read_int("CAMERA_INDEX", 0)` → galat text ho to 0.
- `is_firebase_configured()` sirf **path + project id present** check. Connection nahi.

**Panel:** Secrets code mein nahi, `.env` mein. Path objects Windows/Linux dono pe theek.

### 4.2 Camera — mushkil hissa (line-by-line socho)

**Problem jo code solve karta hai:** OpenCV `isOpened() == True` ho sakta hai, phir bhi frame khaali. DroidCam pehle “Start DroidCam” placeholder bhej sakta hai. MSMF hardware transforms virtual camera tod sakte hain.

`phone_camera.py` sabse upar:

```python
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
# YE LINE cv2 IMPORT SE PEHLE. Baad mein set karoge to kaam nahi.
import cv2
```

`setdefault` isliye: user ne khud value set ki ho to overwrite nahi.

`PhoneCamera.open()` True = handle khula. Frame proof `read()` / `read_first_frame()` se.

`RELEASE_COOLDOWN_SECONDS = 1.5` — same camera turant reopen mat karo (virtual cams blank ho jati hain).

`camera_manager.py`:

- `scan_cameras()` har index + backend probe karta hai, **turant release**.
- `CameraScanEntry.opened` vs `frame_ok` alag — UI dono dikhati hai.
- `SETTLE_SECONDS = 2.0` — `capture_once` pehla frame nahi, **latest** frame after wait.
- `START_ATTEMPTS = 2` — pehli start fail ho to ek retry.

`worker_camera.py` (sabse mushkil camera idea):

1. Parent Streamlit process child chalati hai: `python worker_camera.py ...`
2. Child OpenCV se frame padhta hai, `latest.jpg` likhta hai.
3. Parent JPEG padh kar numpy image banata hai.
4. `alive` file heartbeat: parent mar jaye to child khud ruk jaye.
5. `FAIRSTRIKE_CAMERA_MODE=inprocess` se purana in-process mode (tests yahi use karte hain).

**Panel 2-line:** Worker isliye ki camera driver hang UI ko na mar de. Success tabhi jab real frame aaye.

### 4.3 Board detection + calibration

`detect_board(frame)`:

1. Badi image ko max 640 side tak chhota karo (tez).
2. `_wood_mask`: HSV beige/wood `(5,10,90)`–`(35,255,255)`.
3. `_edge_mask`: gray → blur → Canny → morphology.
4. Contours se 4-corner quad (`approxPolyDP` ya `minAreaRect`).
5. Score = rectangularity + squareness + **wood fraction** (kam se kam 50% wood). Sirf rectangle = table/UI panel reject.
6. Area kam se kam 3.5% image. Pehle 12% tha isliye real frame miss hota tha.
7. `_refine_outer_edges`: Hough lines se inner playing area ke bahar wooden border.
8. Score < 0.65 → fail, manual corners bolo.
9. Corners ko original scale mein wapas (`/ scale`).

**Confidence = heuristic 0..1, accuracy % nahi.** Preview check zaroori.

`compute_calibration(corners)`:

```python
ordered = order_corners(corners)          # TL, TR, BR, BL
destination = [[0,0],[599,0],[599,599],[0,599]]
matrix = cv2.getPerspectiveTransform(ordered, destination)
# 3x3 homography
warp = cv2.warpPerspective(frame, matrix, (600, 600))
```

`order_corners`: sum chhota = TL, sum bada = BR, `y-x` se TR/BL.

Pocket geometry (prototype ratios, official nahi):

- pocket radius = 4.5% of 600
- pocket centre inset = 7.5%
- baseline band = edge se 4%–16%, along edge 14%–86%

**Yeh line hata den to?** `warpPerspective` hataoge to tilted camera par distances galat, pockets galat, saari rules tootengi.

### 4.4 Click calibration

Streamlit image **resize** hokar dikhti hai. Click (x,y) display size par hai.

```python
frame_x = click_x * original_width / shown_width
```

`click_signature` mein `unix_time` bhi hai taaki Streamlit rerun same click dobara count na kare.

`polygon_self_intersects` bow-tie (galat order) reject karta hai.

### 4.5 Object detection (Hough + filters)

`find_circle_candidates`:

```python
gray = cvtColor BGR2GRAY
blur = GaussianBlur
circles = HoughCircles(..., minRadius, maxRadius, param2=16)
edge_support = circle ke 48 perimeter points mein kitne Canny edge par padte hain
```

**HoughCircles kya hai?** Gradient votes se circle centre/radius propose. YOLO nahi.

**Striker** (`min_radius=19`, `max=28`, expected 21.5):

- edge_support >= 0.55
- board ke andar
- pocket ke paas nahi (1.5 × pocket radius)
- red_fraction >= 0.5 ho to **queen**, striker nahi
- confidence = 0.6*edge + 0.4*radius_score + optional temporal bonus

**Coins** (`12–20` px, expected 16):

- pocket skip, striker overlap skip
- weak edge AND weak contrast → board marking, skip
- `classify_coin` with **ring** (local wood colour):
  - bahut red → queen
  - andar ki V, ring se 25+ dark → black coin (digital board par “black” asal mein dark grey/blue)
  - saturation drop + bright → white

`suppress_duplicates` paas-paas same circle mein highest confidence rakhta hai.

**Dataset badal den to?** Radius/colour thresholds retune. Digital board alag size = `StrikerParams`/`CoinParams` change. Warna miss ya false circles.

### 4.6 Tracker (greedy nearest neighbour)

Har naya detection, purane tracks se **same group** (striker vs coin) ke saath distance.

```python
if distance <= max_distance (45 px):
    pair banao
pairs.sort()   # chhoti distance pehle
greedy: ek detection ek track
unmatched detection -> naya ID
unmatched track -> missed += 1; missed > 30 -> delete
velocity = smoothing * raw + (1-smoothing) * old   # smoothing=0.6
```

**Limitation:** do coins cross/overlap → ID swap. Kalman/DeepSORT nahi.

**Yeh matching hata den to?** Har frame naye IDs, shot “kaun sa coin hila” pata nahi chalega.

### 4.7 Shot detector (state machine) — mushkil

States: `READY` → `STRIKER_MOVING` → `OBJECTS_MOVING` → complete.

Thresholds:

- `move_threshold = 3.0` px/frame = moving
- `stop_threshold = 1.0` = stopped
- `stop_frames = 6` consecutive still = settled
- `max_shot_frames = 300` = timeout

Logic:

1. **READY:** striker dikhe aur speed > 3 → shot start. Pehle still position `striker_start` save.
2. **STRIKER_MOVING:** agar koi coin bhi move (ya striker gayab) → OBJECTS_MOVING. Agar striker khud ruk jaye bina coin hile → **cancel** (hath se placement, shot nahi).
3. **OBJECTS_MOVING:** sab ruke 6 frames **ya** 300 frame timeout → `ShotInfo`.

`ShotInfo` facts: start/end position, visible_at_end, moved_coin_ids, lost_coin_ids, anomalies (`timeout`, `striker_start_unknown`).

Physics simulation nahi. Speed **pixels/frame** — FPS change to thresholds change.

### 4.8 Rule engine

`RuleEngine.evaluate`: har rule `check(RuleContext)` → outcomes. **Koi bhi FOUL ho to overall FOUL, warna VALID.**

| ID | Kab FOUL | Honest limitation |
|----|----------|-------------------|
| R001 Striker pocketed | End par striker nahi dikha **aur** last pos pocket ke 2.5 radii ke andar | Hath/glare occlusion pocket jaisa lag sakta |
| R002 Placement | Start baseline zone ke bahar **ya start unknown** | Zone approximation; galat calibration = galat judgement |
| R003 Illegal shot state | `anomalies` mein timeout | Jitter/noise bhi timeout |
| R004 Out of bounds | Gayab, pocket ke paas nahi, edge ke 6% ke andar | Edge par hath/glare same dikhe |

**Important viva trap:** R002 unknown start ko FOUL maanta hai. Yeh prototype choice hai, official rule nahi.

R001 **sirf missing** par foul nahi — pocket ke paas last position chahiye. Door missing = `NOT_EVALUATED` (overall VALID ho sakta hai agar koi aur FOUL na ho).

`disabled_rule_ids=["R003"]` se rule band.

Official missing: coin touch, due, queen cover, double-hit, out-of-board coin.

### 4.9 Pipeline glue

`process_board_view`:

```python
striker = detect_striker(...).best
if None and manual_striker: use manual
coins = detect_coins(..., exclude=[striker])
tracks = tracker.update(detections, index)
shot = shot_detector.update(tracks, index)   # None until shot ends
if shot:
    verdict = rule_engine.evaluate(...)
    _record_shot(...)   # JSON, evidence if foul, Firestore if connected
```

UI thin rakhi, tests `FairStrikePipeline` ko Streamlit ke bina chala sakte hain.

### 4.10 Game + evidence + Firebase

- `create_game`: folder `exist_ok=False` — purana game overwrite **kabhi nahi**.
- Evidence filename: `evidence_shot003_R001_YYYYMMDD_HHMMSS.jpg`; clash par `_2`.
- Firestore: game summary + subcollections `shots`, `fouls`. Image cloud mein nahi, **path string** only.
- `connect()` exception type print, key content kabhi nahi.
- Live Firebase is environment mein verified nahi. Fake client tests hain.

### 4.11 Streamlit UI

Pages: Home, Start Game, Camera/Board, Calibration, Live Detection, Shot Result, Foul Result, Evidence, Game History, Settings/About.

`init_state()` session keys.

Camera **try/finally** mein release. Page chhodte hi `stop_camera_activity()`.

Live: `pipeline.process_frame` loop, annotated 600px image, shot toast.

Calibration clicks: `streamlit_image_coordinates`.

Firebase buttons sirf Game History par — import pe connect nahi.

---

## 5. Technology justification (panel ke 2-line answers)

**Python**  
Kyun: OpenCV/Streamlit ecosystem, class project ke liye readable.  
Alternative: C++ (tez, mushkil demo), Java (kam CV libs).

**OpenCV classical CV, YOLO nahi**  
Kyun: CPU laptop, labelled dataset nahi, explainable filters (radius, colour). Panel ko dikha sakte ho ki decision kahan se aayi.  
Alternative: YOLOv8 — better general detection, lekin GPU/dataset/black-box, official foul phir bhi alag rule engine.

**HoughCircles**  
Kyun: coins/striker round hain; radius range se striker vs coin.  
Alternative: contour+minEnclosingCircle, learned detector. Overlap/glare par Hough bhi fail.

**Homography (`getPerspectiveTransform`)**  
Kyun: 4 corners se tilted board ko square; saari geometry ek coordinate system.  
Alternative: camera calibration chessboard (zyada setup), bird’s-eye CNN (overkill).

**Centroid nearest-neighbour tracker**  
Kyun: simple, CPU, viva mein explain.  
Alternative: Kalman+Hungarian, CSRT, ByteTrack. Cross par IDs swap — honestly bolo.

**Shot state machine**  
Kyun: start/stop observable motion se, physics engine nahi.  
Alternative: optical flow energy, learned event detector.

**Rule engine alag module**  
Kyun: “CV facts, rules decide” — change rule without retraining. Har rule ki limitation documented.  
Alternative: ek badi if-else UI mein — untestable.

**Streamlit**  
Kyun: Python se UI, webcam widgets, jaldi demo.  
Alternative: Flask+JS, PyQt. Streamlit rerun pain hai, isliye session_state + camera finally.

**Worker process camera**  
Kyun: Windows/DroidCam hang isolate.  
Alternative: always in-process (tests), native DirectShow app.

**Firebase/Firestore**  
Kyun: project requirement — cloud history; local JSON fallback taaki demo na toote.  
Alternative: SQLite, only JSON. Images Firestore mein nahi (size/cost).

**pytest + synthetic boards**  
Kyun: camera/Firebase ke bina regression.  
Alternative: sirf manual demo — panel pe “tested” weak lagta.

**dotenv**  
Kyun: secrets repo se bahar.  
Alternative: hardcoded keys — security fail.

**JSON files**  
Kyun: human readable, git-friendly-ish, no DB install.  
Alternative: SQLite.

---

## 6. Limitations (honest — yahi bolo, overclaim mat karna)

1. Physical board par measured accuracy **nahi**. Digital board / synthetic tests.
2. Lighting, glare, screen moire, occlusion detection todte hain.
3. Sirf 4 prototype rules; official carrom rulebook nahi.
4. Tracker ID swap on crossing.
5. Shot thresholds FPS-dependent; physics nahi.
6. DroidCam/OpenCV Windows par guaranteed nahi — diagnostic se check.
7. Live Firestore is machine par verify nahi.
8. Confidence score accuracy % nahi.
9. Baseline zone approximation.
10. R002 unknown start = FOUL (strict prototype).

## 7. 5 realistic future improvements

1. **Physical board labelled dataset** — lighting/angles, precision/recall measure, phir thresholds data se.
2. **Zyada visual rules** — pocketed coin count, queen cover (agar reliably dikhe), due sirf tab jab facts clear hon.
3. **Better tracking** — Hungarian + Kalman, occlusion “lost near pocket” vs “lost mid-board” alag.
4. **Windows-native capture** (Media Foundation C++/pywinrt) agar virtual cam OpenCV se frame na de.
5. **Optional learned detector** (YOLO fine-tune) **plus** same RuleEngine — CV upgrade, rules same. Cloud evidence bucket + signed URLs.

---

## 8. Demo guide (kal ke liye)

### Safe demo flow (camera fail ho to bhi)

1. `pytest -q` pehle (green = confidence).
2. App chalao.
3. **Start Game** → naya `game_0xx`.
4. **Camera/Board:**
   - Ideal: Detect Cameras → jo **Frame received** dikhe usko select → Test → Preview → Capture.
   - Backup: **Upload Frame** — `tests/data/real_board_frame_game014.png` ya koi saved `board_frame.jpg`.
5. **Calibration:** Auto-detect. Preview galat ho to 4 clicks TL, TR, BR, BL. Apply. Square wood board dikhna chahiye.
6. **Live Detection:** “Analyze current frame only” pehle (camera loop risk kam). Circles dikhao.
7. Shot Result / Foul / Evidence / History pages dikhao.
8. Firebase: **Local Mode** bolo unless credentials ready. Connect fail = local JSON still works.

### Common errors aur fix

| Error | Fix |
|-------|-----|
| No frame received | Windows Camera app band; DroidCam connected; dusra index/backend; diagnostic command; **upload image**. |
| Camera busy | Sirf ek app camera use kare. Worker release wait 1.5s. |
| Board not found | Manual 4 corners. Lighting/wood colour. |
| Warped board tedha / green background | Corners galat order. Reset points, TL-TR-BR-BL. |
| Striker/coins miss | Radius params digital board size ke hisaab. Glare kam karo. Manual striker UI. |
| False foul timeout | Lighting flicker; R003 limitation bolo; evidence dekho. |
| Firebase not configured | Expected. Local `data/games/.../game.json`. |
| Module import error | Project root se run, `.venv` active, `PYTHONPATH` root. |
| Streamlit rerun camera flicker | Finally release by design. Preview page par raho. |

### Backup plan (panel ke saamne)

**Plan A:** Live camera + digital board screen.  
**Plan B:** Upload saved frame + Analyze current frame + pehle se saved game history/evidence.  
**Plan C:** `pytest -v` output + architecture diagram (yeh STUDY_PACK / docs/ARCHITECTURE.md) + code walkthrough `pipeline.py` + `rule_engine.py`.

Kabhi mat bolo: “99% accuracy” ya “official umpire replacement”. Bolo: **explainable prototype, documented limitations, test suite on synthetic + one real digital-board frame.**
