# FairStrike: Hinglish Code Guide aur Viva Notes

Yeh guide current `src/` implementation ko explain karti hai. Har number ka result prototype evidence hai; automatic CV ko official umpire ya perfect detector nahi maana ja sakta.

## 1. Architecture aur complete flow

```mermaid
flowchart LR
  A[Webcam / phone webcam / uploaded image] --> B[Camera modules]
  B --> C[Board detection or manual corners]
  C --> D[Perspective calibration: 600 x 600]
  D --> E[Striker and coin detection]
  E --> F[Centroid tracker]
  F --> G[Shot state machine]
  G --> H[RuleEngine: observable facts]
  H --> I[Result and evidence image]
  I --> J[Local game.json]
  J --> K[Firestore when configured and connected]
  D --> L[Streamlit UI]
  E --> L
  H --> L
```

**Simple flow:** UI camera se frame leti hai, board ko top-down 600x600 view mein warp karti hai. Object detectors striker/coins dhoondhte hain. Tracker unko frame-to-frame IDs deta hai. Shot detector movement start/end decide karta hai. RuleEngine shot facts par rules chalata hai. Result, evidence aur local game history save hote hain; Firestore upload tab hota hai jab user connection configure karke connect/upload kare.

## 2. File-by-file guide

### `src/config.py` — settings aur paths

- `PROJECT_ROOT`, `DATA_DIR`, `GAMES_DIR`, `TESTS_DIR`, `DOCS_DIR`: project ki fixed locations.
- `load_dotenv(ENV_FILE)`: `.env` settings process environment mein load karta hai.
- `_read_int`, `_read_text`: environment values safely parse karte hain; invalid camera index par default use hota hai.
- `get_game_dir`, `get_board_frame_path`, `get_board_calibrated_path`, `get_game_json_path`, `get_evidence_dir`: consistent paths return karte hain.
- `is_firebase_configured`, `firebase_credentials_exist`: sirf config/file presence check; cloud connection nahin banate.
- `__main__`: `python -m src.config` par local configuration summary print karta hai.

**Flow:** baaki modules config se root paths lete hain, taaki har file apna alag hardcoded path na banaye.

**Viva:** `.env` kyun? — Secret/config ko code se bahar rakhne ke liye. `Path` kyun? — Windows/Linux path separator ko safely handle karne ke liye.

### Camera modules

#### `src/camera/phone_camera.py` — ek OpenCV capture ka low-level wrapper

- `Backend`, `candidate_backends`: Windows camera index ke liye MSMF/DirectShow/default; URL ke liye FFmpeg/default.
- `default_capture_factory`: `cv2.VideoCapture` banata hai.
- `PhoneCamera.open`: device/URL kholta hai; open hona frame milne ka proof nahin.
- `read`, `read_first_frame`: valid BGR frame read karte hain, camera warm-up ke liye retries karte hain.
- `_wait_for_cooldown`, `release`: same camera ko turant reopen karne se rokna aur handle free karna.
- `probe_source`: ek backend try karta hai, result deta hai, `finally` mein camera release karta hai.

#### `src/camera/camera_manager.py` — scan aur in-process lifecycle

- `parse_source`, `source_kind`: text/index ko camera source mein badalte hain.
- `CameraScanEntry`: `opened` aur `frame_ok` alag rakhta hai; UI ko honest status deta hai.
- `scan_cameras`: index/backend combinations test karta hai aur har probe release karta hai.
- `CameraManager.start`: backend fallback karta hai; frame na aaye to clear failure deta hai.
- `read_frame`, `_latest_frame_after_settle`, `capture_once`: frames read/capture karte hain; single capture placeholder se aage settle hota hai.
- `release`, context manager methods: camera resource close karte hain.
- `format_scan_report`, `__main__`: CLI diagnostic table.

#### `src/camera/worker_camera.py` — separate process camera

- `use_worker`, `default_worker_backend`, `_backend_arg`: worker mode/backend choose karte hain.
- `WorkerCamera.start`: child Python process start karke first frame aur settle interval wait karta hai.
- `_beat`, `_load_latest`, `_failure_message`: heartbeat, JPEG frame IPC aur safe error details.
- `read_frame`, `capture_once`, `release`: latest frame lena aur process/log/temp folder release karna. Cleanup transient Windows sharing error par retry karta hai.
- `_publish`, `_heartbeat_expired`, `_worker_main`: child side par camera read, atomically JPEG write aur parent liveness check.

#### `src/camera/camera_probe.py` aur `diagnostics/camera_snapshots.py`

Ye debugging tools hain, application pipeline ka hissa nahin. Probe process/thread/backend differences dekh sakta hai; snapshot script images/contact sheet save karti hai. Camera available ho tabhi hardware checks meaningful hain.

**Viva:** Camera `isOpened()` enough kyun nahin? — OpenCV device handle khol sakta hai par frame nahin de sakta; real frame read hona zaroori hai. Worker process kyun? — Camera driver hang ho to UI process ko isolate karne ke liye.

### Board modules

#### `src/board/board_detection.py` — automatic board candidate

- `_wood_mask`: HSV range se beige/wood-like pixels nikalta hai.
- `_edge_mask`: grayscale, blur, Canny aur morphology se connected edge regions banata hai.
- `_side_lengths`, `_squareness`, `_quad_from_contour`: contour ko convex 4-corner candidate mein badalte/score karte hain.
- `_score_quad`, `_best_quad`: area, rectangularity, squareness aur wood fraction se candidate rank karte hain. Wood evidence rectangle-only false positive ko rokta hai.
- `_line_intersection`, `_refine_outer_edges`: Hough-supported nearby outer lines ka intersection nikalte hain; implausible refinement reject hota hai.
- `detect_board`: small working image par wood + edge candidates evaluate karta hai, corners original frame scale mein return karta hai, uncertain result mein manual selection batata hai.

**Current fix:** real frame mein board 12% area cutoff se chhota tha. Candidate area 3.5% tak check hota hai, wood fraction mandatory hai, aur real-frame ke supported outer edge lines se corner refinement hoti hai. Ye confidence score accuracy percentage nahin hai; user ko preview verify karna hai.

#### `src/board/board_calibration.py` — perspective warp aur geometry

- `order_corners`: 4 points ko TL, TR, BR, BL order deta hai.
- `BoardCalibration.warp`, `to_board`, `to_frame`: perspective matrix se image/point coordinates convert karte hain.
- `compute_calibration`: degenerate/non-convex corners reject karke transform banata hai.
- `pocket_radius`, `pocket_centers`, `is_in_baseline_zone`: prototype geometry heuristics.

#### `src/board/board_selection.py` — manual points aur persistence

- `validate_corners`: 4 points, image bounds aur minimum area validate karke order karta hai.
- `draw_corners_preview`: frame copy par labels/outlines banata hai.
- `corners_path`, `save_corners`, `load_corners`, `load_calibration`: JSON calibration persistence.
- `select_corners_with_mouse`: standalone OpenCV manual tool; Streamlit apna click component use karta hai.

#### `src/board/click_calibration.py` — Streamlit click processing/diagnostics

- `click_to_frame_point`, `click_signature`, `register_click`: resized-image click ko original frame point mein convert karte hain, duplicate clicks ignore karte hain.
- `segments_cross`, `polygon_self_intersects`, `validate_click_corners`: wrong order/bow-tie points reject karte hain.
- `draw_click_points`, `find_saved_calibrations`: visual feedback aur previous game corner reuse.
- `green_fraction`, `calibration_report`: warp mein background/blur risk ka heuristic report.
- `detect_on_calibrated_board`: existing object detectors ko read-only mode mein check karta hai.

#### `src/board/board_capture.py` — image files

- `save_image`, `load_image`: OpenCV image I/O with explicit error.
- `board_frame_path`, `board_calibrated_path`: game storage paths.
- `save_board_frame`, `capture_board_frame`: camera frame game folder mein save karte hain.

**Viva:** Homography kya hai? — 4 corresponding corners se nikla 3x3 transform jo tilted board ko top-down view mein map karta hai. Manual fallback kyun? — Automatic candidate galat ho sakta hai; user preview mein corners correct kar sakta hai.

### Object detection modules

#### `src/objects/detection_common.py` — shared data/helpers

- `Detection`: kind, center, radius, confidence; `group` tracker ke liye striker vs coin batata hai.
- `CircleCandidate`, `ColorStats`: intermediate candidate aur HSV summary data.
- `distance`, `edge_support`: geometry helpers; circle perimeter par edge pixels ka fraction.
- `find_circle_candidates`: blur + HoughCircles candidates banata hai.
- `circle_color_stats`, `ring_color_stats`, `circle_contrast`: object aur uske local board background ka color/contrast.
- `is_inside_board`, `is_near_any`, `radius_score`, `suppress_duplicates`: location, pocket, size score aur duplicate filters.

#### `src/objects/striker_detection.py`

- `StrikerParams`, `StrikerResult`: tunable radius/score aur structured result.
- `striker_from_manual`: user-input fallback detection banata hai.
- `detect_striker`: Hough circles ko edge, board bounds, pocket, red-queen aur expected radius se filter/rank karta hai; previous center temporal bonus de sakta hai.

#### `src/objects/coin_detection.py`

- `CoinParams`, `CoinResult`: thresholds aur detections/counts.
- `classify_coin`: red fraction se queen; relative brightness/saturation se dark/white coin classify karta hai.
- `detect_coins`: Hough circle candidates par pocket, striker overlap, board bounds, edge/contrast, color aur duplicate filters lagata hai.

**Viva:** HoughCircles kya karta hai? — Image gradients ke basis par circle center/radius proposals nikalta hai. Confidence kya hai? — Heuristic ranking; measured real-world probability/accuracy nahin.

### Tracking, shot, rules

#### `src/tracking/object_tracker.py`

- `Track`: ID, position, velocity, hits, missing frames aur short history.
- `ObjectTracker.update`: same group detections ke beech nearest-neighbour distance matching; unmatched detection ko naya ID, missing track ko age/remove.
- `_create_track`, `_update_track`, `reset`: track lifecycle aur smoothed velocity.

#### `src/shot/shot_detector.py`

- `ShotState`, `ShotParams`, `ShotInfo`: state, thresholds aur saved shot facts.
- `ShotDetector.update`: `READY -> STRIKER_MOVING -> OBJECTS_MOVING -> complete/timeout`.
- `_update_ready`: previous still striker location aur coin IDs capture karta hai.
- `_update_striker_moving`: striker-only hand adjustment ko shot na maan kar cancel kar sakta hai; coin motion ya striker disappearance par next state.
- `_update_objects_moving`: all objects rukne ke `stop_frames` ke baad shot finish, maximum frames par timeout.
- `_finish`, `reset`: shot summary and next cycle.

#### `src/rules/rule_engine.py`

- `RuleContext`, `RuleOutcome`, `Verdict`: facts, individual rule outcome, final summary.
- `StrikerPocketedRule`: striker missing near pocket evidence.
- `StrikerPlacementRule`: starting point baseline zone ke andar hai ya nahin.
- `IllegalShotStateRule`: shot timeout fact.
- `StrikerOutOfBoundsRule`: edge ke paas disappearance, pocket zone ke bahar.
- `default_rules`, `RuleEngine.evaluate`: rules run karke FOUL if any rule says FOUL, otherwise VALID.

**Important limitation:** placement rule unknown start ko foul mark karta hai; this is current prototype behavior and needs manual review. Official rules such as coin touch, due and queen cover implemented nahin.

**Viva:** Tracker IDs perfect kyun nahin? — Greedy nearest-neighbour crossing/overlap par IDs swap kar sakta hai. Shot “settled” kaise? — Sab tracked moving objects threshold se neeche prescribed frames tak hon.

### Pipeline, storage, Firebase

#### `src/pipeline.py`

- `FrameResult`: processed board, annotation, detections, tracks, state, shot/verdict/evidence.
- `FairStrikePipeline.__init__`: calibration, game, rules/tracker/shot detector connect karta hai.
- `process_frame`: camera frame ko calibrated board mein warp karta hai.
- `process_board_view`: striker/coin detection -> tracking -> shot -> rule evaluation.
- `_record_shot`: game record update; foul par evidence save; local JSON save; connected Firestore ko upload call.

#### `src/game_manager.py`

- `GameRecord`: game metadata + shots/fouls; `add_*`, `finish`, `to_dict`, `from_dict`.
- `utc_now_iso`: timezone-aware timestamp.
- `list_game_ids`, `next_game_id`, `create_game`: unique sequential IDs; existing folders overwrite nahin.
- `save_game`, `load_game`: JSON persistence with invalid/missing file handling.

#### `src/evidence/evidence_manager.py`

- `draw_detections`, `annotate_evidence`: board copy par objects/result/rule label draw.
- `build_evidence_filename`, `unique_path`: readable unique evidence filename; existing image overwrite nahin.
- `save_evidence`, `list_evidence`: foul proof image save/list.

#### `src/firebase/firestore_manager.py`

- `format_game_document`, `format_shot_document`, `format_foul_document`: Firestore document shapes/IDs.
- `FirestoreManager.status_label`, `connect`: local config/key existence validate; on user action Firebase Admin initialize karta hai. Error text mein exception type only.
- `upload_game`: parent game document plus `shots` / `fouls` subcollections upload.
- Current tests fake client se document layout check karte hain. Is environment mein real Firebase credentials/live connection available/tested nahin; live verification ka claim nahin karna.

**Firebase project note:** Integration required project component hai; credential setup deployment-specific hai. Local JSON mode fallback hai taaki Firebase config na hone par demo/test crash na ho.

**Viva:** Firestore subcollections kyun? — Game summary aur individual shot/foul records ko separate documents mein rakhne ke liye. Key repository mein kyun nahin? — Service-account key secret hoti hai; repo mein commit karna unsafe hai.

### `src/app/streamlit_app.py` — UI orchestration

- `init_state`, `need_game`, `need_pipeline`: Streamlit session state aur page prerequisites.
- `selected_source`, `selected_backend`, `build_manager`: selected camera and worker/in-process manager.
- `render_sidebar`, `PAGE_FUNCTIONS`, `main`: page navigation/entry point.
- Home/start game pages: project overview and unique game.
- Camera helpers (`_select_*`, `_camera_buttons`, `_test_selected_camera`, `_handle_capture_request`, `_run_preview`, `_upload_controls`): scan, test, preview, capture, upload image; camera loops release in `finally`.
- Calibration helpers (`_apply_calibration`, `_calibration_auto_detect`, `_calibration_diagnostics`, `page_calibration`): detect/manual clicks, apply warp, show checks and fresh-frame comparison.
- Live helpers (`_manual_striker_inputs`, `_show_status`, `_run_live`, `page_live_detection`): process stream or single current frame.
- Result pages (`page_shot_result`, `page_foul_result`, `page_evidence`, `page_game_history`): display records, limitations and evidence.
- `_firebase_controls`: user-initiated connect/upload; no live connection during module import.
- `page_settings_about`: config and limitations.

**Flow:** `main()` sets page config, initializes session, draws sidebar, stops camera flags when navigating away, then calls selected page function. Importing app module itself does not open a camera.

**Viva:** Streamlit reruns script kyun? — Widget interaction par page script top-to-bottom rerun hota hai; `session_state` user state ko reruns mein preserve karta hai.

### Package `__init__.py` files

Ye folders ko Python packages banate hain. Abhi intentionally empty hain; inmein application logic nahin.

## 3. Test/run steps (Windows PowerShell)

Project root se:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m streamlit run src/app/streamlit_app.py
```

`pytest.ini` active tests ko `tests/` se collect karta hai. `archive/tests_backup_batch1_old_DO_NOT_TEST/` ko preserve kiya gaya hai, lekin woh active test run ka hissa nahin. Camera hardware tests fake devices/video use karte hain; apne laptop/phone ka manual test alag hai.

## 4. Project viva: quick summary answers

1. **System ka objective?** Camera frame se board/object state estimate karke chhote, observable prototype fouls explain karna.
2. **AI model use hai?** Deep learning nahin; classical OpenCV image processing and geometric heuristics use hote hain.
3. **Perspective correction?** Board ke 4 corners se homography matrix, jo oblique view ko square top-down board banati hai.
4. **Foul kaise decide hota?** CV shot facts banata hai; RuleEngine un facts ko explicit rule conditions se evaluate karta hai.
5. **System limitation?** Lighting, occlusion, screen moiré, camera FPS aur tracking swaps; official rules/accuracy fully implemented/measured nahin.
6. **Firebase status?** Firestore integration/code and fake-client tests present; live setup needs user's Firebase project ID and external service-account file. Current environment mein live test nahin hua.
7. **Next improvement?** Multiple physical boards/lighting conditions par labeled evaluation set, precision/recall measurement, then thresholds/geometry validated from data.

## 5. Extra study resources in the workspace

- `docs/study/STUDY_PACK.md`: longer code walkthrough, technology choices, limitations and demo recovery plan.
- `docs/study/VIVA_QA.md`: guide/panel questions and answers.
- `docs/study/PRESENTATION.md`: 2-minute and 5-minute speaking outline.
- `docs/study/HANDS_ON.md`: small practice exercises. Parameter-edit exercises should be reverted before the final demo.
- `docs/study/CLEANUP_PLAN.md`: historical inventory and preservation notes.

PowerShell se app run karne ka direct command:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py
```
