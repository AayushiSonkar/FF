# FairStrike Cleanup Plan

**Status: PRESERVATION NOTE. Is file ko padhna = delete nahi. User instruction ke mutabik is workspace ke backups, games, diagnostics aur scripts ko preserve karna hai. Koi cleanup step authorized nahi hai.**

> **Current layout update (2026-10-20):** This inventory describes the pre-restructure locations. Files were preserved and moved into `docs/study/`, `archive/`, and `diagnostics/artifacts/`. The verified pre-change archive is in `project_backups/`. No source, backup, game, diagnostic, or study file was deleted. Use `../../README.md` and `../ARCHITECTURE.md` for the current tree; the older path names below are historical references.

Maine `src/`, `tests/`, `docs/` aur root scripts mein **import/reference** search kiya (apply scripts khud apne target files likhte hain; live app unhe import nahi karti). `.venv` ke andar ke thousands packages ignore kiye — woh libraries hain, project code nahi.

Reference check ka matlab:
- **Used** = koi live `src/` ya `tests/` file import/path se use karti hai
- **Not imported** = application run ke liye zaroori nahi
- **Docs-only** = README/TESTING.md mein zikr, code import nahi

---

## KEEP (demo, viva, tests, run)

Yeh files/folders project ko chalaane aur explain karne ke liye chahiye.

### Root / config

| Path | Reason | Referenced? |
|------|--------|-------------|
| `README.md` | Official project story, run steps, honesty notes | Humans + viva |
| `requirements.txt` | `pip install` list | Install; versions pin |
| `pytest.ini` | `testpaths = tests` — backup tests collect nahi hote | pytest |
| `.env.example` | Firebase/camera env template, secrets ke bina | Copy karke `.env` |
| `.gitignore` | `.venv`, `.env`, keys, `data/games/*` ignore | git |
| `.env` (agar hai, repo mein nahi hona chahiye) | Local secrets | `config.py` `load_dotenv` — **commit mat karna** |

### Live source (`src/`)

| Path | Reason | Referenced? |
|------|--------|-------------|
| `src/config.py` | Paths + env | Almost har module |
| `src/game_manager.py` | game ids + JSON | pipeline, UI, tests |
| `src/pipeline.py` | Full CV→rules glue | UI + `test_pipeline.py` |
| `src/app/streamlit_app.py` | **Entry point** | `streamlit run ...` |
| `src/camera/phone_camera.py` | OpenCV capture | camera_manager, UI import (env before cv2) |
| `src/camera/camera_manager.py` | Scan/start/read | UI, board_capture, tests, `python -m src.camera.camera_manager` |
| `src/camera/worker_camera.py` | Default live camera path | UI `build_manager()` |
| `src/board/board_capture.py` | Save/load frames | UI, tests |
| `src/board/board_detection.py` | Auto corners | UI, `test_board`, `test_real_board_frame` |
| `src/board/board_selection.py` | Manual corners JSON | UI, click_calibration, tests |
| `src/board/board_calibration.py` | Homography + pockets | pipeline, rules, objects, UI |
| `src/board/click_calibration.py` | Streamlit clicks | UI (lazy import), tests |
| `src/objects/detection_common.py` | Shared Detection + Hough | striker, coins, tracker, tests |
| `src/objects/striker_detection.py` | Striker | pipeline, tests |
| `src/objects/coin_detection.py` | Coins | pipeline, tests |
| `src/tracking/object_tracker.py` | IDs | pipeline, shot_detector |
| `src/shot/shot_detector.py` | Shot FSM | pipeline, rules |
| `src/rules/rule_engine.py` | VALID/FOUL | pipeline, UI, tests |
| `src/evidence/evidence_manager.py` | Evidence JPG | pipeline, UI |
| `src/firebase/firestore_manager.py` | Firebase / Firestore integration; live connection needs configured credentials | pipeline, UI, tests |

### Tests (pytest actually yahi chalta hai)

| Path | Reason | Referenced? |
|------|--------|-------------|
| `tests/conftest.py` | Synthetic board + `FAIRSTRIKE_CAMERA_MODE=inprocess` | pytest autouse |
| `tests/test_config.py` | Paths / firebase not configured | collected |
| `tests/test_camera.py` | Fake cameras, scan honesty | collected |
| `tests/test_camera_lifecycle.py` | open/release cooldown | collected |
| `tests/test_camera_settle.py` | 2s latest-frame settle | collected |
| `tests/test_worker_camera.py` | Child process camera | collected |
| `tests/test_board.py` | Calibration + detection synthetic | collected |
| `tests/test_click_calibration.py` | Clicks / bow-tie | collected |
| `tests/test_calibration_diagnostics.py` | Warp quality helpers | collected |
| `tests/test_objects.py` | Striker/coins synthetic | collected |
| `tests/test_rules.py` | 4 rules | collected |
| `tests/test_evidence.py` | Evidence + fake Firestore | collected |
| `tests/test_pipeline.py` | Integration shots | collected |
| `tests/test_app.py` | Streamlit pages smoke | collected |
| `tests/test_real_board_frame.py` | Ek real digital-board PNG regression | collected |
| `tests/data/real_board_frame_game014.png` | Us test ki image | **Used** by `test_real_board_frame.py` (`IMAGE = ...`) |

Note: `tests/test_tracking.py` aur `tests/test_shot.py` dono current maintained suite mein present hain aur pytest ke through run hote hain.

### Docs + data skeleton

| Path | Reason | Referenced? |
|------|--------|-------------|
| `docs/ARCHITECTURE.md` | Data flow, rules table | Viva |
| `docs/USER_GUIDE.md` | Button-by-button | Demo |
| `docs/TESTING.md` | Kya test hua / nahi | Honesty |
| `docs/HINGLISH_CODE_GUIDE.md` | Extra Hinglish notes | Study |
| `data/games/` folder | Runtime storage | `config.GAMES_DIR` |
| `.venv/` | Local install — **run ke liye KEEP on this laptop** | Not committed (gitignore) |

Naye study files (yeh cleanup ke baad bhi rakhna): `STUDY_PACK.md`, `CLEANUP_PLAN.md`, `VIVA_QA.md`, `PRESENTATION.md`, `HANDS_ON.md`.

---

## NOT IMPORTED BY THE APP (PRESERVE; NO DELETION APPROVED)

Ye files normal app startup mein import nahi hoti. Iska matlab delete karna safe ya approved hai aisa nahi hota. User instruction ke mutabik backups, old tests, logs aur debug files ko preserve karna hai.

### One-off patch scripts (khud kehte hain “delete afterwards”)

| Path | Reason | Referenced by live app? |
|------|--------|-------------------------|
| `apply_settle_fix.py` | `camera_manager` settle patch already applied | **No** (sirf khud `camera_manager` ko patch karta tha) |
| `apply_camera_lifecycle_fix.py` | Camera cooldown/lifecycle patch applied | **No** |
| `apply_worker_camera.py` | WorkerCamera patch applied | **No** |
| `apply_click_calibration.py` | Click calibration patch applied | **No** |
| `apply_calibration_diagnostics.py` | Diagnostics patch applied | **No** |
| `fix_unused_import.py` | Unused import cleaner | **No** |

Dobara chalane se **duplicate patch / compile fail** ho sakta hai. Review ke baad hataana safe.

### Source backups (live `src/` duplicates)

| Path | Reason | Referenced? |
|------|--------|-------------|
| `src_backup_batch1/` (poora folder) | Purana src snapshot | **No** — Python `src` package current folder hai |
| `src/app/streamlit_app.py.backup2` … `.backup6` | Editor/patch copies | **No** |
| `src/camera/camera_manager.py.backup` | apply_settle_fix backup | **No** |
| `src/camera/camera_manager.py.backup2` | Extra backup | **No** |
| `src/camera/phone_camera.py.backup2` | Extra backup | **No** |
| `src/board/click_calibration.py.backup6` | Extra backup | **No** |
| `src/board/board_detection_before_wood_fix.py` | Wood-mask se pehle wala detection | **No import** live `board_detection.py` se |
| `src_backup_batch1/camera/camera_probe.py` | Backup probe | **No** |
| `requirements.txt.backup4` | Old requirements | **No** — live file `requirements.txt` |

### Old tests (pytest.ini inhe collect nahi karta)

| Path | Reason | Referenced? |
|------|--------|-------------|
| `tests_backup_batch1_old_DO_NOT_TEST/` | Dated test snapshot | Preserved as requested; pytest.ini excludes it from active collection. Do not delete without separate approval. |

### Cache, logs, debug dumps

| Path | Reason | Referenced? |
|------|--------|-------------|
| `__pycache__/` (kahin bhi) | Python bytecode | Auto regenerate |
| `.pytest_cache/` | pytest cache | Auto regenerate |
| `streamlit_log.txt` | Run log | **No** code import |
| `camera_files.txt` | Manual camera file list dump | **No** py/md reference |
| Root `board_edge_mask.png` | Debug mask screenshot | **No** code/docs reference |
| Root `board_wood_mask.png` | Debug mask | **No** |
| Root `board_frame_to_send.png` | Debug/send frame | **No** |

In PNG ko presentation mein use karna ho to pehle copy karke `docs/` mein rakhna, phir sochna.

---

## NOT SURE (mat chhuna bina soch ke)

| Path | Why unsure | Reference check |
|------|------------|-----------------|
| `src/camera/camera_probe.py` | Pipeline import nahi, lekin camera root-cause tool. Viva/demo pe “camera kyun fail” dikha sakte ho. `diagnostics/` docstring alag file ki baat karti hai. | App **nahi** import karti. HINGLISH guide “debugging tool” kehti hai. |
| `diagnostics/camera_snapshots.py` | Contact-sheet / snapshot helper. Demo ke liye optional. | App **nahi**. Guide mention. |
| `data/games/game_001` … `game_037` | Purani local history, kuch mein `board_corners.json`. Demo pe History page bhar sakti hai. `.gitignore` already `data/games/*` ignore karta hai. | Runtime read `list_game_ids` / `load_game`. **Code** specific game_014 test image `tests/data/` se leti hai, in folders se nahi. Review se pehle 1–2 acchi games (corners + evidence) rakhna better ho sakta hai — decide later. |
| `.venv/` | Laptop par run ke liye chahiye; USB/zip submit mein 200MB+ waste. Panel PC par naya venv. | Keep locally, don’t present as “source”. |
| Matplotlib inside `.venv` | `requirements.txt` mein nahi; README kehta hai Matplotlib use nahi. Transitive leftover ho sakta. | Project code matplotlib import nahi (src search). Uninstall later, abhi mat. |
| `src/__init__.py` | Present, empty Python package marker | Imports |
| Current `docs/TESTING.md` references `test_tracking.py` / `test_shot.py` | Both files exist in `tests/` | pytest discovery |
| `D:\FairStrike`, `D:\FairStrike_Final - Copy` | Is workspace ke bahar extra copies | Confusion. Zip + current folder enough. Abhi delete mat. |
| Firebase service-account JSON (agar kahi pada ho) | Secret | Kabhi git/zip public mat. `.gitignore` patterns hain. |

---

## Future cleanup (sirf alag se explicit approval ke baad)

Koi deletion, move, ya archive cleanup tab tak nahi karna jab tak user exact scope ko approve na kare. Current task mein cleanup action nahi liya gaya hai.

**Kal subah:** kuch mat hatao. Extra files panel ko “messy” lag sakti hain, lekin delete se demo tootna zyada khatarnaak hai.
