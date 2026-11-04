# FairStrike Hands-on (5 chhote tasks)

Yeh **practice** ke liye hai taaki code sirf padha hua na rahe.  
Kal review se **pehle** Task 1 zaroor. Task 2–5 optional; change ke baad git/zip se wapas le lena.

Har task: goal → steps → expected. Project root: `D:\FairStrike_Final`.

```powershell
cd D:\FairStrike_Final
.\.venv\Scripts\Activate.ps1
```

---

## Task 1 — Run karna (pytest + app)

**Goal:** Prove karo project is machine par start hota hai.

**Steps:**

1. Venv activate (upar).
2. Tests:

```powershell
python -m pytest -q
```

3. App:

```powershell
python -m streamlit run src/app/streamlit_app.py
```

4. Browser: Home page padho (honesty note). **Start Game** dabao. Sidebar mein `game_0xx` dikhe.
5. Camera page: Detect Cameras. Agar koi row “Frame received” nahi, **Upload** se `tests\data\real_board_frame_game014.png`.
6. Optional diagnostic:

```powershell
python -m src.config
python -m src.camera.camera_manager
```

**Expected:**
- pytest: failures nahi (dots / passed). Backup folder skip (`pytest.ini`).
- Streamlit URL, Home English text, naya game folder `data\games\game_XXX\game.json`.
- `src.config`: PROJECT_ROOT `D:\FairStrike_Final`, Firebase often “not configured”.
- Camera CLI: table with opened vs frame — blank hona possible, panic nahi.

**Agar tootey:** root se run; venv; `pip install -r requirements.txt`. Port busy: Streamlit naya port dega.

---

## Task 2 — Parameter badalna (striker radius)

**Goal:** Dekho detection **magic nahi**, numbers hain.

**File:** `src/objects/striker_detection.py` → `StrikerParams`

Abhi roughly: `min_radius=19`, `max_radius=28`, `expected_radius=21.5`.

**Steps:**

1. Pehle Task 1 jaisa ek calibrated board / `Analyze current frame` — striker circle dikhe ya miss, note.
2. **Experiment A (zyada strict):** `min_radius = 24`, `max_radius = 26` save.
3. App **rerun**/refresh, same frame analyze.
4. **Experiment B (bahut loose):** `min_radius = 8`, `max_radius = 40` — coins bhi striker ban sakte.
5. **Wapas original numbers** (kal demo toot na jaye).

```powershell
python -m pytest tests/test_objects.py tests/test_real_board_frame.py -q
```

**Expected:**
- A: striker miss / confidence message “not found”.
- B: galat bada circle “striker”.
- Real-frame test radius change par fail ho sakta — isliye revert.

**Viva line:** “Size se striker/coin alag; board scale change to params retune.”

---

## Task 3 — Log add karna (`pipeline.py`)

**Goal:** Ek frame par kya mila, print se dekho (debugger ke bina).

**File:** `src/pipeline.py` → `process_board_view`, `detect_coins` ke baad.

**Add (example):**

```python
print(
    f"[FairStrike] frame={index} "
    f"striker={striker.center if striker else None} "
    f"coins={len(coins)} state={self.shot_detector.state.value}"
)
```

**Steps:**

1. Save. Streamlit terminal **usi** window mein print dikhegi (browser nahi).
2. Live ya “Analyze current frame”.
3. Terminal: har frame ek line.
4. Demo se pehle **print hata dena** — panel ko messy lagta.

**Expected:** striker `None` jab miss; coins count; state READY se STRIKER_MOVING jab hile.

**Viva:** log se pipeline stages verify; production mein `logging` module better.

---

## Task 4 — Chhota feature: ek rule band karna

**Goal:** RuleEngine configurable hai, hardcode UI nahi.

**File:** `src/pipeline.py` → `FairStrikePipeline.__init__`

Abhi:

```python
self.rule_engine = RuleEngine()
```

**Change (try):**

```python
self.rule_engine = RuleEngine(disabled_rule_ids=["R003"])
```

**Steps:**

1. Save, app restart (pipeline naya game/calibration ke baad banta hai — purana session ho to naya Start Game + calibrate).
2. Settings/About ya Foul Result: timeout wala R003 nahi chalna chahiye.
3. `tests/test_rules.py` abhi `RuleEngine()` default use — **woh pass rahenge** kyunki tests pipeline ke is line ko nahi, seedha engine ko call karte.
4. Pipeline integration tests timeout foul expect karte hon to `test_pipeline.py` fail — isliye feature try ke baad **revert** unless tum tests bhi update karo (kal se pehle revert recommended).

**Doosra chhota feature (optional, same idea):** `_show_status` mein `result.state` already hai — sirf caption “Prototype rule R003 disabled” Streamlit mein. Kal se pehle UI text bhi revert.

**Expected:** `RuleEngine.evaluate` R003 `check` skip. Baaki R001/R002/R004 same.

**Viva:** “Rules list constructor se; CV retraining nahi.”

---

## Task 5 — Error laake fix karna (galat corners)

**Goal:** Calibration fail ko **samajh** ke theek karo, random click nahi.

**Setup:** koi bhi board image (game014 PNG best).

**Break:**

1. Calibration: 4 points **galat order** ya **bow-tie** (TL ke bajay centre, phir random).
2. Apply calibration.

**Expected error/symptoms:**
- Click module: self-intersect / too close warning.
- Ya warp: board tedha, table/green fill, `green_fraction` diagnostic high.
- Detection: 0 coins, random circles, false fouls.

**Fix:**
1. Reset Points.
2. Order: **TOP-LEFT → TOP-RIGHT → BOTTOM-RIGHT → BOTTOM-LEFT** (board ke **outer wood corners**, inner lines nahi).
3. Auto-detect try, preview green outline check, phir Apply.
4. Calibrated 600×600 **square wood** + pockets corners ke paas.

**Doosra safe break (code):** `board_calibration.py` mein `BOARD_VIEW_SIZE = 600` ko `100` karo, warp chhota/geometry toot, tests fail, **turant 600 wapas**.

**Viva:** “Saari geometry 600-view par; galat homography = galat umpire.”

---

## Practice order aaj raat

| Time | Kya |
|------|-----|
| 20 min | Task 1 + `VIVA_QA.md` Q1–10 zor se bolo |
| 15 min | `pipeline.py` + `rule_engine.py` functions list |
| 15 min | Task 5 (corners) **bina** code break ke |
| 10 min | 2-minute script `PRESENTATION.md` |
| Optional | Task 2/3/4, **revert before sleep** |

Kal subah Task 2–4 ke edits **nahi** hone chahiye. `python -m pytest -q` green = ready.
