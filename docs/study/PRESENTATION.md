# FairStrike Presentation Scripts

Kal: guide + panel. Overclaim mat karna. Camera fail ho to Plan B (upload + pytest) ready rakhna.

---

## 2-minute script (hafte se padh ke bolna)

**0:00–0:20 — Problem**  
“Carrom mein foul, jaise striker pocket, aaj insaan decide karta hai aur dispute ho sakta hai. Mere project FairStrike ka sawal yeh hai: kya camera aur classical computer vision se board, striker aur coins dekh kar **chhote, clearly documented** prototype rules lagayi ja sakti hain?”

**0:20–0:45 — Solution, honestly**  
“Yeh deep learning model nahi hai. OpenCV se frame aata hai, board ke 4 corners se perspective warp karke 600×600 top-down view banta hai, HoughCircles se striker/coins, centroid tracker se IDs, state machine se shot complete, alag **rule engine** VALID ya FOUL. Foul par evidence image save hoti hai, history local JSON mein, Firebase optional.”

**0:45–1:05 — Flow ek line**  
“Camera → board detect ya manual corners → calibration → detect → track → shot → rules → evidence → UI. Principle: computer vision **facts** deti hai, rules **faisla** karti hain.”

**1:05–1:25 — Testing honesty (bahut important)**  
“Physical board available nahi tha, isliye digital/simulated board. Pytest synthetic images aur ek real digital-board frame par chalta hai. Accuracy percentage claim nahi kar rahi, kyunki real-world measure nahi hua. Phone camera DroidCam se Windows webcam hoti hai; OpenCV frame de tabhi ‘working’ maante hain.”

**1:25–1:50 — Demo kya dikhaogi**  
“App Streamlit hai. Start game, frame capture ya upload, calibration preview, detection circles, shot/foul pages, evidence. Agar live camera panel room mein na chale, uploaded frame aur tests backup hain.”

**1:50–2:00 — Close**  
“Limitations: lighting, occlusion, sirf 4 prototype rules, tracker ID swap. Future: physical board evaluation, more rules, better tracking. Yeh umpire replacement nahi, explainable prototype hai.”

---

## 5-minute outline (slides / bolne ka map)

Agar slides banaogi to **7–8 slides max**. Code dump mat. Ek architecture box.

### Minute 0–1 | Slide: Title + problem
- Title: FairStrike — AI-powered **prototype** carrom umpiring (classical CV)
- Your name, B.Tech CSE, guide
- Problem: subjective fouls
- Scope: 4 visual rules, not full ICF rulebook

**Bolna:** problem + “prototype / digital board tested”.

### Minute 1–2 | Slide: Pipeline diagram
```
Camera → Board corners → Homography 600×600
→ Hough striker/coins → Tracker → Shot FSM → RuleEngine
→ Evidence + game.json + optional Firestore
```
- Entry: `src/app/streamlit_app.py`
- Brain: `src/pipeline.py`
- Decision: `src/rules/rule_engine.py`

**Bolna:** UI thin hai, logic testable modules mein.

### Minute 2–3 | Slide: Key techniques + why
| Technique | Why not alternative |
|-----------|---------------------|
| Homography | Tilted camera → square board |
| Hough + HSV | No labelled DL dataset; CPU; explainable |
| Centroid tracker | Simple; admit ID swap |
| State machine | Motion thresholds, not physics |
| RuleEngine | Change rules without retraining |

**Bolna:** YOLO future ho sakta, aaj dataset/GPU/explainability tradeoff.

### Minute 3–4 | **DEMO** (sabse valuable)
Safe sequence:
1. Home honesty note dikhao (likha hua hai).
2. Start Game → `game_id`.
3. Upload `tests/data/real_board_frame_game014.png` **ya** capture.
4. Auto-detect / 4 clicks → Apply → square board.
5. Analyze current frame → circles.
6. Shot/Foul/Evidence/History. Firebase “Local Mode” agar key nahi.

Agar live chal jaye: 10 second preview, zyada mat khelo.

**Bolna jo dikhe:** “confidence heuristic hai”, “manual fallback hai”.

### Minute 4–4:30 | Slide: Rules table
| ID | Foul | Limitation ek word |
|----|------|-------------------|
| R001 | Striker pocketed | occlusion |
| R002 | Bad placement | approx baseline |
| R003 | Never settled | jitter timeout |
| R004 | Out of bounds | edge glare |

**Bolna:** CV missing striker ko tabhi pocket maanta hai jab last pos pocket-near.

### Minute 4:30–5:00 | Limitations + future + Q
- No physical accuracy %
- 4 rules only
- Camera/OS dependent
- Next: labelled physical set, more rules, better track, optional learned detector **same rules**

“Questions?”

---

## Panel interruptions — 15-second replies

**“Accuracy kitni hai?”**  
“Is environment mein physical accuracy measure nahi hui. Tests regression + synthetic + one digital frame hain. Number nahi de sakti.”

**“Yeh AI kaise hai bina neural net?”**  
“Perception + decision system. Classical CV features, explicit rules. DL optional future, aaj explainability choose ki.”

**“Live fail ho gaya.”**  
“Expected risk. Upload path aur pytest isi liye. Camera layer `opened` vs `frame received` alag rakhti hai.”

**“Official rules?”**  
“Nahi. Sirf visually observable subset. Coin-touch, due, queen cover future, jab facts reliable hon.”

---

## Body language / practical

- Laptop charger, `.venv` already active, browser tab ready.
- Windows Camera **band**.
- Volume: DroidCam client pehle start, phir FairStrike.
- Backup folder: koi `board_frame.jpg` + yeh markdown files.
- Code open rakho: `pipeline.py` aur `rule_engine.py` — wahi ghumna.
