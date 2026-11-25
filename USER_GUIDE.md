# 📖 FairStrike – Complete End-User Operational Manual & Guide

> **Project:** FairStrike – AI-Powered Real-Time Carrom Umpiring & Foul Detection System  
> **Repository Root:** `D:\FairStrike_Final`  
> **Target Audience:** Tournament Umpires, Match Referees, Players, Examiners & Evaluators  

---

## 📌 1. Introduction: What is FairStrike?

**FairStrike** is an artificial intelligence and classical computer vision umpiring system designed for the tabletop sport of Carrom. 

In traditional carrom matches, human umpires struggle to detect:
- Sub-second striker fouls (flicking before settling on the baseline).
- Striker pocketing (striker slipping into a pocket during high-velocity collisions).
- Out-of-bounds jumps (pieces rebounding off the rim).
- Accurate turn transitions and scoring disputes.

FairStrike eliminates human subjectivity by mounting an overhead camera over the board, tracking pieces in real time (>30 FPS), evaluating fouls against international rules, logging timestamped photographic evidence, and automatically updating the match scoreboard.

> **Academic Prototype Testing Environment Disclosure:**  
> "Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available."

---

## 💻 2. System Requirements & Hardware Setup

### 2.1 Hardware Requirements
- **Host PC / Laptop:** Any modern Windows 10/11, macOS, or Linux computer (Intel Core i3 or equivalent, 8GB RAM, no GPU required).
- **Camera Options:**
  - **Option A (Recommended for Prototype Testing):** Smartphone mounted overhead (40–60 cm above screen) connected via **Iriun Webcam** (USB mode) or **DroidCam** (Wi-Fi stream URL: `http://192.168.1.X:4747/video`).
  - **Option B:** Standard USB overhead webcam (720p or 1080p, 30 FPS).
  - **Option C:** Laptop built-in webcam tilted down towards a horizontal board or digital display.

---

## 🚀 3. Step-by-Step Complete User Journey

### Step 1: Launch the Application
Open PowerShell or your terminal:
```powershell
cd D:\FairStrike_Final
.\.venv\Scripts\Activate.ps1
streamlit run src\app\streamlit_app.py
```
Open your browser at `http://localhost:8501`.

---

### Step 2: Player Registration & Login (Home Page)
1. In the sidebar, select **Home**.
2. Under the **Player Profile & Auth** tab:
   - Select an existing player from the directory (e.g., `Aarushi` or `Aayushi`), OR
   - Register a new player with a display name, username, avatar emoji (e.g. 🎯, ⚡, 👑), and secure password.
3. Passwords are encrypted with SHA-256 local hashing. Lifetime statistics (matches played, wins, win rates, shots, fouls) are tracked persistently.

---

### Step 3: Match Session Setup (Start Game Page)
1. In the sidebar, select **Start Game**.
2. Configure your match parameters:
   - **Player 1 (Bottom Baseline):** Select name (e.g. `Aarushi`) and coin color (`Black`).
   - **Player 2 (Top Baseline):** Select name (e.g. `Aayushi`) and coin color (`White`).
   - **Initial Turn:** Choose who takes the break shot (e.g. `Player 1`).
3. Click **🎮 Start Match**.
4. The system creates a unique match folder `data/games/game_XXX/` with initialized JSON state and an empty evidence directory. Existing match records are never overwritten.

---

### Step 4: Camera Connection (Camera & Board Page)
1. In the sidebar, select **Camera / Board**.
2. Choose your input source:
   - **Hardware Camera Index:** `0` (laptop webcam), `1` or `2` (USB / Iriun webcam).
   - **Network Phone Stream:** Enter phone MJPEG URL (e.g., `http://192.168.1.5:4747/video`).
3. Click **Test Camera Connection** to preview live frames.
4. Once the live video displays the board clearly, click **Capture Board Frame**.

---

### Step 5: Perspective Calibration (Calibration Page)
1. In the sidebar, select **Calibration**.
2. You will see the captured still frame with an interactive coordinate grid.
3. Click the 4 inner corners of the playing surface in clockwise order:
   - **Click 1:** Top-Left corner
   - **Click 2:** Top-Right corner
   - **Click 3:** Bottom-Right corner
   - **Click 4:** Bottom-Left corner
4. Click **Apply Calibration & Save Corners**.
5. The system computes a mathematical projective homography matrix that rectifies perspective distortion into a normalized $600 \times 600$ orthogonal board plane. Baseline zones (Player 1 bottom, Player 2 top) will appear visually highlighted.

---

### Step 6: Live Real-Time Umpiring (Live Detection Page)
1. In the sidebar, select **Live Detection**.
2. Click **▶ Start Live Umpiring**.
3. **The Live Umpiring Experience:**
   - **Live HUD Display:** Shows detected striker center (yellow circle), white coins (white circles), black coins (blue circles), and queen (crimson circle).
   - **Baseline Detection Ribbon:** Displays current striker placement status (`BOTTOM -> Player 1` or `TOP -> Player 2`).
   - **Active Turn Banner:** Indicates whose turn it is to shoot.
   - **Live Scoreboard:** Shows real-time scores, total shots, and foul tallies for both players.
4. **Taking a Shot:**
   - The active player places the striker on their baseline. Status changes to `READY`.
   - The player flicks the striker. The state machine transitions `READY` $\rightarrow$ `STRIKER_MOVING` $\rightarrow$ `OBJECTS_MOVING`.
   - Once all pieces come to rest for 6 consecutive frames, the shot automatically completes.
   - **Rule Evaluation:**
     - **Valid Shot (Coin Pocketed):** Score increments (+1 for own coin, +3 for queen). Player **retains** active turn.
     - **Valid Shot (Miss / No Pocket):** Turn automatically passes to the opponent.
     - **Foul Detected (e.g. Striker Pocketed):** -1 point penalty, foul counter increments, annotated forensic snapshot saved, turn passes to opponent.
     - **Placement Adjustment:** Slow adjustments (<3 px/frame) or brief hand occlusion are ignored and do NOT trigger a false shot.

---

### Step 7: Manual Referee Overrides (Live HUD)
If lighting glares or camera drops cause uncertainty:
- Expand **Referee Controls & Overrides** below the scoreboard.
- **Switch Turn Manually:** Transfer the turn to Player 1 or Player 2.
- **Adjust Score:** Manually add/deduct points (+1, +3, -1).
- **Declare Manual Foul:** Flag a shot as a foul with custom referee notes.
Every manual adjustment is logged in the official turn audit ledger.

---

### Step 8: Match Conclusion (Match Results Page)
1. On the Live Detection page, click **🛑 End Match & Finalize**.
2. Navigate to **Match Results**:
   - View the official winner announcement or Draw declaration.
   - Inspect total shots taken, fouls committed, and net points per player.
   - Lifetime player leaderboards in `data/players/` update immediately.

---

### Step 9: History & Evidence Inspection
- **Match History:** Browse past matches (`game_001` through `game_105`), review shot timelines, and inspect turn records.
- **Evidence Vault:** Browse high-resolution annotated JPEG snapshots captured during foul events with highlighted pocket distances and bounding boxes.
- **Statistics:** Global analytics showing shot accuracy ratio, foul frequency, and match distributions.

---

## 🔒 4. Cloud Mode vs Offline Local Mode

| Feature | Offline Local Mode (Default) | Cloud Firestore Mode |
|---|---|---|
| **Credential Requirement** | None (Zero setup required) | `serviceAccountKey.json` in root + `.env` configured |
| **Match Storage** | `data/games/game_XXX/game.json` | Google Cloud Firestore collections (`games`, `matches`, `shots`, `fouls`) |
| **Player Profiles** | `data/players/<player_id>/player.json` | Firestore `players` collection |
| **Foul Evidence** | `data/games/game_XXX/evidence/*.jpg` | Local disk storage with cloud metadata references |
| **Network Dependency** | **100% Offline** | Internet connection required |

---

## ❓ 5. Troubleshooting & Frequently Asked Questions

### Q1: The camera feed is completely black or won't open.
- In **Settings** or `.env`, change `CAMERA_INDEX=0` to `1` or `2`.
- If using DroidCam, verify that your smartphone and laptop are on the same Wi-Fi network or connected via USB tethering.

### Q2: "Board not detected – pipeline halted" appears on Live Detection.
- Ensure the board calibration was completed on the **Calibration** page.
- Ensure your camera view shows the complete playing surface (the board should occupy at least 30% of the camera frame).
- Ensure the room is well-lit without direct sunlight glares blinding the camera sensor.

### Q3: Striker detected on baseline, but classified as UNKNOWN.
- Verify on the **Calibration** page that corners were selected in clockwise order (Top-Left, Top-Right, Bottom-Right, Bottom-Left).
- Ensure the striker is placed fully within the baseline corridor, between the two red corner circles.
