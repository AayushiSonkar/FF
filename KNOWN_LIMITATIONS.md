# ⚠️ FairStrike – Known Technical & Academic Prototype Limitations

> **Project:** FairStrike – AI-Powered Real-Time Carrom Umpiring & Foul Detection System  
> **Repository Root:** `D:\FairStrike_Final`  
> **Target Audience:** Academic Examiners, Project Reviewers, CV Researchers & Software Evaluators  

---

## 📌 1. Primary Prototype Disclosure

> **Official Prototype Testing Statement:**  
> "Prototype testing was performed using a simulated/digital carrom-board environment because a physical board was not available."

Because a tournament-grade physical wooden carrom board with overhead rigid mounting was not physically available during development, testing and validation were conducted using a calibrated digital carrom simulation displayed on a high-resolution display and captured through an overhead smartphone camera (Iriun Webcam / DroidCam stream).

---

## 🔬 2. Computer Vision & Geometric Optical Limitations

### 2.1 2D Planar Projection vs. 3D Physical Space
- **Single Overhead Camera View:** The system utilizes a single 2D camera mounted above the board. It operates on a rectified $600 \times 600$ orthogonal plane.
- **Inability to Detect 3D Physical Player Fouls:** A top-down 2D camera cannot detect physical human fouls such as:
  - Player's elbow touching the board rim or crossing imaginary diagonal lines.
  - Body leaning or lifting off the seat.
  - Physical board jarring or table shaking.
- **Sub-Millimeter Baseline "Cut" Precision:** Official carrom rules specify that a striker must touch both baseline lines or neither, and may not touch the baseline outer circle ("cut"). On an optical 720p or 1080p feed warped to 600x600, each pixel corresponds to approximately $1.2\text{ mm}$. Minor lens blur or edge anti-aliasing limits sub-millimeter cut verification, requiring the system to use bounded geometric ROI tolerance corridors ($4\% - 16\%$).

### 2.2 Dense Center Coin Cluster Occlusion
- **Circular Perimeter Masking:** Hough Circle transforms rely on clear radial gradients along the circular perimeter. In the opening center cluster (19 tightly packed coins), overlapping coins hide up to 60% of each other's outer circumference.
- **Partial Candidate Detection:** While outer coins in the cluster are detected accurately, innermost coins may not resolve until dispersed by the opening break shot.

### 2.3 Ambient Illumination & Chromatic Drift
- **Lighting Sensitivity:** OpenCV color classification uses HSV and CIELAB color spaces. Extreme yellow sodium vapor lighting or direct outdoor sunlight shifts color balances.
- **Faded Queen Pigmentation:** The Queen detector expects strong crimson-red dominance ($R > G + 20$ and $R > B + 20$). On vintage or heavily worn wooden sets where red dye has faded to light pink or orange-brown, the queen may be misclassified as a white coin unless color references are calibrated.
- **Custom Striker Variances:** The striker detector expects a circular disc with radius $18 - 26\text{ px}$ and distinct contrast from the baseline wood. Transparent acrylic strikers or strikers identical in color and size to coins require manual parameter adjustments.

---

## ⏱️ 3. Motion Tracking & Finite State Machine (FSM) Constraints

### 3.1 Pre-Shot Placement vs. Ultra-Slow Shots
- **Placement Adjustment Filtering:** To prevent human players from triggering false shots while sliding the striker into position along the baseline, the FSM requires a speed of at least $3.0\text{ px/frame}$ or displacement $\ge 25\text{ px}$. An ultra-soft defensive tap ($<3\text{ px/frame}$) will be treated as an adjustment rather than an official shot.

### 3.2 Hand Occlusion Near Pockets (Case Study: `game_096`)
- **Rapid Striker Retrieval:** When a shot ends and the striker comes to rest near a corner pocket ($< 67.5\text{ px}$), if a player rapidly reaches in with their hand to grab the striker before the 6-frame settlement window finishes, the hand occludes the striker near the pocket.
- **Deterministic R001 Trigger:** The FSM detects that the striker vanished near a pocket, triggering an R001 Striker Pocketed foul. Players must allow pieces to settle for 0.5 seconds before retrieving the striker.

### 3.3 Motion Settlement Timeouts (R003)
- **Ambient Vibration Sensitivity:** The FSM waits for all piece velocities to drop below $1.0\text{ px/frame}$ for 6 consecutive frames. If the room has severe floor vibrations, overhead fan wobble, or heavy 50Hz lighting flicker, piece centroid tracking may jitter by $1.1\text{ px/frame}$, preventing settlement until the 300-frame timeout triggers an R003 foul.

---

## ⚖️ 4. Carrom Rule Engine Implementation Boundaries

| Rule Category | FairStrike Status | Operational Detail |
|---|:---:|---|
| **R001: Striker Pocketed** | **Fully Automated** | Distance to nearest pocket $\le 67.5\text{ px}$ upon disappearance. -1 point penalty, turn passes. |
| **R002: Invalid Striker Placement** | **Fully Automated** | Striker launch center outside baseline bounds. -1 point penalty, turn passes. |
| **R003: Motion Timeout** | **Fully Automated** | Motion fails to settle within 300 frames (~10s). Flags timeout foul. |
| **R004: Striker Out of Bounds** | **Fully Automated** | Striker leaves board near edge ($\le 6\%$) away from pockets. -1 point penalty, turn passes. |
| **R005: Queen Not Covered** | **Prototype / Needs Review** | Flags `NEEDS_REVIEW` when queen is pocketed without same-shot cover; prompts umpire. |
| **Multi-Coin Pocket Priority** | **Manual Umpire Review** | Complex combinations (e.g. pocketing own coin + opponent coin + queen in 1 shot). |
| **Multi-Turn Queen Sequence** | **Manual Umpire Review** | Pocketing queen on Shot N and requiring cover on Shot N+1 across turns. |
| **Player Body & Elbow Fouls** | **Out of Scope** | Requires external wide-angle cameras facing the players, beyond single overhead camera scope. |

---

## ☁️ 5. Cloud Database & Hardware Dependencies

1. **Google Cloud Firestore Quotas:** Firestore operations operate within standard Google Cloud free-tier quotas. If quota is exceeded, the system falls back seamlessly to local disk JSON.
2. **Network Phone Camera Latency:** When using DroidCam or Iriun over congested 2.4GHz Wi-Fi networks, video frames may arrive with variable latency (50–150ms). USB tethering mode is strongly recommended for high-velocity shot tracking.
3. **Board Size in Camera Frame:** Board detection requires the playing surface to occupy at least $25\%$ of the total camera frame area to avoid perspective scale degradation.
