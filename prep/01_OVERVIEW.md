# FairStrike: project overview

## Problem, objective, solution

Carrom fouls jaise striker pocket mein jaana aksar insaan aankh se judge karta hai, jisse disagreement ho sakta hai. FairStrike ka objective camera frame se board aur pieces dekh kar ek shot follow karna, kuch clearly defined visual prototype rules lagana, aur result ke saath evidence rakhna hai.

Yeh **classical computer vision prototype** hai, trained deep-learning model nahi. Yeh 4 prototype foul rules cover karta hai; official carrom rulebook nahi. Project ko digital/simulated board aur automated synthetic/fake-camera tests ke saath try kiya gaya. Physical board par accuracy measure nahi hui.

## Tech stack

- Python 3.10.8 (README mein stated), OpenCV 4.10.0.84, NumPy 1.26.4
- Streamlit 1.39.0 UI; `streamlit-image-coordinates` calibration clicks ke liye
- Firebase Admin 6.5.0 / Firestore optional cloud history; `python-dotenv` `.env` settings ke liye
- JSON local game records, JPG/PNG frames/evidence; pytest 8.3.3 tests ke liye
- TensorFlow, PyTorch, YOLO use nahi hote. `requirements.txt` pinned dependencies ka source of truth hai.

## Input se output tak

Input webcam/phone-as-webcam/network camera ya uploaded image/frame ho sakta hai. Board ke corners auto-detect hote hain ya manual set hote hain. Perspective warp tilted board ko 600x600 top-down view banata hai. Hough circle candidates, edge/size/colour filters striker aur coins nikalte hain; centroid tracker IDs aur motion deta hai; shot state machine ek shot ko delimit karti hai. RuleEngine facts ko R001-R004 rules se evaluate karta hai. UI result dikhati hai, foul par annotated JPG save hoti hai, `game.json` history update hoti hai; Firestore sirf configure/connect/upload karne par.

**Analogy:** Cricket third umpire jaisa samjho: camera replay deta hai, calibration field ko seedha map karti hai, detectors players/ball ke positions batate hain, tracker unhe jersey ID deta hai, aur written rules wala umpire facts par decision deta hai. FairStrike evidence snapshot aur scorecard (`game.json`) bhi sambhalta hai.

```text
Camera/upload -> board corners -> 600x600 perspective warp
 -> striker/coin detection -> object tracking -> shot state machine
 -> RuleEngine (VALID/FOUL + rule reason) -> UI + evidence + game.json
                                                   -> optional Firestore
```

## Entry point and run command

Entry point: `src/app/streamlit_app.py`; is file ka `main()` page configuration, state, navigation aur page rendering chalata hai. Project root `D:\FairStrike_Final` se PowerShell mein:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py
```

Venv activated ho to equivalent `python -m streamlit run src/app/streamlit_app.py` hai. Browser mein Streamlit local URL khulta hai, aam taur par `http://localhost:8501`.

## Sachchai yaad rakhein

“AI-powered” label ke bawajood neural network/model training nahi hai. Board auto-detection heuristic hai; confidence accuracy percentage nahi. DroidCam/virtual-camera compatibility guaranteed nahi, aur workspace mein live Firebase upload verified nahi. Manual calibration aur image upload demo ke safe alternatives hain.
