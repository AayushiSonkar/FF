# Hands-on: paanch safe practice tasks

Yeh exercises samajh ke liye hain. Existing code ko review/demo se pehle badalne ki zaroorat nahi. Code edit exercise sirf disposable copy/branch mein karein; original workspace unchanged rakhein. Project root `D:\FairStrike_Final`.

## 1. Project run aur flow dekhna

Steps: PowerShell root se `\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py`; browser Home kholein; Start Game, image upload (`tests\data\real_board_frame_game014.png`), calibration preview dekhein.

Expected: Streamlit page, game id, camera-independent upload option. Browser/UI image decode kare; frame detection shot automatically produce kare hi, yeh guaranteed nahi.

## 2. Parameter ka effect samajhna (copy par)

Steps: `src/objects/striker_detection.py` mein `StrikerParams` inspect karein. Disposable copy mein `min_radius` ko temporarily 24 kar ke same calibrated frame par compare karein, phir copy discard karein. Workspace file edit na karein.

Expected: Bahut strict radius par candidate miss ho sakta; isse samjhein values data/board-scale dependent hain. Original default workspace mein unchanged hai.

## 3. Print/log add karna (copy par)

Steps: Copy ke `pipeline.py` mein `process_board_view()` ke andar detections ke baad `print(f"striker={striker} coins={len(coins)}")` add karein. Copy app run karke terminal output dekhein, phir copy hata dein.

Expected: App terminal par frame-level diagnostics. Production mein structured `logging` better; noisy log review demo mein na chhodein.

## 4. Chhota feature: rule toggle (copy par)

Steps: Copy ke `pipeline.py` constructor mein `RuleEngine()` ko `RuleEngine(disabled_rule_ids=["R003"])` se replace karein. Ek known timeout context par unit-style `RuleEngine.evaluate()` ka behavior compare karein, phir copy discard karein.

Expected: R003 skipped, other rules unchanged. Existing pipeline tests/default behavior ko badle bina yeh sirf experiment hai.

## 5. Error reproduce aur fix (UI ya copy)

Steps: Calibration page par 4 corners galat/bow-tie order mein try karein; warning/preview dekhein. Reset karke outer corners order TL, TR, BR, BL set karein, calibration preview verify karein.

Expected: Invalid/intersecting points reject ho sakte; valid ordered points se square board warp. Agar code-side error practice karni ho to disposable copy mein corner ordering deliberately scramble karke symptom dekhein, phir discard.

## Practice ke baad

Workspace code untouched rehna chahiye. Agar kabhi original file edit hui ho to project backups/history se compare karna hoga; bina check kiye demo se pehle risky restoration mat karein. Existing project tests run karna optional hai; demo raat mein code changes ka pressure na lein.
